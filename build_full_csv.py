#!/usr/bin/env python
"""build_full_csv.py -- Step 2: build the full ISIC train/valid CSVs + image store.

Part I retrain (red vs black ink artefacts). See PROGRESS.md section 6 step 2
and README section 2e.

Processes ONE collection at a time:
  1. download the collection's metadata once
     (default: `isic metadata download -c <id> -o <root>/metadata/meta_<id>.csv`)
  2. work out which of its images this run still needs (the clean list
     `annotations/Training data/training_data.txt` + the red/black ink lists)
  3. download the collection's images into <root>/.raw_tmp/<id>/ (only if some
     needed files are still missing)
  4. pre-resize each needed image to 224x224 (PIL, RGB, BILINEAR) and save it
     as PNG bytes under the original .jpg filename at
     <root>/<annotation-relative-path>
  5. delete the collection's raw download -- the disk never holds more than one
     collection's raw files
  6. afterwards write manifest_full.csv (path, collection, label, status),
     train.csv (clean rows) + valid.csv (red/black ink rows), build_report.txt
     and resize_verification_pairs.csv, and stash ~20 raw originals under
     verify_originals/ for verify_resize.py

Resumable: existing metadata CSVs, existing final images (valid PNG signature)
and existing verify originals are reused; a re-run only fetches what is missing.

Rows whose diagnosis_1 is neither benign nor malignant (or missing) are dropped
from the CSVs; the dropped count is printed and written to the report. Rows
whose image file could not be produced are dropped too (they would crash the
loader); both drop counts are reported separately.

Validated on the first real Kaggle run (isic-cli 12.8.0), Phase A: all 24
smaller collections (70 excluded) built successfully.
  - CLI commands confirmed against the live help: metadata `-o` takes the CSV
    file path; `isic image download` takes a positional OUTDIR (plus
    -s/--search DSL, -c/--collections, -l/--limit); metadata needs no login
  - build result: 15,756 ok rows (train.csv 14,649 + valid.csv 769),
    338 rows dropped with no benign/malignant diagnosis_1, 0 image problems
  - verify_resize.py: 32/32 sampled pairs bit-identical through the loader's
    Resize((224,224)) -> CenterCrop(224) -> ToTensor prefix
  - earlier local validation: synthetic sandbox (list parsing / collection
    mapping / ordering / CSV + report writing) and pre-resize smoke test
  - collection 70 (2020/train) is forced last; whole-download is not viable
    (~100 GB), so chunked mode exists behind --collection-70-chunks N
    (isic_id OR-list searches), gated on a DSL probe with real names

Run from the repository root:  python build_full_csv.py [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DEFAULT_DOWNLOAD_TEMPLATE = 'isic image download --collections {cid} {dest}'
DEFAULT_METADATA_TEMPLATE = 'isic metadata download -c {cid} -o {dest}'
COLLECTION_70 = 70
COLLECTION_70_NOTE = (
    'collection 70 (2020/train) is ~33k images at ~18 MP; the whole collection '
    'is far too large for one Kaggle session (~100 GB). Use '
    '--collection-70-chunks N (isic_id OR-list searches; only the needed '
    'subset) once the DSL probe passes'
)
INK_LIST_PREFIX = '../../data/ISIC_collection_processed/'
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
LOGIN_MARKERS = ('log in', 'login', 'authenticat', 'credential', 'unauthorized',
                 'forbidden', '403', 'permission denied', 'sign in')
WARN_GB = 15.0

# folder (as used inside the annotation lists) -> isic-cli collection id.
# Source: data/ISIC/download_ISIC_datasets.sh -- only the 25 collections needed
# for the clean list + red/black ink (13 of the script's 38 are not needed;
# PROGRESS.md section 7).
FOLDER_TO_COLLECTION = {
    '2017/train': 60,
    '2016/test': 61,
    '2018/validation (task 1-2)': 62,
    '2018/test (task 1-2)': 64,
    '2017/test': 69,
    '2020/train': 70,
    '2017/validation': 71,
    '2016/train': 74,
    'smaller_datasets/Consumer AI apps': 75,
    'smaller_datasets/EASY Dermoscopy Expert Agreement Study': 166,
    'smaller_datasets/HIBA Skin Lesions': 175,
    'HAM10000': 212,
    'smaller_datasets/Consecutive biopsies for melanoma across year 2020': 216,
    'PROVe-AI': 218,
    'BCN20000': 249,
    'MSK/MSK-5': 286,
    'MSK/MSK-4': 287,
    'MSK/MSK-3': 288,
    'MSK/MSK-1': 289,
    'MSK/MSK-2': 290,
    'UDA/UDA-2': 291,
    'UDA/UDA-1': 292,
    'smaller_datasets/Melanoma and Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis': 294,
    'smaller_datasets/Repeated Dermoscopic Images of Melanocytic Lesions': 328,
    'smaller_datasets/Longitudinal Images with Various Types for Lesion Viewer Testing': 383,
}
COLLECTION_TO_FOLDER = {cid: folder for folder, cid in FOLDER_TO_COLLECTION.items()}


def eprint(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def stem_of(rel_path: str) -> str:
    """Lowercased filename without extension, e.g. '2016/test/ISIC_1.jpg' -> 'isic_1'."""
    name = rel_path.rsplit('/', 1)[-1]
    return re.sub(r'\.(jpe?g|png)$', '', name, flags=re.I).lower()


def patient_id_of(rel_path: str) -> str:
    """Filename without extension, original case -- matches the pilot CSV
    convention ('2016/test/ISIC_0010379.jpg' -> 'ISIC_0010379')."""
    name = rel_path.rsplit('/', 1)[-1]
    return re.sub(r'\.(jpe?g|png)$', '', name, flags=re.I)


def unique_class_names() -> list:
    """cf.classes from source/config/ISIC.py, deduplicated, order preserved.

    Prefers importing the config module (which needs torch); falls back to
    parsing the literal tuple out of the file so that metadata/CSV-only runs
    work without torch. build_header() cross-checks the result against the
    pilot CSV header, so a parsing error cannot pass silently.
    """
    cfg = Path(__file__).resolve().parent / 'source' / 'config' / 'ISIC.py'
    try:
        from source.config.ISIC import classes  # type: ignore
        names = list(classes)
    except Exception as exc:  # torch missing locally, for example
        eprint(f'NOTE: could not import source.config.ISIC ({exc}); '
               f'parsing classes from {cfg}')
        match = re.search(r'classes\s*=\s*\((.*?)\)', cfg.read_text(encoding='utf-8'), re.S)
        names = re.findall(r"'([^']+)'", match.group(1))
    deduped = []
    for name in names:
        if name not in deduped:
            deduped.append(name)
    return deduped


def read_path_list(path: Path) -> list:
    with open(path, 'r', encoding='utf-8') as fh:
        return [line.strip() for line in fh if line.strip()]


def strip_ink_prefix(path: str) -> str:
    return path[len(INK_LIST_PREFIX):] if path.startswith(INK_LIST_PREFIX) else path


def folder_for_path(rel_path: str):
    """Longest FOLDER_TO_COLLECTION key that is a parent prefix of rel_path."""
    best = None
    for folder in FOLDER_TO_COLLECTION:
        if rel_path.startswith(folder + '/'):
            if best is None or len(folder) > len(best):
                best = folder
    return best


def collection_for_path(rel_path: str):
    folder = folder_for_path(rel_path)
    return None if folder is None else FOLDER_TO_COLLECTION[folder]


def load_needed(isic_root: Path):
    """Load the clean + red/black ink lists, grouped per collection.

    Returns (clean_paths, ink_paths, ink_colours, per_collection) where
    ink_colours maps path -> {'red','black',...} and per_collection maps
    collection id -> {'clean': [...], 'ink': [...]}.
    """
    clean = read_path_list(isic_root / 'annotations' / 'Training data' / 'training_data.txt')
    ink_colours = defaultdict(set)
    for colour in ('red', 'black', 'green', 'purple'):
        lst = isic_root / 'annotations' / 'Ink_annotations' / f'{colour}.txt'
        if not lst.is_file():
            continue
        for p in read_path_list(lst):
            p = strip_ink_prefix(p)
            # green and purple are extras (pooled dissimilar group, as in the paper):
            # tolerate paths outside the 25 known collections
            if colour in ('green', 'purple') and collection_for_path(p) is None:
                continue
            ink_colours[p].add(colour)
    ink_paths = sorted(ink_colours)

    ink_set = set(ink_paths)
    overlap = [p for p in dict.fromkeys(clean) if p in ink_set]
    if overlap:
        eprint(f'WARNING: {len(overlap)} paths are on both the clean list and the '
               f'red/black ink lists; they are treated as ink (OOD) images and '
               f'removed from the clean list. Examples:')
        for p in overlap[:10]:
            eprint(f'    {p}')
    clean = [p for p in dict.fromkeys(clean) if p not in ink_set]

    per_collection = defaultdict(lambda: {'clean': [], 'ink': []})
    unmapped = []
    for path in clean:
        cid = collection_for_path(path)
        if cid is None:
            unmapped.append(path)
        else:
            per_collection[cid]['clean'].append(path)
    for path in ink_paths:
        cid = collection_for_path(path)
        if cid is None:
            unmapped.append(path)
        else:
            per_collection[cid]['ink'].append(path)
    if unmapped:
        eprint(f'ERROR: {len(unmapped)} annotation paths do not map to any known '
               f'collection folder (FOLDER_TO_COLLECTION). Examples:')
        for p in unmapped[:10]:
            eprint(f'    {p}')
        raise SystemExit(1)
    return clean, ink_paths, dict(ink_colours), dict(per_collection)


def build_header(isic_root: Path, classes: list) -> list:
    """CSV columns: pilot-compatible order when possible, else canonical.

    The pilot header holds every unique name in cf.classes exactly once:
    malignant/benign carry the labels, all other names are zero columns
    (the duplicated 'indeterminate' entry in cf.classes appears once).
    """
    canonical = (['Path', 'malignant', 'benign', 'patient_id']
                 + [c for c in classes if c not in ('malignant', 'benign')])
    train_csv = isic_root / 'train.csv'
    if train_csv.is_file():
        with open(train_csv, 'r', encoding='utf-8', newline='') as fh:
            pilot = next(csv.reader(fh), None)
        if pilot and sorted(pilot) == sorted(canonical):
            return pilot
        eprint('NOTE: existing train.csv header does not match the canonical '
               'column set; writing the canonical column order instead.')
    return canonical


# --------------------------------------------------------------------------
# isic-cli plumbing (command templates, streaming, login detection)
# --------------------------------------------------------------------------

def build_command(template: str, cid: int, dest_dir: Path):
    """Turn a command template into (argv, cwd).

    '{cid}' is replaced by the collection id. '{dest}' (optional) is replaced
    by the destination directory. If the template has no '{dest}', the command
    is run with cwd=dest_dir, i.e. the CLI is expected to write into its
    current working directory. Both styles work -- pick whichever matches the
    real `isic image download --help` output.
    """
    dest = dest_dir.resolve().as_posix()
    if '{dest}' in template:
        return shlex.split(template.format(cid=cid, dest=dest)), None
    return shlex.split(template.format(cid=cid)), dest_dir


def looks_like_login_problem(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in LOGIN_MARKERS)


def run_streaming(argv: list, cwd, log_path: Path):
    """Run argv, stream combined output into log_path; return (returncode, tail).

    The download of collection 70 can take hours, so output is streamed to a
    log (with periodic heartbeat lines on stderr) rather than swallowed.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail = deque(maxlen=40)
    with open(log_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(argv, cwd=str(cwd) if cwd is not None else None,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace',
                                bufsize=1)
        for i, line in enumerate(proc.stdout):
            log.write(line)
            tail.append(line.rstrip('\n'))
            if i % 200 == 0:
                eprint(f'    [{Path(log_path).name}] {line.strip()[:120]}')
        proc.wait()
    return proc.returncode, list(tail)


def try_patch_isic_cli() -> bool:
    """Apply the isic_cli/session.py patch via patch_isic_cli.py (idempotent).

    Returns True when the patch step reports success. A failure is only a
    warning here: downloads will then fail per collection and be reported.
    """
    try:
        import patch_isic_cli  # repo root (script directory) is on sys.path
    except ImportError as exc:
        eprint(f'WARNING: cannot import patch_isic_cli.py ({exc}); '
               f'skipping the isic-cli patch. Downloads may fail if the CLI '
               f'is unpatched.')
        return False
    try:
        code = patch_isic_cli.main()
    except Exception as exc:
        eprint(f'WARNING: patch_isic_cli raised {type(exc).__name__}: {exc}')
        return False
    if code != 0:
        eprint('WARNING: isic-cli patch did not report success (see the '
               'diagnostics above). Collections may fail with login/auth '
               'errors; they will be reported per collection.')
    return code == 0


class MetadataError(RuntimeError):
    pass


def download_metadata(cid: int, meta_csv: Path, template: str, logs_dir: Path) -> str:
    """Run the metadata download; return 'ok' or a failure status string."""
    argv, cwd = build_command(template, cid, meta_csv)
    eprint(f'[meta] collection {cid}: running: {" ".join(argv)}')
    code, tail = run_streaming(argv, cwd, logs_dir / f'metadata_{cid}.log')
    if code != 0:
        joined = '\n'.join(tail)
        return 'login_required' if looks_like_login_problem(joined) else 'metadata_failed'
    if not meta_csv.is_file() or meta_csv.stat().st_size == 0:
        eprint(f'[meta] collection {cid}: command exited 0 but {meta_csv} is '
               f'missing or empty')
        return 'metadata_failed'
    return 'ok'


def load_metadata_labels(meta_csv: Path):
    """Map lowercased image stem -> 'benign' | 'malignant' from a metadata CSV.

    The metadata schema is not pinned down yet (the Kaggle smoke output is
    pending), so the image-name column is auto-detected as the column with the
    largest fraction of values starting with 'ISIC_'. Raises MetadataError
    with diagnostics when detection fails or diagnosis_1 is missing.

    Returns (labels, present_stems, info).
    """
    df = pd.read_csv(meta_csv, dtype=str, keep_default_na=False)
    if df.empty:
        raise MetadataError('metadata CSV has no rows')
    best_col, best_frac = None, 0.0
    for col in df.columns:
        frac = df[col].str.upper().str.startswith('ISIC_').mean()
        if frac > best_frac:
            best_col, best_frac = col, frac
    if best_col is None or best_frac < 0.5:
        raise MetadataError(f'no image-name column detected (need >=50% values '
                            f'starting with ISIC_); columns: {list(df.columns)}; '
                            f'first row: {df.iloc[0].to_dict()}')
    if 'diagnosis_1' not in df.columns:
        raise MetadataError(f"'diagnosis_1' column missing; columns: {list(df.columns)}")

    stems = df[best_col].map(
        lambda s: re.sub(r'\.(jpe?g|png)$', '', str(s).strip(), flags=re.I).lower())
    dx = df['diagnosis_1'].str.strip().str.lower()
    labels, present, unexpected = {}, set(), Counter()
    duplicates = 0
    for stem, diag in zip(stems, dx):
        stem = str(stem)
        if stem in present:
            duplicates += 1
            continue
        present.add(stem)
        if diag == 'benign':
            labels[stem] = 'benign'
        elif diag == 'malignant':
            labels[stem] = 'malignant'
        elif diag:
            unexpected[diag] += 1
    info = {'name_col': best_col, 'rows': int(len(df)), 'duplicates': duplicates,
            'unexpected_top': dict(unexpected.most_common(5))}
    return labels, present, info


# --------------------------------------------------------------------------
# Raw image handling
# --------------------------------------------------------------------------

def index_raw_files(raw_dir: Path):
    """Index downloaded files by lowercased stem (recursively, any extension).

    The isic-cli output layout is unverified (smoke output pending), so this
    accepts files anywhere under raw_dir; per stem, .jpg/.jpeg candidates are
    preferred. Returns {stem_lower: [Path, ...]} sorted deterministically.
    """
    index = defaultdict(list)
    if not raw_dir.is_dir():
        return index
    for path in raw_dir.rglob('*'):
        if path.is_file():
            index[path.stem.lower()].append(path)
    for files in index.values():
        files.sort(key=lambda p: (p.suffix.lower() not in ('.jpg', '.jpeg'), p.name))
    return index


def png_signature_ok(path: Path) -> bool:
    try:
        with open(path, 'rb') as fh:
            return fh.read(8) == PNG_SIGNATURE
    except OSError:
        return False


def pre_resize_to_store(src: Path, dest: Path) -> None:
    """RGB + 224x224 PIL BILINEAR, saved as PNG bytes under dest (a .jpg name).

    Exactly the user-specified transform: img.convert('RGB').resize((224,224),
    Image.BILINEAR). Neither convert() nor resize() applies EXIF orientation,
    matching the loader (bare Image.open). Written atomically (tmp + os.replace)
    so an interrupted run never leaves a truncated file behind.
    """
    from PIL import Image  # lazy: keeps metadata/CSV-only runs Pillow-free
    tmp = dest.with_name(dest.name + '.tmp')
    with Image.open(src) as img:
        img.convert('RGB').resize((224, 224), Image.BILINEAR).save(tmp, format='PNG')
    os.replace(tmp, dest)


def ensure_raw_index(raw_dir: Path):
    """Index the raw download; if no images but zips exist, extract them first.

    The exact isic-cli output layout is unverified, so this adapts to loose
    image files, nested directories, or zip archives.
    """
    index = index_raw_files(raw_dir)
    if index or not raw_dir.is_dir():
        return index
    import zipfile
    for zip_path in [p for p in raw_dir.rglob('*.zip') if p.is_file()]:
        out_dir = zip_path.parent / (zip_path.stem + '_extracted')
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(out_dir)
        except Exception as exc:
            eprint(f'WARNING: could not extract {zip_path.name}: {exc}')
    return index_raw_files(raw_dir)


# --------------------------------------------------------------------------
# Per-collection processing (one collection at a time)
# --------------------------------------------------------------------------

def subsample_clean(paths: list, labels: dict, n: int, seed: int) -> list:
    """Cap one collection's clean list at n images: keep EVERY malignant image (the minority
    class; collection 70 is ~98% benign) and fill the rest with a seeded random benign sample.
    Images without a benign/malignant label are dropped (they would be dropped later anyway)."""
    mal = sorted(p for p in paths if labels.get(stem_of(p)) == 'malignant')
    ben = sorted(p for p in paths if labels.get(stem_of(p)) == 'benign')
    if len(mal) + len(ben) <= n:
        return sorted(mal + ben)
    k = max(n - len(mal), 0)
    return sorted(mal + random.Random(seed).sample(ben, min(k, len(ben))))


def fetch_ids_individually(cid: int, rels: list, args, isic_root: Path, raw_root: Path,
                           logs_dir: Path, stats: dict, byte_stats: dict) -> str:
    """Download + pre-resize images one isic_id at a time (`--search isic_id:X`, the form the
    pilot notebook used successfully), a few threads in parallel. Used when only a handful of
    images are missing, and as the fallback when a chunked OR-list search under-delivers."""
    raw_root.mkdir(parents=True, exist_ok=True)
    login_hits = []

    def one(rel):
        tmp = Path(tempfile.mkdtemp(prefix=f'{cid}_id_', dir=str(raw_root)))
        try:
            argv = ['isic', 'image', 'download', '--search', f'isic_id:{patient_id_of(rel)}',
                    tmp.as_posix()] + list(args.download_extra_args)
            r = subprocess.run(argv, capture_output=True, text=True)
            found = index_raw_files(tmp).get(stem_of(rel))
            if not found:
                if r.returncode != 0 and looks_like_login_problem(r.stdout + r.stderr):
                    login_hits.append(rel)
                return rel, 0
            (isic_root / rel).parent.mkdir(parents=True, exist_ok=True)
            pre_resize_to_store(found[0], isic_root / rel)
            return rel, found[0].stat().st_size
        except Exception as exc:
            stats['notes'].append(f'per-id fetch failed for {rel}: {type(exc).__name__}: {exc}')
            return rel, 0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    done = 0
    with ThreadPoolExecutor(max(1, args.per_id_workers)) as ex:
        for i, (rel, size) in enumerate(ex.map(one, rels), 1):
            if size and png_signature_ok(isic_root / rel):
                done += 1
                stats['resized_now'] += 1
                byte_stats['count'] += 1
                byte_stats['bytes'] += size
            if i % 50 == 0:
                eprint(f'[img ] collection {cid}: per-id {i}/{len(rels)} (fetched {done})')
    if login_hits:
        stats['notes'].append(f'per-id: login_required for {len(login_hits)} image(s)')
        return f'login_required (per-id, {done}/{len(rels)} fetched)'
    return f'ok (per-id: {done}/{len(rels)} fetched)'


def chunked_image_prefetch(cid: int, all_paths: list, args, isic_root: Path,
                           raw_root: Path, logs_dir: Path, stats: dict,
                           resized_this_run: list, byte_stats: dict) -> str:
    """Download collection 70's missing images in isic_id OR-list chunks.

    Per chunk: `isic image download --collections 70 --search
    'isic_id:(A OR B ...)' <chunk_dir>` (the command form verified against
    isic-cli 12.8.0), pre-resize whatever arrived, then delete the chunk dir --
    the disk holds only one chunk at a time. Chunks whose images are already
    present are skipped (resumable). Per-image statuses are left to the
    caller's generic loop: chunk-resized files appear there as already present,
    names not found in their chunk end up as image_missing.
    """
    per_chunk = args.collection_70_chunks

    def final_ok(rel: str) -> bool:
        f = isic_root / rel
        return f.is_file() and png_signature_ok(f)

    info = {}
    for p in all_paths:
        info.setdefault(stem_of(p), (p, patient_id_of(p)))
    stems = sorted(info)
    chunks = [stems[i:i + per_chunk] for i in range(0, len(stems), per_chunk)]
    eprint(f'[img ] collection {cid}: chunked mode: {len(stems)} needed name(s) '
           f'in {len(chunks)} chunk(s) of <= {per_chunk}')
    had_login = False
    for j, chunk in enumerate(chunks, 1):
        if all(final_ok(info[s][0]) for s in chunk):
            continue                      # chunk already complete (resumable)
        chunk_dir = raw_root / f'{cid}_chunk{j:03d}'
        chunk_dir.mkdir(parents=True, exist_ok=True)
        query = 'isic_id:(' + ' OR '.join(f'isic_id:{info[s][1]}' for s in chunk) + ')'
        argv = ['isic', 'image', 'download', '--collections', str(cid),
                '--search', query, chunk_dir.as_posix()]
        argv += list(args.download_extra_args)
        eprint(f'[img ] collection {cid}: chunk {j}/{len(chunks)} '
               f'({len(chunk)} names) -> {chunk_dir.as_posix()}')
        code, tail = run_streaming(argv, None,
                                   logs_dir / f'download_{cid}_chunk{j:03d}.log')
        if code != 0 and looks_like_login_problem('\n'.join(tail)):
            had_login = True
            stats['notes'].append(f'chunk {j}: login_required')
        elif code != 0:
            stats['notes'].append(f'chunk {j}: download exit={code}')
        index = index_raw_files(chunk_dir)
        for s in chunk:
            rel = info[s][0]
            if final_ok(rel) or s not in index:
                continue
            src = index[s][0]
            try:
                (isic_root / rel).parent.mkdir(parents=True, exist_ok=True)
                pre_resize_to_store(src, isic_root / rel)
            except Exception as exc:
                stats['notes'].append(f'resize failed for {rel}: '
                                      f'{type(exc).__name__}: {exc}')
                continue
            if png_signature_ok(isic_root / rel):
                stats['resized_now'] += 1
                resized_this_run.append((src, rel))
                byte_stats['count'] += 1
                byte_stats['bytes'] += src.stat().st_size
        shutil.rmtree(chunk_dir, ignore_errors=True)
        short = [info[s][0] for s in chunk if not final_ok(info[s][0])]
        if len(short) > len(chunk) // 2:      # OR-list search under-delivered: go image by image
            eprint(f'[img ] collection {cid}: chunk {j} delivered only '
                   f'{len(chunk) - len(short)}/{len(chunk)} -> per-id fallback for {len(short)}')
            stats['notes'].append(f'chunk {j}: per-id fallback for {len(short)}')
            fetch_ids_individually(cid, short, args, isic_root, raw_root, logs_dir,
                                   stats, byte_stats)
    if had_login:
        return 'login_required (chunked)'
    return f'ok (chunked: {len(chunks)} chunk(s) of <= {per_chunk} names)'


def process_collection(cid: int, needed: dict, labels: dict, present: set,
                       meta_status: str, meta_info, args, isic_root: Path,
                       raw_root: Path, logs_dir: Path, byte_stats: dict,
                       total_needed: int):
    """Download + pre-resize ONE collection; delete its raw dir before returning.

    Returns (rows, stats, samples): rows are manifest dicts
    (path, collection, label, status); stats is the per-collection summary;
    samples are pairs for verify_resize.py -- the raw originals are copied out
    HERE, before the raw dir is deleted.
    """
    clean_paths, ink_paths = needed['clean'], needed['ink']
    all_paths = clean_paths + ink_paths
    stats = {'collection': cid, 'folder': COLLECTION_TO_FOLDER[cid],
             'clean': len(clean_paths), 'ink': len(ink_paths),
             'meta_status': meta_status,
             'meta_rows': meta_info.get('rows') if meta_info else None,
             'label_ok': 0, 'label_dropped': 0, 'resized_now': 0,
             'skipped_existing': 0, 'image_missing': 0, 'csv_ok': 0,
             'download_status': '',
             'unexpected_top': (meta_info or {}).get('unexpected_top', {}),
             'notes': []}
    rows, resized_this_run, samples = [], [], []
    raw_dir = raw_root / str(cid)

    def final_ok(rel: str) -> bool:
        f = isic_root / rel
        return f.is_file() and png_signature_ok(f)

    missing = [p for p in all_paths
               if labels.get(stem_of(p)) in ('benign', 'malignant')
               and not final_ok(p)]
    meta_ok = meta_status == 'ok'
    chunk_mode = (bool(args.collection_70_chunks) and cid == COLLECTION_70
                  and meta_ok and not args.skip_images and bool(missing))
    do_download = ((bool(missing) or args.force_download) and not args.skip_images
                   and (meta_ok or args.force_download))

    per_id_mode = (not chunk_mode and do_download and meta_ok and not args.force_download
                   and 0 < len(missing) <= args.per_id_threshold
                   and (not meta_info or len(missing) <= 0.25 * meta_info['rows']))
    if chunk_mode:
        stats['download_status'] = chunked_image_prefetch(
            cid, all_paths, args, isic_root, raw_root, logs_dir,
            stats, resized_this_run, byte_stats)
    elif per_id_mode:
        eprint(f'[img ] collection {cid}: only {len(missing)} image(s) missing '
               f'(<= {args.per_id_threshold}) -> per-id fetch instead of the whole collection')
        stats['download_status'] = fetch_ids_individually(
            cid, missing, args, isic_root, raw_root, logs_dir, stats, byte_stats)
    elif do_download:
        raw_dir.mkdir(parents=True, exist_ok=True)
        argv, cwd = build_command(args.download_cmd_template, cid, raw_dir)
        argv = argv + list(args.download_extra_args)
        eprint(f'[img ] collection {cid}: {len(missing)} needed image(s) missing; '
               f'running: {" ".join(argv)}')
        code, tail = run_streaming(argv, cwd, logs_dir / f'download_{cid}.log')
        n_raw = sum(1 for _ in raw_dir.rglob('*')) if raw_dir.is_dir() else 0
        if code != 0 and looks_like_login_problem('\n'.join(tail)):
            stats['download_status'] = 'login_required'
            stats['notes'].append(f'download exit={code}; tail: ' + ' | '.join(tail[-3:]))
        elif code != 0 or n_raw == 0:
            stats['download_status'] = 'image_download_failed'
            stats['notes'].append(f'download exit={code}, files found={n_raw}')
            listing = sorted(str(p.relative_to(raw_dir)) for p in raw_dir.rglob('*'))[:20]
            if listing:
                stats['notes'].append('raw layout sample: ' + ', '.join(listing))
        else:
            stats['download_status'] = 'ok'
    elif args.skip_images:
        stats['download_status'] = 'not attempted (--skip-images)'
    elif not meta_ok:
        stats['download_status'] = 'not attempted (metadata unavailable)'
    else:
        stats['download_status'] = 'skipped (all needed images present)'

    index = ensure_raw_index(raw_dir) if raw_dir.is_dir() else {}

    for rel in all_paths:
        stem = stem_of(rel)
        label = labels.get(stem)
        if label is None:
            if meta_status != 'ok':
                label_status = meta_status          # metadata_failed / login_required
            elif stem not in present:
                label_status = 'missing_from_metadata'
            else:
                label_status = 'no_label'
        else:
            label_status = None

        image_status = None
        if final_ok(rel):
            if label:
                stats['skipped_existing'] += 1
        elif stem in index:
            src = index[stem][0]
            try:
                (isic_root / rel).parent.mkdir(parents=True, exist_ok=True)
                pre_resize_to_store(src, isic_root / rel)
            except Exception as exc:
                image_status = 'resize_failed'
                stats['notes'].append(f'resize failed for {rel}: '
                                      f'{type(exc).__name__}: {exc}')
            else:
                if png_signature_ok(isic_root / rel):
                    stats['resized_now'] += 1
                    resized_this_run.append((src, rel))
                    byte_stats['count'] += 1
                    byte_stats['bytes'] += src.stat().st_size
                else:
                    image_status = 'resize_failed'
        elif args.skip_images:
            image_status = 'images_not_attempted'
        elif stats['download_status'].startswith('login_required'):
            image_status = 'login_required'
        elif stats['download_status'] == 'image_download_failed':
            image_status = 'image_download_failed'
        else:
            image_status = 'image_missing'

        parts = [s for s in (label_status, image_status) if s]
        status = '+'.join(parts) if parts else 'ok'
        if label:
            stats['label_ok'] += 1
        else:
            stats['label_dropped'] += 1
        if image_status:
            stats['image_missing'] += 1
        else:
            stats['csv_ok'] += 1
        rows.append({'path': rel, 'collection': cid,
                     'label': label or '', 'status': status})

    # Stash raw originals for verify_resize.py BEFORE deleting the raw dir.
    if args.verify_sample and resized_this_run:
        n = max(1, round(args.verify_sample * len(all_paths) / max(1, total_needed)))
        n = min(n, len(resized_this_run))
        stride = len(resized_this_run) / n
        chosen = [resized_this_run[min(len(resized_this_run) - 1, int(i * stride))]
                  for i in range(n)]
        verify_dir = isic_root / 'verify_originals' / str(cid)
        for src, rel in chosen:
            verify_dir.mkdir(parents=True, exist_ok=True)
            dest = verify_dir / src.name
            k = 1
            while dest.exists():
                k += 1
                dest = verify_dir / f'{src.stem}_{k}{src.suffix}'
            shutil.copy2(src, dest)
            samples.append({'original_path': dest.relative_to(isic_root).as_posix(),
                            'resized_path': rel, 'collection': cid})

    shutil.rmtree(raw_dir, ignore_errors=True)   # disk rule: raw files deleted
    return rows, stats, samples


def ordered_collections(per_c: dict):
    """Small collections first, collection 70 (2020/train) always last."""
    counts = {cid: len(v['clean']) + len(v['ink']) for cid, v in per_c.items()}
    return sorted(per_c, key=lambda c: (c == COLLECTION_70, counts[c], c))


# --------------------------------------------------------------------------
# Outputs: manifest, train/valid CSVs, report, verification pairs
# --------------------------------------------------------------------------

def write_manifest_and_csvs(isic_root: Path, header: list, rows: list, clean_set: set):
    """Write manifest_full.csv, train.csv (clean rows) and valid.csv (ink rows).

    The split between train.csv and valid.csv carries no meaning: training.py
    and evaluate_OOD_detection_method.py concatenate them.
    Existing CSVs are backed up to *.prev_build.csv before being overwritten.
    """
    pd.DataFrame(rows, columns=['path', 'collection', 'label', 'status']).to_csv(
        isic_root / 'manifest_full.csv', index=False)

    zero_cols = [c for c in header if c not in ('Path', 'malignant', 'benign', 'patient_id')]
    train_rows, valid_rows = [], []
    for r in rows:
        if r['status'] != 'ok':
            continue
        out = {'Path': r['path'],
               'malignant': 1 if r['label'] == 'malignant' else 0,
               'benign': 1 if r['label'] == 'benign' else 0,
               'patient_id': patient_id_of(r['path'])}
        out.update({c: 0 for c in zero_cols})
        (train_rows if r['path'] in clean_set else valid_rows).append(out)

    for name, out_rows in (('train.csv', train_rows), ('valid.csv', valid_rows)):
        target = isic_root / name
        if target.is_file():
            shutil.copy2(target, target.with_name(name.replace('.csv', '.prev_build.csv')))
        pd.DataFrame(out_rows, columns=header).to_csv(target, index=False)
    return len(train_rows), len(valid_rows)


def build_report(args, isic_root: Path, order: list, stats_by_c: dict,
                 train_n: int, valid_n: int, header: list, sample_n: int,
                 total_needed: int):
    lines = []
    mode = ('DRY RUN' if args.dry_run else
            'metadata only (--skip-images)' if args.skip_images else 'full build')
    lines.append(f'ISIC full-data build report -- {time.strftime("%Y-%m-%d %H:%M:%S")} '
                 f'-- mode: {mode}')
    lines.append(f'Root: {isic_root}   |   Collections: {len(order)}   |   '
                 f'Needed rows: {total_needed}')
    lines.append(f'CSV columns: {len(header)} (pilot-compatible header)')
    lines.append('')
    lines.append(f'{"id":>4}  {"folder":<60} {"need":>6} {"labOK":>6} {"labDrop":>7} '
                 f'{"resized":>7} {"skipped":>7} {"imgMiss":>7}  download')
    label_drop_total = image_drop_total = csv_total = 0
    for cid in order:
        s = stats_by_c[cid]
        label_drop_total += s['label_dropped']
        image_drop_total += s['image_missing']
        csv_total += s['csv_ok']
        notes = ''
        if s['notes']:
            notes = '  NOTES: ' + ' ; '.join(s['notes'][:3])
        lines.append(f'{cid:>4}  {s["folder"]:<60} {s["clean"] + s["ink"]:>6} '
                     f'{s["label_ok"]:>6} {s["label_dropped"]:>7} '
                     f'{s["resized_now"]:>7} {s["skipped_existing"]:>7} '
                     f'{s["image_missing"]:>7}  {s["download_status"]}{notes}')
    lines.append('')
    lines.append(f'Totals: ok rows written = {csv_total} (train.csv {train_n} + '
                 f'valid.csv {valid_n}); rows with no benign/malignant '
                 f'diagnosis_1 = {label_drop_total}; rows with image problems = '
                 f'{image_drop_total} (a row can have both problems)')
    lines.append(f'Manifest: {isic_root / "manifest_full.csv"} '
                 f'(path, collection, label, status; compound statuses joined with +)')
    lines.append(f'Verification pairs written: {sample_n} '
                 f'(run `python verify_resize.py` -- UNTESTED until then)')
    lines.append(COLLECTION_70_NOTE)
    return '\n'.join(lines), label_drop_total, image_drop_total


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Build the full ISIC train/valid CSVs + pre-resized image '
                    'store (Step 2, PROGRESS.md section 6).')
    p.add_argument('--isic-root', default='data/ISIC',
                   help='ISIC data root (default: data/ISIC)')
    p.add_argument('--raw-tmp-root', default=None,
                   help='where raw collection downloads go '
                        '(default: <isic-root>/.raw_tmp); e.g. /kaggle/tmp/isic_raw')
    p.add_argument('--collections', type=int, nargs='*', default=None,
                   help='only process these collection ids (small-to-large order '
                        'preserved; 70 still last)')
    p.add_argument('--dry-run', action='store_true',
                   help='print the plan (order, counts, commands) and exit; '
                        'downloads and writes nothing')
    p.add_argument('--skip-images', action='store_true',
                   help='metadata + labels pass only; no image downloads/resizes')
    p.add_argument('--refresh-metadata', action='store_true',
                   help='re-download metadata even if the CSV already exists')
    p.add_argument('--force-download', action='store_true',
                   help='run the image download even when every needed image is '
                        'already present (use to regenerate verify pairs)')
    p.add_argument('--skip-patch', action='store_true',
                   help='do not run patch_isic_cli.py at startup')
    p.add_argument('--download-cmd-template', default=DEFAULT_DOWNLOAD_TEMPLATE,
                   help='command template with {cid} and optional {dest}; verify '
                        'against `isic image download --help`')
    p.add_argument('--metadata-cmd-template', default=DEFAULT_METADATA_TEMPLATE,
                   help='command template with {cid} and {dest}')
    p.add_argument('--download-extra-args', nargs='*', default=[],
                   help='extra argv tokens appended to the download command')
    p.add_argument('--collection-70-chunks', type=int, default=0,
                   help='collection 70 only: download the missing images in '
                        'batches of N names via --search "isic_id:(A OR B ...)" '
                        '(enable only after the DSL probe passes); 0 = download '
                        'the whole collection (~100 GB -- not viable on Kaggle)')
    p.add_argument('--collection-70-max', type=int, default=0,
                   help='cap collection 70\'s CLEAN images at N (keeps every malignant image, '
                        'fills with a seeded random benign sample); 0 = all 16.6k. The 4 red + '
                        '74 black ink images of 70 are always kept')
    p.add_argument('--collection-70-seed', type=int, default=0)
    p.add_argument('--per-id-threshold', type=int, default=300,
                   help='if a collection (other than chunked 70) is missing <= N needed images, '
                        'fetch them one isic_id at a time instead of downloading the whole '
                        'collection')
    p.add_argument('--per-id-workers', type=int, default=4)
    p.add_argument('--verify-sample', type=int, default=20,
                   help='approx. number of raw originals stashed for '
                        'verify_resize.py (0 disables)')
    return p.parse_args()


def main():
    args = parse_args()
    isic_root = Path(args.isic_root)
    for req in ('annotations/Training data/training_data.txt',
                'annotations/Ink_annotations/red.txt',
                'annotations/Ink_annotations/black.txt'):
        if not (isic_root / req).is_file():
            eprint(f'ERROR: missing annotation file: {isic_root / req}')
            return 2

    if not args.skip_patch:
        try_patch_isic_cli()

    classes = unique_class_names()
    header = build_header(isic_root, classes)
    clean, ink_paths, ink_colours, per_c = load_needed(isic_root)

    if args.collections:
        wanted = set(args.collections)
        skipped = sorted(c for c in per_c if c not in wanted)
        per_c = {c: v for c, v in per_c.items() if c in wanted}
        if skipped:
            eprint(f'--collections filter: skipping collections {skipped}')

    order = ordered_collections(per_c)
    total_needed = sum(len(v['clean']) + len(v['ink']) for v in per_c.values())

    print(f'ISIC full build plan: {total_needed} needed rows '
          f'({len(clean)} clean + {len(ink_paths)} red/black ink) across '
          f'{len(order)} collections.')
    print('Processing order (small -> large, 70 last):')
    for cid in order:
        n = per_c[cid]
        colours = Counter(c for p in n['ink'] for c in ink_colours[p])
        print(f'  {cid:>4}  {COLLECTION_TO_FOLDER[cid]:<60} '
              f'clean={len(n["clean"]):>6} ink={len(n["ink"]):>3} '
              f'(red={colours.get("red", 0)}, black={colours.get("black", 0)})')

    if args.dry_run:
        raw_root = Path(args.raw_tmp_root) if args.raw_tmp_root else isic_root / '.raw_tmp'
        print('\nWould run, per collection (verify against `isic image download '
              '--help` before the real run):')
        for cid in order[:3] + ([order[-1]] if len(order) > 3 else []):
            d_argv, d_cwd = build_command(args.download_cmd_template, cid, raw_root / str(cid))
            print(f'  meta   [{cid}]: {args.metadata_cmd_template.format(cid=cid, dest=f"<root>/metadata/meta_{cid}.csv")}')
            print(f'  images [{cid}]: {" ".join(d_argv + list(args.download_extra_args))}'
                  + ('' if d_cwd is None else f'   (cwd={d_cwd})'))
        if args.collection_70_chunks and COLLECTION_70 in per_c:
            n70 = len(per_c[COLLECTION_70]['clean']) + len(per_c[COLLECTION_70]['ink'])
            print(f'collection 70 would run CHUNKED: {n70} needed name(s) in '
                  f'batches of {args.collection_70_chunks} (isic_id OR-list searches)')
        print(f'\n{COLLECTION_70_NOTE}.')
        print('Dry run: nothing downloaded, nothing written.')
        return 0

    metadata_dir = isic_root / 'metadata'
    logs_dir = isic_root / 'logs'
    raw_root = Path(args.raw_tmp_root) if args.raw_tmp_root else isic_root / '.raw_tmp'
    metadata_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # --- metadata pass (small; sizes every collection before any big download)
    meta = {}
    for cid in order:
        meta_csv = metadata_dir / f'meta_{cid}.csv'
        if meta_csv.is_file() and not args.refresh_metadata:
            try:
                labels, present, info = load_metadata_labels(meta_csv)
                meta[cid] = ('ok', labels, present, info)
                eprint(f'[meta] collection {cid}: cached OK ({info["rows"]} rows, '
                       f'name column "{info["name_col"]}")')
                continue
            except MetadataError as exc:
                eprint(f'[meta] collection {cid}: cached metadata unusable '
                       f'({exc}); re-downloading')
        status = download_metadata(cid, meta_csv, args.metadata_cmd_template, logs_dir)
        if status != 'ok':
            eprint(f'[meta] collection {cid}: {status} -- reported, continuing '
                   f'(run `isic user login` and re-run to fill it in)')
            meta[cid] = (status, {}, set(), None)
            continue
        try:
            labels, present, info = load_metadata_labels(meta_csv)
        except MetadataError as exc:
            eprint(f'[meta] collection {cid}: downloaded metadata unusable: {exc}')
            meta[cid] = ('metadata_failed', {}, set(), None)
            continue
        meta[cid] = ('ok', labels, present, info)
        eprint(f'[meta] collection {cid}: OK ({info["rows"]} rows, name column '
               f'"{info["name_col"]}", {info["duplicates"]} duplicate rows)')
        if info['unexpected_top']:
            eprint(f'[meta] collection {cid}: non-benign/malignant diagnosis_1 '
                   f'values (top): {info["unexpected_top"]}')

    if args.collection_70_max and COLLECTION_70 in per_c:
        status70, labels70 = meta[COLLECTION_70][0], meta[COLLECTION_70][1]
        if status70 == 'ok':
            before = len(per_c[COLLECTION_70]['clean'])
            per_c[COLLECTION_70]['clean'] = subsample_clean(
                per_c[COLLECTION_70]['clean'], labels70,
                args.collection_70_max, args.collection_70_seed)
            kept = per_c[COLLECTION_70]['clean']
            n_mal = sum(labels70.get(stem_of(p)) == 'malignant' for p in kept)
            total_needed = sum(len(v['clean']) + len(v['ink']) for v in per_c.values())
            print(f'collection 70 capped: {before} -> {len(kept)} clean images '
                  f'({n_mal} malignant kept in full, {len(kept) - n_mal} benign sampled, '
                  f'seed {args.collection_70_seed}); total needed rows now {total_needed}')
        else:
            eprint(f'WARNING: --collection-70-max ignored: collection 70 metadata is {status70}')

    # --- image pass: one collection at a time, small -> large, 70 last
    byte_stats = {'count': 0, 'bytes': 0}
    all_rows, samples, stats_by_c = [], [], {}
    for i, cid in enumerate(order, 1):
        status, labels, present, info = meta[cid]
        n_needed = len(per_c[cid]['clean']) + len(per_c[cid]['ink'])
        est = ''
        if info and byte_stats['count']:
            est_gb = info['rows'] * (byte_stats['bytes'] / byte_stats['count']) / 1e9
            est = f'; est raw size ~{est_gb:.1f} GB'
            if est_gb > WARN_GB:
                eprint(f'WARNING: estimated raw size of collection {cid} is '
                       f'{est_gb:.1f} GB (> {WARN_GB:.0f} GB). {COLLECTION_70_NOTE}.')
        eprint(f'=== [{i}/{len(order)}] collection {cid} '
               f'({COLLECTION_TO_FOLDER[cid]}): {n_needed} needed{est}')
        rows, stats, smp = process_collection(
            cid, per_c[cid], labels, present, status, info, args,
            isic_root, raw_root, logs_dir, byte_stats, total_needed)
        all_rows.extend(rows)
        samples.extend(smp)
        stats_by_c[cid] = stats
        eprint(f'    -> ok rows {stats["csv_ok"]} | resized now {stats["resized_now"]} '
               f'| skipped existing {stats["skipped_existing"]} | label-dropped '
               f'{stats["label_dropped"]} | image-missing {stats["image_missing"]}')

    # --- outputs
    train_n, valid_n = write_manifest_and_csvs(isic_root, header, all_rows, set(clean))
    if samples:
        pd.DataFrame(samples, columns=['original_path', 'resized_path', 'collection']).to_csv(
            isic_root / 'resize_verification_pairs.csv', index=False)
    else:
        eprint('no new verification pairs this run (no raw originals available); '
               'keeping the existing resize_verification_pairs.csv')
    report, label_dropped, image_dropped = build_report(
        args, isic_root, order, stats_by_c, train_n, valid_n, header,
        len(samples), total_needed)
    (isic_root / 'build_report.txt').write_text(report + '\n', encoding='utf-8')

    print('\n' + report)
    print(f'\nDropped {label_dropped} row(s) with no benign/malignant diagnosis_1; '
          f'dropped {image_dropped} row(s) with image problems; wrote {train_n} '
          f'train.csv + {valid_n} valid.csv rows.')
    print('Next: run `python verify_resize.py` (UNTESTED until this first run) '
          'and paste build_report.txt back.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
