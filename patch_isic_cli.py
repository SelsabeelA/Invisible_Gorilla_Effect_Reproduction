"""Patch a known bug in the installed isic-cli package.

UNTESTED: this patch has not been validated against a real isic-cli install.
It applies the user-specified fix, verbatim:

    IsicCliSession(base_url)  ->  IsicCliSession(base_url=base_url)

inside the installed isic_cli/session.py. If the expected code is NOT found,
the script prints the relevant lines of the real file and exits non-zero, so
the patch can be adapted from actual source instead of guessed.

Run:  python patch_isic_cli.py
"""
import importlib.metadata
import pathlib
import sys

EXPECTED_OLD = "IsicCliSession(base_url)"
EXPECTED_NEW = "IsicCliSession(base_url=base_url)"


def main() -> int:
    try:
        import isic_cli  # noqa: F401
    except ImportError:
        print("ERROR: isic-cli is not installed. Run: pip install isic-cli")
        return 1

    try:
        version = importlib.metadata.version("isic-cli")
    except Exception:
        version = "unknown"
    session_file = pathlib.Path(isic_cli.__file__).parent / "session.py"
    print(f"isic-cli version : {version}")
    print(f"session.py path  : {session_file}")

    if not session_file.is_file():
        print(f"ERROR: session.py not found at {session_file}")
        return 1

    text = session_file.read_text(encoding="utf-8")

    if EXPECTED_NEW in text and EXPECTED_OLD not in text:
        print("OK: patch already applied (idempotent no-op).")
        return 0

    occurrences = [i + 1 for i, line in enumerate(text.splitlines())
                   if EXPECTED_OLD in line]

    if len(occurrences) != 1:
        print(f"ERROR: expected exactly 1 occurrence of {EXPECTED_OLD!r}, "
              f"found {len(occurrences)} (lines: {occurrences}).")
        print("Relevant lines of the real file — adapt the patch from these, do not guess:")
        for i, line in enumerate(text.splitlines(), start=1):
            if "IsicCliSession" in line or "def __init__" in line or "base_url" in line:
                print(f"  {i:4d}: {line}")
        return 1

    lines = text.splitlines(True)  # keepends
    target = occurrences[0] - 1
    print(f"Patching line {target + 1}:")
    print(f"  before: {lines[target].rstrip()}")
    lines[target] = lines[target].replace(EXPECTED_OLD, EXPECTED_NEW)
    print(f"  after : {lines[target].rstrip()}")

    backup = session_file.with_suffix(".py.orig")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
        print(f"Backup written: {backup}")
    session_file.write_text("".join(lines), encoding="utf-8")
    print("PATCHED OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
