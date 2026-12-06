#!/usr/bin/env python3
"""ISIC ink OOD benchmark for the Invisible Gorilla Effect (benign vs malignant ResNet18).

One run = one seed (split shuffle + weight init) and one test fold. Writes:
  <out_csv>         method,artefact,similar/dissimilar,fold,AUROC,AURC,FPR@TPR80  (best setting per artefact)
  <out_csv>_grid    every hyperparameter setting, with a `selected` flag (audit)
  <out_csv>_delta   method,fold,delta_AUROC  with delta = AUROC(similar) - AUROC(dissimilar)
See NOTES.md for every choice the paper leaves open.
"""
import argparse
import csv
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

IMG = 224
SIM_COLOURS = ["red"]
DISS_COLOURS = ["green", "purple", "black"]
METHODS = ["MCP", "ODIN", "ReAct", "Mahalanobis", "KNN"]
ODIN_GRID = [(t, e) for t in (1, 10, 100) for e in (1.0, 0.1, 0.01, 0.001, 0.0001)]
REACT_GRID = [0.6, 0.7, 0.8, 0.9]
KNN_GRID = [1, 3, 5, 10, 20]
N_BLOCKS = 8  # ResNet18 residual blocks layer1.0 ... layer4.1 (Mahalanobis layer grid)


def read_ids(path):
    """One ID per line; accepts bare IDs, ISIC_x.jpg or sub/dir/ISIC_x.jpg paths."""
    out = {}
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                out[os.path.basename(s).replace(".jpg", "")] = None
    return list(out)


def img_path(data_dir, isic_id):
    return os.path.join(data_dir, f"{isic_id}.jpg")


def load_labels(meta_csv):
    d = pd.read_csv(meta_csv, usecols=["isic_id", "diagnosis_1"])
    d = d[d.diagnosis_1.isin(["Benign", "Malignant"])]
    return {i: int(m) for i, m in zip(d.isic_id, d.diagnosis_1 == "Malignant")}


def load_ink(annot_dir, data_dir, diss_colours=DISS_COLOURS):
    """Single-colour ink images only (multi-colour images excluded, paper Sec 3.1 / supp 10).
    The single-colour rule is applied over all four ink colours, whatever diss_colours is."""
    colours = {}
    for c in SIM_COLOURS + DISS_COLOURS:
        for i in read_ids(os.path.join(annot_dir, "Ink_annotations", f"{c}.txt")):
            colours.setdefault(i, set()).add(c)
    single = {i: next(iter(cs)) for i, cs in colours.items() if len(cs) == 1}
    keep = lambda ids: sorted(i for i in ids if os.path.exists(img_path(data_dir, i)))
    return {
        "similar": keep(i for i, c in single.items() if c in SIM_COLOURS),
        "dissimilar": keep(i for i, c in single.items() if c in diss_colours),
    }


def parse_colours(text):
    cols = [c.strip() for c in text.split(",") if c.strip()]
    bad = [c for c in cols if c not in DISS_COLOURS]
    if not cols or bad:
        raise SystemExit(f"--dissimilar_colours must be a comma-separated subset of {DISS_COLOURS}, got {text!r}")
    return tuple(dict.fromkeys(cols))


def cap(ids, n, seed):
    if n is None or len(ids) <= n:
        return ids
    return random.Random(seed).sample(ids, n)


def build_splits(args, labels, exclude):
    """5-fold stratified CV on the artefact-free planar training list; fold = test set,
    10% of the remaining training part (stratified) = validation set."""
    ids = [i for i in read_ids(args.train_list)
           if i in labels and i not in exclude and os.path.exists(img_path(args.data_dir, i))]
    y = np.array([labels[i] for i in ids])
    skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    tr_idx, te_idx = list(skf.split(ids, y))[args.fold]
    tr_idx, va_idx = train_test_split(tr_idx, test_size=0.1, stratify=y[tr_idx], random_state=args.seed)
    return [ids[i] for i in tr_idx], [ids[i] for i in va_idx], [ids[i] for i in te_idx]


def load_split_files(args, labels):
    out = []
    for path in (args.train_split, args.val_split, args.test_split):
        ids = [i for i in read_ids(path)
               if i in labels and os.path.exists(img_path(args.data_dir, i))]
        out.append(ids)
    return out


def channel_stats(paths):
    s, ss, n = np.zeros(3), np.zeros(3), 0
    for p in paths:
        a = np.asarray(Image.open(p).convert("RGB").resize((IMG, IMG), Image.BILINEAR),
                       dtype=np.float64).reshape(-1, 3) / 255.0
        s += a.sum(0)
        ss += (a * a).sum(0)
        n += a.shape[0]
    mean = s / n
    return mean.tolist(), np.sqrt(ss / n - mean ** 2).tolist()


def make_tfm(train, mean, std):
    ops = [T.Resize((IMG, IMG))]
    if train:
        ops += [T.RandomRotation(45), T.RandomCrop(IMG, padding=25),
                T.RandomHorizontalFlip(0.5), T.RandomPerspective(distortion_scale=0.2, p=0.5)]
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


class ImgDS(Dataset):
    def __init__(self, data_dir, ids, ys, tfm):
        self.paths = [img_path(data_dir, i) for i in ids]
        self.ys, self.tfm = ys, tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        return self.tfm(Image.open(self.paths[k]).convert("RGB")), self.ys[k]


def make_loader(args, ids, ys, tfm, shuffle):
    return DataLoader(ImgDS(args.data_dir, ids, ys, tfm), batch_size=args.batch_size,
                      shuffle=shuffle, num_workers=args.num_workers)


def build_model():
    m = torchvision.models.resnet18(weights=None, num_classes=2)  # trained from scratch, He init
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    return m


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / max(total, 1)


def train(model, tr_loader, va_loader, epochs, device, ckpt, accum_steps=1, checkpoint="best"):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    # paper: milestones 150/300/450 of 600 steps; scaled to the epoch budget
    milestones = sorted({max(1, round(epochs * m / 600)) for m in (150, 300, 450)})
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1)
    # Gradient accumulation: each optimiser update is the mean loss over one group of
    # accum_steps micro-batches (= one batch of batch_size * accum_steps samples). The
    # last, smaller group of an epoch is also stepped. Per-sample sums are divided by the
    # group's real sample count, so uneven micro-batches are weighted correctly.
    crit = nn.CrossEntropyLoss(reduction="sum")
    n = len(tr_loader.dataset)
    bs = tr_loader.batch_size
    sizes = [min(bs, n - j * bs) for j in range(-(-n // bs))]
    group_n = [sum(sizes[g:g + accum_steps]) for g in range(0, len(sizes), accum_steps)]
    best = -1.0
    va = -1.0
    for ep in range(epochs):
        model.train()
        tot = 0.0
        opt.zero_grad()
        for i, (x, y) in enumerate(tr_loader):
            x, y = x.to(device), y.to(device)
            loss_sum = crit(model(x), y)
            (loss_sum / group_n[i // accum_steps]).backward()
            tot += loss_sum.item()
            if (i + 1) % accum_steps == 0 or i + 1 == len(sizes):
                opt.step()
                opt.zero_grad()
        sched.step()
        va = accuracy(model, va_loader, device)
        print(f"epoch {ep + 1}/{epochs} train_loss={tot / n:.4f} val_acc={va:.4f}", flush=True)
        if va > best:
            best = va
            if checkpoint == "best":
                torch.save(model.state_dict(), ckpt)
    if checkpoint == "best":
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        print(f"best val_acc={best:.4f} (checkpoint {ckpt})", flush=True)
    else:
        torch.save(model.state_dict(), ckpt)  # final-epoch model, no selection on validation
        print(f"using final-epoch model, val_acc={va:.4f} (checkpoint {ckpt})", flush=True)


def forward_all(m, x):
    """Logits, penultimate pooled features, and GAP-pooled outputs of the 8 residual blocks."""
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    blocks = []
    for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
        for blk in layer:
            x = blk(x)
            blocks.append(x.mean((2, 3)))
    feat = torch.flatten(m.avgpool(x), 1)
    return m.fc(feat), feat, blocks


@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    logits, feats, blocks = [], [], [[] for _ in range(N_BLOCKS)]
    for x, _ in loader:
        lg, f, bl = forward_all(model, x.to(device))
        logits.append(lg.cpu())
        feats.append(f.cpu())
        for k, b in enumerate(bl):
            blocks[k].append(b.cpu())
    return {"logits": torch.cat(logits), "feat": torch.cat(feats),
            "blocks": [torch.cat(b) for b in blocks]}


def msp(ex):
    return F.softmax(ex["logits"], 1).max(1).values.numpy()


def odin_scores(model, loader, device, temp, eps):
    """ODIN: temperature scaling + input perturbation x' = x - eps*sign(grad of -log S_yhat(x;T))."""
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device).requires_grad_(True)
        logits = model(x) / temp
        loss = F.cross_entropy(logits, logits.argmax(1).detach())
        grad = torch.autograd.grad(loss, x)[0]
        x2 = x.detach() - eps * grad.sign()
        with torch.no_grad():
            out.append(F.softmax(model(x2) / temp, 1).max(1).values.cpu())
    return torch.cat(out).numpy()


def react_scores(fit_feat, q_feat, fc, p):
    """ReAct: clip penultimate activations at the p-th percentile of ID training features,
    then energy score logsumexp(fc(clipped)); higher = more ID."""
    c = float(np.quantile(fit_feat.numpy().ravel(), p))
    logits = F.linear(q_feat.clamp(max=c), fc.weight.detach().cpu(), fc.bias.detach().cpu())
    return torch.logsumexp(logits, 1).numpy()


def maha_fit(x_train, y_train):
    X = x_train.double()
    y = torch.as_tensor(y_train)
    mus = torch.stack([X[y == c].mean(0) for c in (0, 1)])
    cov = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64)
    for c in (0, 1):
        Xc = X[y == c] - mus[c]
        cov += Xc.T @ Xc
    prec = torch.linalg.pinv(cov / len(X))  # tied class-conditional covariance
    return mus, prec


def maha_scores(mus, prec, x):
    X = x.double()
    d = []
    for mu in mus:
        diff = X - mu
        d.append(((diff @ prec) * diff).sum(1))
    return -torch.stack(d, 1).min(1).values.numpy()  # higher = more ID


def knn_scores(bank, q_feat, ks):
    """Deep kNN (Sun et al.): L2-normalised penultimate features, score = -distance to k-th ID neighbour."""
    ks = [k for k in ks if k <= bank.shape[0]]  # smoke runs have tiny banks
    K = max(ks)
    q = F.normalize(q_feat, dim=1)
    D = torch.cat([torch.cdist(c, bank).topk(K, dim=1, largest=False).values for c in q.split(512)])
    return {k: -D[:, k - 1].numpy() for k in ks}


def ood_metrics(s_id, s_ood):
    """AUROC (ID positive); FPR at TPR80 (fraction of OOD accepted when 80% of ID is accepted);
    AURC = mean over coverage of the OOD fraction among the most-ID-like accepted samples."""
    s = np.concatenate([s_id, s_ood])
    y = np.concatenate([np.ones(len(s_id)), np.zeros(len(s_ood))])
    auroc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    fpr80 = fpr[np.searchsorted(tpr, 0.8, side="left")]
    order = np.argsort(-s, kind="stable")
    risk = np.cumsum((1 - y)[order]) / np.arange(1, len(s) + 1)
    return float(auroc), float(risk.mean()), float(fpr80)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default="/data", help="ISIC jpgs")
    p.add_argument("--metadata", default="/data/metadata.csv")
    p.add_argument("--annot_dir", default="/paper/annotations/ISIC")
    p.add_argument("--train_list", default="/paper/annotations/ISIC/Training data/training_data.txt")
    p.add_argument("--train_split", help="optional fixed split files (one ID per line); give all three")
    p.add_argument("--val_split")
    p.add_argument("--test_split")
    p.add_argument("--out_csv", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, default=0, choices=range(5))
    p.add_argument("--epochs", type=int, default=30, help="max 30 (shared budget)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="cap each split/OOD set (smoke tests)")
    p.add_argument("--ckpt_dir", default=None, help="default: directory of --out_csv")
    p.add_argument("--checkpoint", choices=["best", "last"], default="best",
                   help="best: epoch with the best validation accuracy; last: final-epoch model")
    p.add_argument("--accum_steps", type=int, default=1,
                   help="gradient accumulation: micro-batches of --batch_size per optimiser update")
    p.add_argument("--dissimilar_colours", default=",".join(DISS_COLOURS),
                   help="comma-separated subset of green,purple,black (paper default: all three; "
                        "'black' gives the black-only dissimilar set)")
    args = p.parse_args()
    if args.epochs > 30:
        raise SystemExit("epoch budget is at most 30")
    if args.accum_steps < 1:
        raise SystemExit("--accum_steps must be >= 1")
    diss_colours = parse_colours(args.dissimilar_colours)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} seed={args.seed} fold={args.fold}", flush=True)

    labels = load_labels(args.metadata)
    ink = load_ink(args.annot_dir, args.data_dir, diss_colours)
    print(f"dissimilar colours={list(diss_colours)}", flush=True)
    exclude = set(read_ids(os.path.join(args.annot_dir, "Ink_annotations", "ink_annotation.txt")))
    exclude |= set(read_ids(os.path.join(args.annot_dir, "Colour_chart", "colour_chart.txt")))

    if args.train_split or args.val_split or args.test_split:
        if not (args.train_split and args.val_split and args.test_split):
            raise SystemExit("give --train_split, --val_split and --test_split together")
        tr_ids, va_ids, te_ids = load_split_files(args, labels)
    else:
        tr_ids, va_ids, te_ids = build_splits(args, labels, exclude)

    tr_ids = cap(tr_ids, args.limit, args.seed)
    va_ids = cap(va_ids, args.limit, args.seed)
    te_ids = cap(te_ids, args.limit, args.seed)
    sim_ids = cap(ink["similar"], args.limit, args.seed)
    dis_ids = cap(ink["dissimilar"], args.limit, args.seed)
    print(f"train={len(tr_ids)} val={len(va_ids)} id_test={len(te_ids)} "
          f"ink_similar={len(sim_ids)} ink_dissimilar={len(dis_ids)}", flush=True)
    ytr = [labels[i] for i in tr_ids]
    yva = [labels[i] for i in va_ids]
    yte = [labels[i] for i in te_ids]

    mean, std = channel_stats([img_path(args.data_dir, i) for i in tr_ids])
    tr_tfm = make_tfm(True, mean, std)
    ev_tfm = make_tfm(False, mean, std)
    tr_loader = make_loader(args, tr_ids, ytr, tr_tfm, shuffle=True)
    va_loader = make_loader(args, va_ids, yva, ev_tfm, shuffle=False)

    out_dir = args.ckpt_dir or os.path.dirname(os.path.abspath(args.out_csv))
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, f"{args.checkpoint}_seed{args.seed}_fold{args.fold}.pt")
    model = build_model().to(device)
    print(f"batch_size={args.batch_size} accum_steps={args.accum_steps} "
          f"effective_batch={args.batch_size * args.accum_steps} checkpoint={args.checkpoint}", flush=True)
    train(model, tr_loader, va_loader, args.epochs, device, ckpt,
          accum_steps=args.accum_steps, checkpoint=args.checkpoint)

    fit_loader = make_loader(args, tr_ids, ytr, ev_tfm, shuffle=False)
    te_loader = make_loader(args, te_ids, yte, ev_tfm, shuffle=False)
    sim_loader = make_loader(args, sim_ids, [-1] * len(sim_ids), ev_tfm, shuffle=False)
    dis_loader = make_loader(args, dis_ids, [-1] * len(dis_ids), ev_tfm, shuffle=False)
    fit = extract(model, fit_loader, device)
    te = extract(model, te_loader, device)
    sim = extract(model, sim_loader, device)
    dis = extract(model, dis_loader, device)

    # every setting -> scores on (ID test, similar ink, dissimilar ink)
    grid = {m: [] for m in METHODS}
    grid["MCP"].append(("-", msp(te), msp(sim), msp(dis)))
    for t, e in ODIN_GRID:
        grid["ODIN"].append((f"T={t},eps={e}",
                             odin_scores(model, te_loader, device, t, e),
                             odin_scores(model, sim_loader, device, t, e),
                             odin_scores(model, dis_loader, device, t, e)))
    for pct in REACT_GRID:
        fc = model.fc
        grid["ReAct"].append((f"p={pct}",
                              react_scores(fit["feat"], te["feat"], fc, pct),
                              react_scores(fit["feat"], sim["feat"], fc, pct),
                              react_scores(fit["feat"], dis["feat"], fc, pct)))
    for layer in range(N_BLOCKS):
        mus, prec = maha_fit(fit["blocks"][layer], ytr)
        grid["Mahalanobis"].append((f"block={layer}",
                                    maha_scores(mus, prec, te["blocks"][layer]),
                                    maha_scores(mus, prec, sim["blocks"][layer]),
                                    maha_scores(mus, prec, dis["blocks"][layer])))
    bank = F.normalize(fit["feat"], dim=1)
    k_te = knn_scores(bank, te["feat"], KNN_GRID)
    k_sim = knn_scores(bank, sim["feat"], KNN_GRID)
    k_dis = knn_scores(bank, dis["feat"], KNN_GRID)
    for k in k_te:
        grid["KNN"].append((f"k={k}", k_te[k], k_sim[k], k_dis[k]))

    grid_rows, main_rows, delta_rows = [], [], []
    for m in METHODS:
        per_art = {}
        for art, idx in (("similar", 2), ("dissimilar", 3)):
            scored = []
            for cfg in grid[m]:
                s_id, s_ood = cfg[1], cfg[idx]
                auroc, aurc, fpr80 = ood_metrics(s_id, s_ood)
                scored.append((cfg[0], auroc, aurc, fpr80))
            best = max(range(len(scored)), key=lambda j: scored[j][1])
            per_art[art] = scored[best]
            for j, (name, a, r, f) in enumerate(scored):
                grid_rows.append([m, name, art, args.fold, f"{a:.6f}", f"{r:.6f}", f"{f:.6f}",
                                  j == best])
        for art in ("similar", "dissimilar"):
            name, a, r, f = per_art[art]
            main_rows.append([m, "ink", art, args.fold, f"{a:.6f}", f"{r:.6f}", f"{f:.6f}"])
        delta_rows.append([m, args.fold, f"{per_art['similar'][1] - per_art['dissimilar'][1]:.6f}"])
        print(f"{m}: similar={per_art['similar'][0]} AUROC={per_art['similar'][1]:.4f} | "
              f"dissimilar={per_art['dissimilar'][0]} AUROC={per_art['dissimilar'][1]:.4f}", flush=True)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "artefact", "similar/dissimilar", "fold", "AUROC", "AURC", "FPR@TPR80"])
        w.writerows(main_rows)
    with open(args.out_csv + "_grid", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "config", "artefact", "fold", "AUROC", "AURC", "FPR@TPR80", "selected"])
        w.writerows(grid_rows)
    with open(args.out_csv + "_delta", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "fold", "delta_AUROC"])
        w.writerows(delta_rows)
    print(f"wrote {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
