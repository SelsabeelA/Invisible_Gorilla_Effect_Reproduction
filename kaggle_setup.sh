#!/usr/bin/env bash
# Kaggle setup for the ISIC full-data build (Step 2).
# UNTESTED until run on Kaggle. No `set -e`: we want the help/smoke outputs
# even when individual steps fail (e.g. a login-gated smoke test).
set -uo pipefail

echo "== [1/4] Installing isic-cli =="
pip install -q isic-cli || echo "WARNING: pip install isic-cli failed"

echo
echo "== [2/4] Patching isic_cli/session.py (IsicCliSession(base_url) -> base_url=base_url) =="
python patch_isic_cli.py || echo "WARNING: patch failed — paste the diagnostics above"

echo
echo "== [3/4] CLI help — PASTE THESE OUTPUTS BACK =="
echo "----- isic image download --help -----"
isic image download --help || echo "(image download --help failed)"
echo
echo "----- isic metadata download --help -----"
isic metadata download --help || echo "(metadata download --help failed)"

echo
echo "== [4/4] Smoke test with the smallest needed collection (61 = 2016/test) =="
SMOKE="$(mktemp -d)"
echo "Smoke dir: $SMOKE"

echo "----- metadata smoke: isic metadata download -c 61 -o ... -----"
if isic metadata download -c 61 -o "$SMOKE/meta_61.csv"; then
    echo "--- first 3 lines of the metadata CSV (PASTE BACK — fixes the schema) ---"
    head -3 "$SMOKE/meta_61.csv"
else
    echo "METADATA SMOKE FAILED (probably needs 'isic user login' on Kaggle)"
fi

echo
echo "----- image smoke: isic image download --collections 61 '2016/test/' -----"
mkdir -p "$SMOKE/img"
if (cd "$SMOKE/img" && isic image download --collections 61 '2016/test/'); then
    echo "--- what the command produced in its cwd (PASTE BACK — fixes the layout) ---"
    (cd "$SMOKE/img" && find . -maxdepth 3 | head -30 && ls -la)
else
    echo "IMAGE SMOKE FAILED (probably needs 'isic user login' on Kaggle)"
fi

echo
echo "Setup finished. Smoke artifacts kept at: $SMOKE"
echo "If the metadata CSV columns or the image-download layout differ from what"
echo "build_full_csv.py expects, we adapt the script from these real outputs."
