#!/usr/bin/env bash
# Stage /workspace/text-htr-train/kaggle/stage/text-htr-v1-data for upload (symlinks are dereferenced).
# Upload yourself (this script never calls kaggle):  kaggle datasets create -p kaggle/stage/text-htr-v1-data --dir-mode zip
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
S="$R/kaggle/stage/text-htr-v1-data"
rm -rf "$S"; mkdir -p "$S"/{models-ref,data,eval,fonts,src}
cp -L "$R"/models-ref/dehtr2_model-fp32.onnx "$R"/models-ref/dehtr2_config.json "$S/models-ref/"
# ScaDS: line images + csv + metadata + licence; split manifest
mkdir -p "$S/data/scads/ground_truth" "$S/data/scads/images"
cp -rL "$R/data/scads/images/lines" "$S/data/scads/images/lines"
cp -rL "$R/data/scads/ground_truth/csv" "$S/data/scads/ground_truth/csv"
cp -L "$R"/data/scads/{README.md,license.txt} "$S/data/scads/"
cp -rL "$R/data/scads/metadata" "$S/data/scads/metadata" 2>/dev/null || true
cp -L "$R/data/split_manifest_v1.json" "$S/data/"
# fhswf parquets
cp -L "$R"/data/fhswf_?.parquet "$S/data/"
# DHSD train+test (test is eval/report only, never trained on)
tar -C "$R/data" -h --exclude='.git' --exclude='__pycache__' -cf - dhsd | tar -C "$S/data" -xf -
# text
if [[ -f "$R/data/german_wikipedia_lines.txt" ]]; then cp -L "$R/data/german_wikipedia_lines.txt" "$R/data/german_wikipedia_sources.json" "$S/data/"; elif [[ -f "$R/corpus/german_wikipedia_lines.txt" ]]; then cp -L "$R/corpus/german_wikipedia_lines.txt" "$R/corpus/german_wikipedia_sources.json" "$S/data/"; fi
# OnHW: val pkl only
for p in 1 2; do
  d="OnHW-wordsTraj_person$p/0"; mkdir -p "$S/data/onhw/$d"
  cp -L "$R"/data/onhw/$d/all_val_gt_*.pkl "$S/data/onhw/$d/"
done
# personal eval (not redistributable; keep dataset private)
cp -L "$R/eval/thomas.xnote" "$R/eval/sentences_de.txt" "$S/eval/"
# fonts + OFL licences
cp -rL "$R"/fonts/*.ttf "$S/fonts/"; cp -rL "$R/fonts/licenses" "$S/fonts/licenses"
# code
cp -r "$R/src/texthtr" "$S/src/texthtr"; find "$S/src" -name __pycache__ -prune -exec rm -rf {} +
tar -C "$R" --exclude='__pycache__' -czf "$S/src.tar.gz" src
cp -r "$R/scripts" "$S/scripts"; find "$S/scripts" -name __pycache__ -prune -exec rm -rf {} +
cp "$R/LICENSES.md" "$R/README.md" "$S/"
cp "$R/kaggle/dataset-metadata.json" "$S/dataset-metadata.json"
# sanity: no git/venv junk
find "$S" \( -name .git -o -name .venv -o -name __pycache__ \) -prune -print | grep . && { echo "junk found"; exit 1; } || true
du -sh "$S"; find "$S" -type f | wc -l
echo "staged: $S"
