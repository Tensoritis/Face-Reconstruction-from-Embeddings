#!/usr/bin/env bash
# Builds data/manifests/celeba_full_long_v2_usable.jsonl, the identity-split manifest used by the v3 study.
# Same commands, seed and order as the original run. Run from anywhere; takes hours (dlib on ~200k images).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PY:-python}"
WORKERS="${WORKERS:-8}"
NAME=celeba_full_long_v2
RAW=data/raw/celeba
M=data/manifests

# Downloads from the Google Drive IDs listed in acquisition.py and checks published MD5s.
# If Drive refuses, place img_align_celeba.zip, identity_CelebA.txt and list_eval_partition.txt in $RAW yourself.
if [[ ! -f $RAW/img_align_celeba.zip || ! -f $RAW/identity_CelebA.txt ]]; then
  $PY -m face_reconstruction.acquisition download --datasets celeba --workers 1
fi
[[ -d $RAW/images/img_align_celeba ]] || $PY -m face_reconstruction.acquisition extract $RAW/img_align_celeba.zip $RAW/images

$PY -m face_reconstruction prepare --images $RAW/images/img_align_celeba --dataset celeba \
  --identity-file $RAW/identity_CelebA.txt --output $M/${NAME}_all_raw.jsonl --workers "$WORKERS" --seed 42
$PY -m face_reconstruction mix --manifests $M/${NAME}_all_raw.jsonl --seed 42 --output $M/${NAME}_selected_raw.jsonl
# encode exits 1 when some images have no single detectable face; filter-encodings then excludes them explicitly.
$PY -m face_reconstruction encode --manifest $M/${NAME}_selected_raw.jsonl --output data/cache/${NAME}_raw_dlib \
  --box detect --workers "$WORKERS" || [[ -f data/cache/${NAME}_raw_dlib/index.json ]]
$PY -m face_reconstruction filter-encodings --manifest $M/${NAME}_selected_raw.jsonl --embeddings data/cache/${NAME}_raw_dlib \
  --output-manifest $M/${NAME}_usable.jsonl --output-cache data/cache/${NAME}_dlib
