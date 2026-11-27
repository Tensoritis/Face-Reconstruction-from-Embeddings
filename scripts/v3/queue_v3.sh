#!/usr/bin/env bash
# Full v3 study, stage by stage, resumable: finished runs (train.exit + metrics_val.json) are skipped,
# interrupted runs resume from last.pt. Run inside tmux from the project root:
#   MANIFEST=data/manifests/celeba_full_long_v2_usable.jsonl bash scripts/v3/queue_v3.sh
# Optional: FFHQ_MANIFEST=... FFHQ_CACHE=... (unlabelled real faces for the discriminator, stage 3)
#           ATTR_FILE=path/to/list_attr_celeba.txt   ADAFACE_REPO=... ADAFACE_CKPT=...   STAGES="0 1 2 3"
set -uo pipefail
cd "${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-python}"
M="$PY -m face_reconstruction.v3"
MANIFEST="${MANIFEST:?set MANIFEST to the identity-split CelebA manifest (jsonl)}"
CACHE="${CACHE:-data/cache_v3/celeba}"
STAGES="${STAGES:-0 1 2 3}"
WORKERS="${WORKERS:-4}"
mkdir -p reports configs/v3 runs/v3
LOG=reports/queue-v3.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
FAILED=0

run_cfg() {  # train (resumable) + validation metrics for one config
  local cfg="$1" rd
  rd=$($PY -c "import yaml,sys;print(yaml.safe_load(open('$cfg'))['run_dir'])")
  if [[ -f "$rd/metrics_val.json" ]]; then return 0; fi
  say "train $cfg"
  if ! $M train --config "$cfg" --auto-resume >> "$LOG" 2>&1; then say "FAILED train $cfg"; FAILED=$((FAILED+1)); return 1; fi
  if ! $M evaluate --run "$rd" --split val >> "$LOG" 2>&1; then say "FAILED evaluate $rd"; FAILED=$((FAILED+1)); return 1; fi
}
run_dir_of() { $PY -c "import yaml;print(yaml.safe_load(open('$1'))['run_dir'])"; }

if has_stage 0; then
  say "stage 0: preflight and caching"
  [[ -f "$CACHE/codes/arcface.ok.npy" ]] || $M extract-base --manifest "$MANIFEST" --cache "$CACHE" --workers 8 --gpu >> "$LOG" 2>&1
  [[ -f "$CACHE/images_128.npy" ]] || $M cache-images --manifest "$MANIFEST" --cache "$CACHE" --sizes 64 128 >> "$LOG" 2>&1
  [[ -f "$CACHE/codes/dlib128.ok.npy" ]] || $M encode-dlib --manifest "$MANIFEST" --cache "$CACHE" --workers 8 >> "$LOG" 2>&1
  $M encode-codes --manifest "$MANIFEST" --cache "$CACHE" --names facenet adaface clip dino >> "$LOG" 2>&1
  if [[ -n "${ATTR_FILE:-}" ]]; then $M appearance --manifest "$MANIFEST" --cache "$CACHE" --attr-file "$ATTR_FILE" >> "$LOG" 2>&1
  else $M appearance --manifest "$MANIFEST" --cache "$CACHE" >> "$LOG" 2>&1; fi
  $M sweep-stage1 --manifest "$MANIFEST" --cache "$CACHE" --workers "$WORKERS" >> "$LOG" 2>&1
  $M baselines --config configs/v3/stage1/s1_E1_s42.yaml --output runs/v3/baselines.json >> "$LOG" 2>&1 || say "baselines failed (non-fatal)"
fi

if has_stage 1; then
  say "stage 1: input codes"
  for cfg in configs/v3/stage1/*.yaml; do
    # skip arms whose code could not be built (e.g. AdaFace without weights)
    code=$($PY - "$cfg" <<'PYEOF'
import sys, yaml, pathlib
c = yaml.safe_load(open(sys.argv[1]))
cache = pathlib.Path(c["cache"])
missing = [n for n in c["codes"] if not (cache / "codes" / f"{n}.ok.npy").exists()]
print(",".join(missing))
PYEOF
)
    if [[ -n "$code" ]]; then say "skip $cfg (missing code: $code)"; continue; fi
    run_cfg "$cfg"
  done
  $M select --runs runs/v3/stage1 --baseline E0 --arms 'E[0-9]' --output runs/v3/stage1_winner.json >> "$LOG" 2>&1 || say "select failed"
  W=$($PY -c "import json;print(json.load(open('runs/v3/stage1_winner.json'))['winner'])")
  say "stage 1 winner: $W"
  $M sweep-stage1 --manifest "$MANIFEST" --cache "$CACHE" --workers "$WORKERS" --sweep-from "$W" >> "$LOG" 2>&1
  for cfg in configs/v3/stage1_dim/*.yaml; do run_cfg "$cfg"; done
fi

if has_stage 2; then
  say "stage 2: losses and decoders"
  $M sweep-stage2 --manifest "$MANIFEST" --cache "$CACHE" --workers "$WORKERS" --from-winner runs/v3/stage1_winner.json >> "$LOG" 2>&1
  for cfg in configs/v3/stage2/*_s42.yaml; do run_cfg "$cfg"; done
  $M select --runs runs/v3/stage2 --baseline L0 --arms 'L[0-9]' --output runs/v3/stage2_pass1.json >> "$LOG" 2>&1
  TOP=$($PY -c "import json;print(','.join(json.load(open('runs/v3/stage2_pass1.json'))['top2']))")
  say "stage 2 top arms: $TOP -> extra seeds"
  $M sweep-stage2 --manifest "$MANIFEST" --cache "$CACHE" --workers "$WORKERS" --from-winner runs/v3/stage1_winner.json --arms "$TOP" --seeds 43,44 >> "$LOG" 2>&1
  for arm in ${TOP//,/ }; do for cfg in configs/v3/stage2/s2_${arm}_s43.yaml configs/v3/stage2/s2_${arm}_s44.yaml; do run_cfg "$cfg"; done; done
  $M select --runs runs/v3/stage2 --baseline L0 --arms 'L[0-9]' --output runs/v3/stage2_winner.json >> "$LOG" 2>&1
  say "stage 2 winner: $($PY -c "import json;print(json.load(open('runs/v3/stage2_winner.json'))['winner'])")"
fi

if has_stage 3; then
  say "stage 3: data mixes, final seeds, sealed test"
  W2=$($PY -c "import json;print(json.load(open('runs/v3/stage2_winner.json'))['winner'])")
  RECIPE="configs/v3/stage2/s2_${W2}_s42.yaml"
  FF=(); [[ -n "${FFHQ_CACHE:-}" ]] && FF=(--ffhq-cache "$FFHQ_CACHE" --ffhq-manifest "$FFHQ_MANIFEST")
  $M sweep-stage3 --manifest "$MANIFEST" --cache "$CACHE" --workers "$WORKERS" --recipe "$RECIPE" "${FF[@]}" >> "$LOG" 2>&1
  for cfg in configs/v3/stage3/s3_M*_s42.yaml; do run_cfg "$cfg"; done
  $M select --runs runs/v3/stage3 --baseline M0_celeba --arms 'M.*' --output runs/v3/stage3_mix.json >> "$LOG" 2>&1 || true
  MIX=$($PY -c "import json;print(json.load(open('runs/v3/stage3_mix.json'))['winner'])" 2>/dev/null || echo M0_celeba)
  say "data mix winner: $MIX"
  $M sweep-stage3 --manifest "$MANIFEST" --cache "$CACHE" --workers "$WORKERS" --recipe "$RECIPE" "${FF[@]}" --final-only --final-mix "$MIX" >> "$LOG" 2>&1
  for cfg in configs/v3/stage3/s3_final_s*.yaml; do run_cfg "$cfg"; done
  for cfg in configs/v3/stage3/s3_final_s*.yaml; do
    rd=$(run_dir_of "$cfg")
    [[ -f "$rd/metrics_test.json" ]] || $M evaluate --run "$rd" --split test --sealed-ok >> "$LOG" 2>&1
  done
fi
say "queue finished, failures: $FAILED"
echo "$FAILED" > reports/v3-queue.exit
