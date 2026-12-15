#!/usr/bin/env bash
# Reproduce the recipe behind the shipped Qwen3.5-2B trauma model and the Sapiens2 segmenter.
# Reconstructed from the upstream run notes; see training/README.md for what is and is not exact.
#
#   TRAIN=../data/split/train.jsonl VAL=../data/split/val.jsonl \
#   IMG=../data/gallery_train OUT=../runs/control ./train_control.sh [qwen|sapiens|all]
#
# Every step is skipped when its output already exists, so a rerun resumes.
set -euo pipefail
cd "$(dirname "$0")"

WHAT=${1:-qwen}
PY=${PY:-python}
TRAIN=${TRAIN:?set TRAIN to the training jsonl}
VAL=${VAL:?set VAL to the validation jsonl}
IMG=${IMG:?set IMG to the image root the jsonl paths are relative to}
OUT=${OUT:-../runs/control}
PROMPT=${PROMPT:-v1}
GRPO_STEPS=${GRPO_STEPS:-80}
SHIP_STEP=${SHIP_STEP:-20}
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/pipeline.log"; }

COMMON="--data $TRAIN --test $VAL --image-root $IMG --fold -1 --polygons gold --prompt $PROMPT"
AUG="--photo-aug 0.3 --photo-aug-max-ops 1"

qwen() {
  # 1. SFT: ViT LoRA + merger + decoder LoRA, batch 2 x grad-accum 4, 3 epochs
  if [ ! -f "$OUT/sft/epoch2/adapter_config.json" ]; then
    log "SFT start"
    $PY qwen_train.py $COMMON --batch 2 --grad-accum 4 --epochs 3 $AUG --output "$OUT/sft" > "$OUT/sft.log" 2>&1
  fi
  # 2. frame checker (yes/no on one claimed injury), used by GRPO as its perception reward
  if [ ! -f "$OUT/checker/epoch0/adapter_config.json" ]; then
    log "checker start"
    $PY qwen_train.py $COMMON --batch 2 --grad-accum 4 --task verify --epochs 1 --output "$OUT/checker" > "$OUT/checker.log" 2>&1
  fi
  # 3. merge SFT epoch 0 (GRPO needs answers that still vary; later epochs are too memorized)
  if [ ! -f "$OUT/sft_ep0_merged/model.safetensors" ]; then
    $PY merge_qwen_adapter.py --adapter "$OUT/sft/epoch0" --out "$OUT/sft_ep0_merged" > "$OUT/merge.log" 2>&1
  fi
  # 4. decoder-only GRPO, 80 steps
  if [ ! -f "$OUT/grpo/step$GRPO_STEPS/adapter_config.json" ]; then
    log "GRPO start ($GRPO_STEPS steps, decoder only)"
    $PY qwen_grpo.py --model "$OUT/sft_ep0_merged" --data "$TRAIN" --test "$VAL" --image-root "$IMG" \
      --prompt "$PROMPT" --checker "$OUT/checker/best" --r-wrong-type 1.0 \
      --max-steps "$GRPO_STEPS" --eval-every 20 --lr 5e-6 --prompts-per-step 12 --temperature 1.2 \
      $AUG --output "$OUT/grpo" > "$OUT/grpo.log" 2>&1
  fi
  # 5. bake the chosen GRPO step into a standalone model for vLLM (upstream shipped step 20)
  if [ ! -f "$OUT/final_step$SHIP_STEP/model.safetensors" ]; then
    $PY merge_qwen_adapter.py --base "$OUT/sft_ep0_merged" --adapter "$OUT/grpo/step$SHIP_STEP" \
      --out "$OUT/final_step$SHIP_STEP" >> "$OUT/merge.log" 2>&1
  fi
  log "Qwen done -> $OUT/final_step$SHIP_STEP"
}

sapiens() {
  # Sapiens2 7-region segmenter on all labelled crops (fold -1)
  SAP_DATA=${SAP_DATA:-corrected.train.jsonl}
  if [ ! -d "$OUT/sapiens2_regions_all/best" ]; then
    log "Sapiens2 start"
    $PY train_sapiens_regions.py --base facebook/sapiens2-seg-0.8b --data "$SAP_DATA" --fold -1 \
      --epochs 20 --batch 2 --grad-accum 4 --lr-head 2e-4 --lr-backbone 2e-5 --warmup 0.05 \
      --dice 0.5 --eval-every 3 --seed 0 --out "$OUT/sapiens2_regions_all" > "$OUT/sapiens.log" 2>&1
  fi
  log "Sapiens2 done -> $OUT/sapiens2_regions_all/best"
}

case "$WHAT" in
  qwen) qwen ;;
  sapiens) sapiens ;;
  all) sapiens; qwen ;;
  *) echo "usage: $0 [qwen|sapiens|all]"; exit 2 ;;
esac
