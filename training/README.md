# Training

Training code for the two models the inference pipeline uses:

- **Qwen3.5-2B injury classifier:** one region at a time, it sees two images, the full person crop and the same crop with everything outside the region dimmed, and returns `{"region", "injury", "visibility"}`.
- **Sapiens2 7-region segmenter:** `facebook/sapiens2-seg-0.8b` with its 29-class head replaced by background plus the seven body regions.

The files are copied from the upstream training folder, with private machine paths replaced by `../weights/` and `../data/`. Run every script from this folder, because they use script-local imports. No data, labels or weights are included.

## Recipe behind the shipped weights

[`train_control.sh`](train_control.sh) runs the steps below in order. It is reconstructed from the upstream run notes, because the exact launcher for the final GRPO run was not kept.

| Step | Script | Settings |
| --- | --- | --- |
| 1. SFT | `qwen_train.py` | ViT LoRA + merger + decoder LoRA, batch 2 × grad-accum 4, 3 epochs, prompt `v1`, gold polygons, photometric augmentation 0.3 |
| 2. Frame checker | `qwen_train.py --task verify` | Yes/no on one claimed injury, 1 epoch; GRPO uses it as a perception reward |
| 3. Merge | `merge_qwen_adapter.py` | SFT epoch 0 baked into the base model |
| 4. GRPO | `qwen_grpo.py` | Decoder-only LoRA, 80 steps, lr 5e-6, 12 prompts per step, temperature 1.2, `--r-wrong-type 1.0` |
| 5. Ship | `merge_qwen_adapter.py --base` | GRPO step 20 merged onto step 3's model |
| Segmenter | `train_sapiens_regions.py` | 20 epochs, batch 2 × grad-accum 4, head lr 2e-4, backbone lr 2e-5, CE + 0.5 Dice |

```bash
TRAIN=../data/split/train.jsonl VAL=../data/split/val.jsonl \
IMG=../data/gallery_train OUT=../runs/control ./train_control.sh qwen
SAP_DATA=../data/corrected.train.jsonl OUT=../runs/control ./train_control.sh sapiens
```

Both models in the upstream run were trained on every labelled frame except a set of held-out casualties, so they could be scored on the held-out set. `eval_casualty_qwen.py` gives that casualty-level score.

## Files

| File | Role |
| --- | --- |
| `qwen_train.py` | SFT for the injury classifier and the frame checker |
| `qwen_grpo.py` | GRPO with class-weighted rewards, a token-level advantage and the frame-checker reward |
| `merge_qwen_adapter.py` | Bakes a LoRA adapter into a standalone model that vLLM can serve |
| `eval_casualty_qwen.py` | Casualty-level evaluation of adapters on pre-segmented galleries |
| `train_sapiens_regions.py` | Sapiens2 region segmenter fine-tuning |
| `prompts.py`, `region_views.py`, `photo_aug.py` | Prompts, the dimmed second view and augmentation; must match inference |
| `train_rft.py`, `rewards.py` | Data loading, folds and class balancing, imported by the trainers |
| `infer.py`, `evidence_agg.py`, `eval_qwen_sft.py`, `internvl_train.py` | Earlier experiments; kept because the evaluation code imports them |
| `sapiens_regions.py`, `region_eval.py`, `ab_region_eval.py`, `finetune_densepose_regions.py`, `densepose_dataset.py` | Segmenter inference and region metrics, imported by `train_sapiens_regions.py` |

## Data format

Training rows are JSON Lines, one person crop per row, with gold region polygons and per-region injury labels. Their `image_local` paths are resolved against `--image-root`. Injury classes are Amputation, Open, Closed, Burn and None; `not_assessable` marks a region the crop does not show.

## Limits

- The scripts are the newest upstream copies. The Qwen scripts are dated after the shipped run started, and the Sapiens2 script after its weights, so later options exist that those runs did not use. The defaults leave them off.
- `qwen_grpo.py` appends any flags it finds in a `grpo_extra_args.txt` file placed next to it. Upstream used this to change a queued run; delete the file if you are not using it.
- The upstream runs used one 80 GB A100. SFT at batch 2 needs about 47 GB.
- The prompt version and the pixel budget must match between training and serving, or the served model receives inputs it was not trained on.
