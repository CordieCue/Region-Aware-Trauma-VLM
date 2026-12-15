"""Eval the Qwen3-VL-2B per-region model on the 18 videos, with or without the
new vision-encoder LoRA -> isolates whether vision SFT helped.

Loads base Qwen3-VL-2B, MERGES the fold0 GRPO language adapter (the deployed
triage behavior), and optionally applies the trained vision LoRA on top. Runs the
per-region task (full frame + one region prompt, same as training) on each anchor
frame, parses the injury, scores per-region vs the casualty CSV -- the SAME weak
GT and 4-class scheme as eval_resnet.py Domain B (so numbers are comparable).

  # baseline (deployed model, no vision LoRA):
  CUDA_VISIBLE_DEVICES=0 python eval_qwen_sft.py
  # with the trained vision encoder:
  CUDA_VISIBLE_DEVICES=0 python eval_qwen_sft.py \
      --vision-adapter runs/qwen2b_vis_export/fold0/sft
"""
import os, re, json, argparse
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import prompts as P
from infer import load_gt, gt_code

BASE_MODEL = ("../weights/hf_cache/hub/"
              "models--Qwen--Qwen3-VL-2B-Instruct/snapshots")
GRPO_ADAPTER = "../weights/RFT_weights/fold0/grpo"
PRED = "infer_out_pr_trimmed/video_predictions.jsonl"   # anchor frame set
FRAMES = "frames_trimmed_clean"
GT_CSV = "../data/trimmed_videos/refined.csv"
MAX_PIXELS = 1003520
CLASSES = ["None", "Open", "Burn", "Amputation"]
CIX = {c: i for i, c in enumerate(CLASSES)}
CODE2CLS = {0: "Amputation", 1: "Open", 3: "Burn", 4: "None"}
INJ_RE = re.compile(r'"injury"\s*:\s*"([^"]+)"')


def resolve_base():
    if os.path.isdir(BASE_MODEL):
        snaps = [os.path.join(BASE_MODEL, d) for d in os.listdir(BASE_MODEL)]
        snaps = [d for d in snaps if os.path.isdir(d)]
        if snaps:
            return snaps[0]
    return "Qwen/Qwen3-VL-2B-Instruct"


def load(vision_adapter, base_model=None, skip_grpo_merge=False):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    base = base_model or resolve_base()
    proc = AutoProcessor.from_pretrained(base, max_pixels=MAX_PIXELS, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    if not skip_grpo_merge:                                  # base already has GRPO? skip.
        model = PeftModel.from_pretrained(model, GRPO_ADAPTER)   # language triage LoRA
        model = model.merge_and_unload()
    if vision_adapter:                                       # any trained LoRA (vision OR decoder-proj)
        model = PeftModel.from_pretrained(model, vision_adapter)
        model = model.merge_and_unload()
    return model, proc


def parse_injury(text):
    m = INJ_RE.findall(text)
    return m[-1] if m else None


@torch.no_grad()
def run(model, proc, limit, casualties=None):
    gt = load_gt(GT_CSV)
    vids = [json.loads(l) for l in open(PRED)]
    Y, Pr, n = [], [], 0
    for v in vids:
        cid = v["video_id"]
        if casualties and cid not in casualties:
            continue
        grow = gt.get(cid) or gt.get(os.path.basename(cid))
        for fr in v["frames"]:
            fp = os.path.join(FRAMES, cid, f"{cid}_f{fr['frame_index']:06d}.jpg")
            if not os.path.exists(fp):
                continue
            img = Image.open(fp).convert("RGB")
            for region in P.REGIONS:
                code = gt_code(grow, region)
                cls = CODE2CLS.get(code)
                if cls is None:
                    continue
                messages = [
                    {"role": "system", "content": P.SINGLE_SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": P._single_user_prompt(region)}]},
                ]
                inputs = proc.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt").to("cuda")
                out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
                gen = proc.decode(out[0][inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True)
                inj = parse_injury(gen)
                pred = inj if inj in CIX else "None"    # Closed/not_assessable/null -> None
                Y.append(CIX[cls]); Pr.append(CIX[pred]); n += 1
                if limit and n >= limit:
                    return Y, Pr
    return Y, Pr


def report(Y, Pr, title):
    print(f"\n===== {title}  [n={len(Y)}] =====")
    print("support:", {CLASSES[k]: int((np.array(Y) == k).sum()) for k in range(len(CLASSES))})
    print(classification_report(Y, Pr, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, zero_division=0, digits=3))
    cm = confusion_matrix(Y, Pr, labels=list(range(len(CLASSES))))
    print("confusion (rows=true):  " + " ".join(f"{c[:4]:>5}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"  {c:<11} " + " ".join(f"{v:>5}" for v in cm[i]))
    f = f1_score(Y, Pr, labels=[1, 2, 3], average=None, zero_division=0)
    print(f"macro-F1 (excl None) = {f.mean():.3f}  [Open {f[0]:.3f} Burn {f[1]:.3f} Amp {f[2]:.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-adapter", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--casualties", default=None,
                    help="comma-separated video_ids to score (e.g. held-out casualty9,casualty10)")
    ap.add_argument("--base-model", default=None, help="override base (e.g. a merged gold-SFT checkpoint)")
    ap.add_argument("--skip-grpo-merge", action="store_true", help="base already has fold0 GRPO baked in")
    args = ap.parse_args()
    cas = set(args.casualties.split(",")) if args.casualties else None
    tag = "base+grpo+VISION-LoRA" if args.vision_adapter else "base+grpo (baseline)"
    print(f"loading {tag} ...")
    model, proc = load(args.vision_adapter, args.base_model, args.skip_grpo_merge)
    Y, Pr = run(model, proc, args.limit, cas)
    scope = f"casualties {args.casualties}" if cas else "18 videos"
    report(Y, Pr, f"Qwen3-VL-2B per-region on {scope}  [{tag}]")


if __name__ == "__main__":
    main()
