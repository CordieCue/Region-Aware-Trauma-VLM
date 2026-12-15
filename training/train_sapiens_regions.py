"""Fine-tune Sapiens2 body-part segmentation into our 7-region segmenter.

Zero-shot Sapiens2 outlines the casualty very well but labels a dressed body as
CLOTHING (Upper/Lower_Clothing, Apparel) -- only exposed skin gets a limb class.
Our gold polygons label the REGION regardless of clothing, which is exactly the
missing supervision. So: keep the 814M backbone + 13M head, replace the 29-way
classifier with 8 classes (background + prompts.REGIONS), and train on
corrected.train.jsonl.

  * classifier warm-start: each new class = mean of the Sapiens2 class weights it
    covers (Arm-Left <- Left_Upper/Lower_Arm, Left_Hand, Upper_Clothing, ...), so
    step 0 already behaves like the zero-shot mapping instead of random.
  * orientation: landscape crops (lying casualties) are rotated to portrait exactly
    as at inference (sapiens_regions); training picks +90/-90 at random.
  * letterbox, no distortion; padded pixels are IGNORED (255), not background.
  * horizontal flip WITH Left<->Right label swap (a mirrored person's left arm is
    drawn where the right arm was) -- the correct way to flip for laterality.
  * loss: cross-entropy + 0.5 * soft Dice (small regions like Head/Arms).
  * eval: sapiens_regions.SapiensRegions on the held-out fold -> the SAME metrics as
    region_eval.py / ab_region_eval.py (presence recall, mIoU, L/R flip ...).

  # CV fold (train folds != k, score fold k):
  python train_sapiens_regions.py --fold 0 --out runs/sapiens2_regions_f0
  # final model on all 509 rows, scored on the 21 held-out crops:
  python train_sapiens_regions.py --fold -1 --out runs/sapiens2_regions_all
  # quick plumbing check:
  python train_sapiens_regions.py --fold 0 --out /tmp/sap_smoke --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

import finetune_densepose_regions as FT
import region_eval as RE
import ab_region_eval as AB
import sapiens_regions as SR

REGIONS = SR.FT_REGIONS                         # == prompts.REGIONS
NCLS = len(REGIONS) + 1
IGNORE = 255
# draw order: big regions first, small ones on top
DRAW = ["Torso-Front", "Torso-Back", "Leg-Right", "Leg-Left", "Arm-Right", "Arm-Left", "Head"]
SWAP = {REGIONS.index(a) + 1: REGIONS.index(b) + 1 for a, b in
        [("Arm-Right", "Arm-Left"), ("Arm-Left", "Arm-Right"),
         ("Leg-Right", "Leg-Left"), ("Leg-Left", "Leg-Right")]}
# Sapiens2 classes that seed each new class (index 0 = background)
SEED = {0: [SR.BG],
        1: SR.GROUPS["Head"],
        2: [SR.TORSO, SR.UPPER_CLOTH], 3: [SR.TORSO, SR.UPPER_CLOTH],
        4: SR.GROUPS["Arm-Right"] + [SR.UPPER_CLOTH], 5: SR.GROUPS["Arm-Left"] + [SR.UPPER_CLOTH],
        6: SR.GROUPS["Leg-Right"] + [SR.LOWER_CLOTH], 7: SR.GROUPS["Leg-Left"] + [SR.LOWER_CLOTH]}


def load_rows(path, fold, split):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if fold < 0:
        return rows
    return [r for r in rows if (int(r["fold"]) == fold) == (split == "val")]


def label_map(row, W, H):
    lab = np.zeros((H, W), np.uint8)
    by = {rg["region"]: rg for rg in row["regions"]}
    for name in DRAW:
        rg = by.get(name)
        if rg and rg.get("polygon") and len(rg["polygon"]) >= 3:
            pts = np.array([[int(x * W), int(y * H)] for x, y in rg["polygon"]], np.int32)
            cv2.fillPoly(lab, [pts], REGIONS.index(name) + 1)
    return lab


class RegionSegDataset(Dataset):
    def __init__(self, rows, proc, train, photo_aug=0.0):
        self.rows, self.proc, self.train = rows, proc, train
        self.photo_aug = photo_aug if train else 0.0
        self.mean = tuple(int(255 * m) for m in proc.image_mean)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(FT._remap(r["image_local"])).convert("RGB")
        W, H = img.size
        lab = label_map(r, W, H)
        if W > 1.15 * H:                                   # lying casualty -> portrait
            k = random.choice([1, 3]) if self.train else 1
            img = img.rotate(90 * k, expand=True)
            lab = np.ascontiguousarray(np.rot90(lab, k))
        if self.train and random.random() < 0.5:            # mirror + swap L/R labels
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            lab = lab[:, ::-1].copy()
            sw = lab.copy()
            for a, b in SWAP.items():
                sw[lab == a] = b
            lab = sw
        if self.train:
            for E in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                img = E(img).enhance(random.uniform(0.75, 1.25))
        if self.photo_aug > 0:                  # stronger image-quality degradation
            import photo_aug
            img = photo_aug.augment(img, self.photo_aug)
        # letterbox into the 768x1024 canvas (optionally jittered scale / position)
        w, h = img.size
        s = min(SR.CANVAS_W / w, SR.CANVAS_H / h)
        if self.train:
            s *= random.uniform(0.8, 1.0)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        ox = random.randint(0, SR.CANVAS_W - nw) if self.train else (SR.CANVAS_W - nw) // 2
        oy = random.randint(0, SR.CANVAS_H - nh) if self.train else (SR.CANVAS_H - nh) // 2
        canvas = Image.new("RGB", (SR.CANVAS_W, SR.CANVAS_H), self.mean)
        canvas.paste(img.resize((nw, nh), Image.BILINEAR), (ox, oy))
        L = np.full((SR.CANVAS_H, SR.CANVAS_W), IGNORE, np.uint8)
        L[oy:oy + nh, ox:ox + nw] = cv2.resize(lab, (nw, nh), interpolation=cv2.INTER_NEAREST)
        px = self.proc(images=canvas, return_tensors="pt")["pixel_values"][0]
        return px, torch.from_numpy(L.astype(np.int64))


def dice_loss(logits, target):
    valid = (target != IGNORE)
    t = target.clone(); t[~valid] = 0
    oh = F.one_hot(t, NCLS).permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
    p = logits.softmax(1) * valid.unsqueeze(1)
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    present = oh.sum((0, 2, 3)) > 0
    d = 1 - (2 * inter + 1) / (den + 1)
    return d[1:][present[1:]].mean() if present[1:].any() else logits.sum() * 0


def warm_start(model):
    """Initialise the new 8-way classifier from the pretrained 29-way one."""
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download
    src = hf_hub_download(model.config._name_or_path, "model.safetensors")
    with safe_open(src, "pt") as f:
        # on disk the classifier is `conv_seg`; transformers renames it `predictor` on load
        key = next(k for k in ("decode_head.conv_seg", "decode_head.predictor")
                   if f"{k}.weight" in f.keys())
        w29 = f.get_tensor(f"{key}.weight").float()
        b29 = f.get_tensor(f"{key}.bias").float()
    pr = model.decode_head.predictor
    with torch.no_grad():
        for c, ids in SEED.items():
            pr.weight[c] = w29[ids].mean(0).to(pr.weight.dtype)
            pr.bias[c] = b29[ids].mean(0).to(pr.bias.dtype)


def eval_records(fold):
    if fold < 0:
        return AB.val_records()                                    # the 21 held-out crops
    recs = []
    for r in load_rows("corrected.train.jsonl", fold, "val"):
        img = FT._remap(r["image_local"])
        gt = {rg["region"]: {"polygon": rg["polygon"], "injury": rg.get("injury")}
              for rg in r["regions"] if rg.get("polygon") and len(rg["polygon"]) >= 3}
        if gt and os.path.exists(img):
            recs.append((r["image_id"], img, gt))
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="facebook/sapiens2-seg-0.8b")
    ap.add_argument("--data", default="corrected.train.jsonl")
    ap.add_argument("--fold", type=int, default=0, help="held-out fold; -1 = train on all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--dice", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="8 steps + eval on 6 crops")
    ap.add_argument("--photo-aug", type=float, default=0.0,
                    help="probability of photo_aug.augment per training crop (0 = off)")
    ap.add_argument("--oversample-back", type=int, default=1,
                    help="repeat every training crop whose gold has a Torso-Back polygon this "
                         "many times (Torso-Back is in only 62/509 crops; recall was 0.0)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    from transformers import AutoImageProcessor, Sapiens2ForSemanticSegmentation
    proc = AutoImageProcessor.from_pretrained(args.base)
    model = Sapiens2ForSemanticSegmentation.from_pretrained(
        args.base, num_labels=NCLS, ignore_mismatched_sizes=True,
        id2label={i: n for i, n in enumerate(["Background"] + REGIONS)},
        label2id={n: i for i, n in enumerate(["Background"] + REGIONS)})
    warm_start(model)
    model.gradient_checkpointing_enable()
    model.cuda().train()

    tr_rows = load_rows(args.data, args.fold, "train")
    recs = eval_records(args.fold)
    if args.smoke:
        tr_rows, recs = tr_rows[:16], recs[:6]
    if args.oversample_back > 1:
        back = [r for r in tr_rows if any(rg.get("region") == "Torso-Back" and rg.get("polygon")
                                          for rg in r["regions"])]
        tr_rows = tr_rows + back * (args.oversample_back - 1)
        print(f"[data] Torso-Back crops x{args.oversample_back}: {len(back)} -> "
              f"{len(back) * args.oversample_back}")
    print(f"[data] fold {args.fold}: {len(tr_rows)} train crops | eval on {len(recs)} crops")
    dl = DataLoader(RegionSegDataset(tr_rows, proc, True, args.photo_aug), batch_size=args.batch,
                    shuffle=True,
                    num_workers=args.workers, drop_last=True, persistent_workers=True)

    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    back = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": back, "lr": args.lr_backbone},
                             {"params": head, "lr": args.lr_head}], weight_decay=0.01)
    steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    if args.smoke:
        steps = 8
    warm = max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
        0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, steps - warm)))))

    log = open(os.path.join(args.out, "train_log.jsonl"), "a")

    def run_eval(tag):
        model.eval()
        seg = SR.SapiensRegions((model, proc))
        m = RE.evaluate(tag, seg.predict_bgr, recs)
        model.train()
        return m

    best, step, t0 = -1.0, 0, time.time()
    for ep in range(args.epochs):
        run = 0.0
        for i, (px, lab) in enumerate(dl):
            px, lab = px.cuda(non_blocking=True), lab.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=px).logits
            logits = logits.float()
            loss = F.cross_entropy(logits, lab, ignore_index=IGNORE)
            if args.dice:
                loss = loss + args.dice * dice_loss(logits, lab)
            (loss / args.grad_accum).backward()
            run += loss.item()
            if (i + 1) % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or args.smoke:
                rec = {"step": step, "epoch": ep, "loss": round(run / args.grad_accum / (10 if not args.smoke else 1), 4),
                       "elapsed_s": round(time.time() - t0)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                run = 0.0
            if step >= steps:
                break
        last = step >= steps
        if (ep + 1) % args.eval_every == 0 or last or ep == args.epochs - 1:
            m = run_eval(f"ep{ep}")
            rec = {"epoch": ep, "step": step, "mIoU_macro": m["mIoU_macro"],
                   "presence_recall": m["presence_recall_macro"],
                   "presence_prec": m["presence_prec_macro"], "lr_flip": m["lr_flip_rate"],
                   "armleg_swap": m["armleg_swap_rate"], "loc_ok": m["loc_ok_rate"],
                   "recall_per_region": m["recall_per_region"],
                   "cond_IoU_per_region": m["cond_IoU_per_region"]}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if m["mIoU_macro"] > best:
                best = m["mIoU_macro"]
                model.save_pretrained(os.path.join(args.out, "best"))
                proc.save_pretrained(os.path.join(args.out, "best"))
                json.dump(m, open(os.path.join(args.out, "best", "eval.json"), "w"), indent=1)
        if last:
            break
    model.save_pretrained(os.path.join(args.out, "last"))
    proc.save_pretrained(os.path.join(args.out, "last"))
    print(f"[done] best mIoU {best:.4f} -> {args.out}/best")


if __name__ == "__main__":
    main()
