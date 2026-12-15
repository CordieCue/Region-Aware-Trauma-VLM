"""Fine-tune a 7-REGION body-part segmenter on our casualty domain.

WHY THIS (and not native DensePose training):
  Native DensePose fine-tuning needs DENSE-UV correspondence labels (dp_U/dp_V/dp_I
  point annotations) — we do not have those and cannot cheaply make them. What we DO
  have is `corrected.jsonl`: 530 person-crops with human-corrected polygons for our 7
  regions. That is exactly a part-SEGMENTATION dataset. So we fine-tune a detectron2
  Mask R-CNN (COCO-pretrained) to predict our 7 regions directly, as a drop-in for
  `densepose_dataset.region_polygons`. The output is region polygons in the SAME shape
  region_views.darken_outside_polygon expects, so it feeds both the DP-gate inference
  path AND any L2 injury retrain — making train/inference use one polygon source.

WHY IT MATTERS (train/inference match):
  L2 injury was trained with the darkened view rendered from the GOLD polygon
  (internvl_train.py:169-172). At inference we want polygons as close to gold as
  possible. This model is trained to reproduce those gold polygons -> the darkened
  crop at inference matches what L2 saw at train time.

DATA: corrected.train.jsonl (509 train) + the 21 held-out rows in corrected.jsonl (val).
  Each region polygon is normalized [0,1]; we denormalize to the crop's pixel size.

IMPORTANT — laterality: horizontal flip is DISABLED. detectron2's default RandomFlip
  mirrors the image/mask but NOT the class label, so a flipped left-arm would be taught
  as Arm-Left on the right side. Laterality is already a weak spot, so we do not flip.

  # train
  CUDA_VISIBLE_DEVICES=0 python finetune_densepose_regions.py \
    --out densepose_region_ft --iters 4000 --lr 0.0008 --batch 4
  # quick data/plumbing check only (no training):
  ... finetune_densepose_regions.py --smoke
  # sanity-run the trained model on a few val crops:
  ... finetune_densepose_regions.py --out densepose_region_ft --sanity 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# detectron2 lives as a SOURCE CHECKOUT here (imported via sys.path, not pip-installed),
# exactly as densepose_dataset.py does it.
# Path repointed for the DGX Spark; override with DISTILL_DATASET if it moves.
REPO_PATH = os.path.join(
    os.environ.get("DISTILL_DATASET", "../data"),
    "detectron2_repo")
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

import numpy as np
from PIL import Image

import prompts as P

# our 7 regions -> contiguous category ids
REGIONS = list(P.REGIONS)                              # ['Head','Torso-Front',...]
REG2ID = {r: i for i, r in enumerate(REGIONS)}

# --- laterality repulsion loss --------------------------------------------------------
# The observed "both arm masks land on ONE arm" (same for legs) is a same-proposal
# confusion: on a proposal whose GT is Arm-Left, the model also lights up the Arm-Right
# mask channel over the SAME pixels. Standard mask loss only supervises the GT-class
# channel and leaves the sibling channel free, so nothing discourages that overlap.
# We add a term that, on every Arm/Leg proposal, pushes the SIBLING limb's mask logits
# toward empty over the whole proposal patch. This is the Mask R-CNN-native form of
# "if two limb regions' masks intersect a lot, pay a loss."
_SIBLING = {}                                          # class_id -> sibling class_id
for _a, _b in (("Arm-Left", "Arm-Right"), ("Leg-Left", "Leg-Right")):
    if _a in REG2ID and _b in REG2ID:
        _SIBLING[REG2ID[_a]] = REG2ID[_b]
        _SIBLING[REG2ID[_b]] = REG2ID[_a]
LAT_REP_WEIGHT = float(os.environ.get("LAT_REP_WEIGHT", "0.5"))


def _register_lat_head():
    """Register the repulsion mask head against this detectron2 checkout (idempotent)."""
    import torch
    import torch.nn.functional as Fnn
    from detectron2.layers import cat
    from detectron2.modeling.roi_heads.mask_head import (
        MaskRCNNConvUpsampleHead, ROI_MASK_HEAD_REGISTRY,
        mask_rcnn_loss, mask_rcnn_inference)

    if "LatRepulsionMaskHead" in ROI_MASK_HEAD_REGISTRY._obj_map:
        return
    sib_map = dict(_SIBLING)

    @ROI_MASK_HEAD_REGISTRY.register()
    class LatRepulsionMaskHead(MaskRCNNConvUpsampleHead):
        def forward(self, x, instances):
            x = self.layers(x)
            if self.training:
                losses = {"loss_mask": mask_rcnn_loss(x, instances, self.vis_period)
                          * self.loss_weight}
                rep = self._lat_repulsion(x, instances)
                if rep is not None:
                    losses["loss_lat_repulsion"] = rep * LAT_REP_WEIGHT
                return losses
            mask_rcnn_inference(x, instances)
            return instances

        @staticmethod
        def _lat_repulsion(logits, instances):
            # class-agnostic mask head has no per-class channels -> nothing to repel
            if logits.size(1) <= 1:
                return None
            gt = [i.gt_classes for i in instances if len(i)]
            if not gt:
                return None
            gt_classes = cat(gt).to(torch.int64)          # [N] aligned with logits' proposals
            if gt_classes.numel() != logits.size(0):
                return None
            sib = torch.full_like(gt_classes, -1)
            for c, s in sib_map.items():
                sib[gt_classes == c] = s
            keep = sib >= 0
            if keep.sum() == 0:
                return None
            idx = torch.arange(logits.size(0), device=logits.device)[keep]
            sib_logits = logits[idx, sib[keep]]           # [K, side, side] sibling channel
            # sibling limb's mask should be empty on this proposal -> BCE toward 0
            return Fnn.binary_cross_entropy_with_logits(
                sib_logits, torch.zeros_like(sib_logits), reduction="mean")

# The standard COCO Mask R-CNN R50-FPN 3x. The config FILE ships in the checkout;
# only the zoo *index* that maps names->weights is absent, so we name the file and
# the public weights URL explicitly.
CFG_FILE = os.path.join(REPO_PATH,
    "configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
COCO_WEIGHTS = ("https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/"
                "mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl")


def _remap(p: str) -> str:
    """corrected.jsonl stores absolute image paths from the machine that made it.
    Rewrite them to wherever the data lives now with
    GATE3_DATA_REMAP='old_prefix=new_prefix[,old2=new2]'."""
    if os.path.exists(p):
        return p
    rewrites = []
    for pair in os.environ.get("GATE3_DATA_REMAP", "").split(","):
        if "=" in pair:
            old, new = pair.split("=", 1)
            rewrites.insert(0, (old, new))
    for old, new in rewrites:
        if old in p:
            q = p.replace(old, new)
            if os.path.exists(q):
                return q
    return p


def _records(jsonl_path):
    """Build detectron2 'standard' dataset dicts from a corrected.jsonl-style file."""
    from detectron2.structures import BoxMode
    recs = []
    n_img = n_inst = 0
    skipped = 0
    for line in open(jsonl_path):
        r = json.loads(line)
        img = _remap(r["image_local"])
        if not os.path.exists(img):
            skipped += 1
            continue
        with Image.open(img) as im:
            W, H = im.size                            # trust the actual file, not the field
        annos = []
        for rg in r.get("regions", []):
            name = rg.get("region")
            poly = rg.get("polygon")
            if name not in REG2ID or not poly or len(poly) < 3:
                continue
            pts = [(float(x) * W, float(y) * H) for x, y in poly]
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            seg = [c for xy in pts for c in xy]        # [x1,y1,x2,y2,...] flat
            annos.append({
                "bbox": [x1, y1, x2, y2],
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": [seg],
                "category_id": REG2ID[name],
                "iscrowd": 0,
            })
        if not annos:
            continue
        recs.append({"file_name": img, "image_id": r.get("image_id", n_img),
                     "height": H, "width": W, "annotations": annos})
        n_img += 1
        n_inst += len(annos)
    print(f"[data] {jsonl_path}: {n_img} images, {n_inst} region instances"
          f"{f', skipped {skipped} missing images' if skipped else ''}")
    return recs


def _val_records(all_jsonl, train_jsonl):
    """The rows in corrected.jsonl NOT present in corrected.train.jsonl."""
    train_ids = {json.loads(l).get("image_id") for l in open(train_jsonl)}
    tmp = "/tmp/_val_corrected.jsonl"
    with open(tmp, "w") as f:
        for l in open(all_jsonl):
            if json.loads(l).get("image_id") not in train_ids:
                f.write(l)
    return _records(tmp)


def _neg_records(neg_manifest):
    """HARD-NEGATIVE records: images with NO region annotation (off-body clutter).
    Built by build_hard_negs.py; trained in with FILTER_EMPTY_ANNOTATIONS=False so the
    model learns to stay silent on objects/gear/background (kills object false-positives)."""
    recs = []
    for line in open(neg_manifest):
        r = json.loads(line)
        img = r["file_name"]
        if not os.path.exists(img):
            continue
        with Image.open(img) as im:
            W, H = im.size
        recs.append({"file_name": img, "image_id": f"neg_{len(recs)}",
                     "height": H, "width": W, "annotations": []})
    print(f"[data] {neg_manifest}: {len(recs)} hard-negative images (empty annotations)")
    return recs


def register(train_jsonl, all_jsonl, neg_manifest=None):
    from detectron2.data import DatasetCatalog, MetadataCatalog
    for nm in ("region_train", "region_val"):
        if nm in DatasetCatalog.list():
            DatasetCatalog.remove(nm)

    def _train():
        recs = _records(train_jsonl)
        if neg_manifest and os.path.exists(neg_manifest):
            recs = recs + _neg_records(neg_manifest)
        return recs

    DatasetCatalog.register("region_train", _train)
    DatasetCatalog.register("region_val", lambda: _val_records(all_jsonl, train_jsonl))
    for nm in ("region_train", "region_val"):
        MetadataCatalog.get(nm).thing_classes = REGIONS
    return "region_train", "region_val"


def build_cfg(args):
    from detectron2.config import get_cfg
    cfg = get_cfg()
    cfg.merge_from_file(CFG_FILE)
    cfg.DATASETS.TRAIN = ("region_train",)
    cfg.DATASETS.TEST = ("region_val",)
    cfg.DATALOADER.NUM_WORKERS = args.workers
    # keep hard-negative images (empty annotations) in the loader instead of dropping them
    if getattr(args, "neg_manifest", None):
        cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.MODEL.WEIGHTS = COCO_WEIGHTS
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(REGIONS)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.MAX_ITER = args.iters
    cfg.SOLVER.STEPS = (int(args.iters * 0.7), int(args.iters * 0.9))
    cfg.SOLVER.WARMUP_ITERS = min(200, args.iters // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = max(500, args.iters // 4)
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
    # laterality-repulsion mask head: penalize the sibling limb's mask channel firing on
    # the same proposal, so both arms (or both legs) can't land on one limb.
    _register_lat_head()
    cfg.MODEL.ROI_MASK_HEAD.NAME = "LatRepulsionMaskHead"
    # laterality: DO NOT mirror — a flipped left limb would keep the left label.
    cfg.INPUT.RANDOM_FLIP = "none"
    # higher-res multi-scale: sharpens small regions (head, limbs). train==infer size.
    cfg.INPUT.MIN_SIZE_TRAIN = (640, 704, 768, 832, 896)
    cfg.INPUT.MIN_SIZE_TEST = 896
    cfg.OUTPUT_DIR = args.out                        
    cfg.MODEL.DEVICE = "cuda" if _cuda() else "cpu"
    return cfg


def _cuda():
    import torch
    return torch.cuda.is_available()


# --- inference drop-in: same output shape as densepose_dataset.region_polygons ------
def load_predictor(out_dir, score_thresh=0.5):
    from detectron2.engine import DefaultPredictor
    args = argparse.Namespace(out=out_dir, batch=1, lr=0.0, iters=1, workers=0)
    cfg = build_cfg(args)
    cfg.MODEL.WEIGHTS = os.path.join(out_dir, "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    return DefaultPredictor(cfg)


def _bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def predict_regions(predictor, image_bgr, max_points=28, approx_frac=0.01,
                    min_score=0.3, nms_iou=0.6,
                    person_mask=None, min_person_overlap=0.35):
    """{region: [[x,y],...] normalized [0,1]} — one polygon per region.

    Cleanups over raw best-per-class (kill the observed FP modes):
      * min_score      — drop weak "best" dets (random heads/limbs).
      * class-agnostic NMS — a leg-blob claimed as both Arm and Leg no longer double-fires;
                         the higher-scoring class wins that pixel region.
      * person_mask gate — drop any region whose mask overlaps the DensePose person
                         silhouette by < min_person_overlap of its own area (bottles/
                         off-body/random-spot dets land off the body -> gone).
    person_mask: optional HxW bool/uint8 at image_bgr's size; None = gate off.
    Drop-in replacement for densepose_dataset.region_polygons' region dict."""
    import cv2
    H, W = image_bgr.shape[:2]
    inst = predictor(image_bgr)["instances"].to("cpu")
    if not inst.has("pred_masks"):
        return {}
    masks = inst.pred_masks.numpy()
    classes = inst.pred_classes.numpy()
    scores = inst.scores.numpy()

    pm = None
    if person_mask is not None:
        pm = (np.asarray(person_mask) > 0)
        if pm.shape[:2] != (H, W):
            pm = cv2.resize(pm.astype(np.uint8), (W, H),
                            interpolation=cv2.INTER_NEAREST) > 0

    # collect candidates, applying score floor + person gate up front
    cands = []
    for m, c, s in zip(masks, classes, scores):
        if s < min_score:
            continue
        mb = m.astype(bool)
        area = int(mb.sum())
        if area < 1:
            continue
        if pm is not None:
            overlap = int((mb & pm).sum()) / area
            if overlap < min_person_overlap:
                continue
        ys, xs = np.where(mb)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        cands.append({"region": REGIONS[int(c)], "score": float(s),
                      "mask": mb, "bbox": bbox})

    # class-agnostic greedy NMS: overlapping dets of DIFFERENT regions compete
    cands.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    for d in cands:
        if all(_bbox_iou(d["bbox"], k["bbox"]) <= nms_iou for k in kept):
            kept.append(d)

    # best surviving det per region -> contour -> simplified normalized polygon
    out, best_score = {}, {}
    for d in kept:
        region, s = d["region"], d["score"]
        if s <= best_score.get(region, -1):
            continue
        cnts, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        eps = approx_frac * cv2.arcLength(cnt, True)
        poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        while len(poly) > max_points:
            eps *= 1.3
            poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        out[region] = [[round(float(px) / W, 4), round(float(py) / H, 4)] for px, py in poly]
        best_score[region] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-jsonl", default="corrected.train.jsonl")
    ap.add_argument("--all-jsonl", default="corrected.jsonl")
    ap.add_argument("--neg-manifest", default=None,
                    help="hard-negative neg_manifest.jsonl (from build_hard_negs.py): "
                         "off-body clutter crops trained in with empty annotations to "
                         "suppress object false-positives. Sets FILTER_EMPTY_ANNOTATIONS=False.")
    ap.add_argument("--out", default="densepose_region_ft")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.0008)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true",
                    help="build the datasets + one batch and exit (no training).")
    ap.add_argument("--sanity", type=int, default=0,
                    help="run the TRAINED model on N val crops and print detections.")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the last checkpoint in --out (after a crash/power cut).")
    args = ap.parse_args()

    tr, va = register(args.train_jsonl, args.all_jsonl, args.neg_manifest)

    if args.sanity:
        import cv2
        from detectron2.data import DatasetCatalog
        pred = load_predictor(args.out)
        for rec in DatasetCatalog.get(va)[:args.sanity]:
            img = cv2.imread(rec["file_name"])
            got = predict_regions(pred, img)
            gt = sorted({REGIONS[a["category_id"]] for a in rec["annotations"]})
            print(f"{os.path.basename(rec['file_name']):32s} "
                  f"gt={gt}  pred={sorted(got)}")
        return

    cfg = build_cfg(args)

    if args.smoke:
        from detectron2.data import DatasetCatalog, build_detection_train_loader
        n_tr = len(DatasetCatalog.get(tr)); n_va = len(DatasetCatalog.get(va))
        loader = build_detection_train_loader(cfg)
        batch = next(iter(loader))
        print(f"[smoke] train={n_tr} val={n_va} | one batch: {len(batch)} images, "
              f"first has {len(batch[0]['instances'])} instances, "
              f"image tensor {tuple(batch[0]['image'].shape)}")
        print(f"[smoke] classes={REGIONS}  flip={cfg.INPUT.RANDOM_FLIP}  "
              f"weights={'COCO' if cfg.MODEL.WEIGHTS==COCO_WEIGHTS else cfg.MODEL.WEIGHTS}")
        print("[smoke] OK — plumbing works, no training run.")
        return

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(cfg.OUTPUT_DIR, "cfg.yaml"), "w") as f:
        f.write(cfg.dump())
    from detectron2.engine import DefaultTrainer
    trainer = DefaultTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    trainer.train()
    print(f"[done] weights -> {os.path.join(cfg.OUTPUT_DIR, 'model_final.pth')}")


if __name__ == "__main__":
    main()
