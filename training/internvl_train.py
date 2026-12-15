"""InternVL3.5-1B-Instruct per-region injury SFT — the tiling/resolution bet.

Mirrors the Qwen per-region SFT pipeline (train_rft.run_sft): SAME data contract
(per_region_examples + rare-positive oversampling from train_rft, prompts.py's
single-region system/user prompt and gold JSON target), SAME schedule shape
(bf16, AdamW, cosine + warmup, grad-accum, per-epoch checkpoints). The only thing
that changes is the model and its image pipeline: InternVL dynamic TILING gives
the injury region higher effective resolution than Qwen's single squished crop —
that is the whole point (Burn data is exhausted; resolution is the lever).

What trains (per the current request — everything at once):
  * ViT backbone   : LoRA  (encoder.layers.*.attn.{qkv,proj}, mlp.{fc1,fc2})
  * projector mlp1 : FULL  (small; modules_to_save keeps a trainable copy)
  * LLM decoder    : LoRA  (Qwen3 layers.*.self_attn.{q,k,v,o}_proj,
                            mlp.{gate,up,down}_proj)
Toggle any of the three off with --no-lora-vit / --no-train-proj / --no-lora-llm.

CRITICAL alignment invariant (InternVLChatModel.forward): the number of
<IMG_CONTEXT> tokens in input_ids MUST equal num_image_token(256) * num_tiles, or
the vit_embeds<->input_embeds scatter mismatches. Also forward() reads
self.img_context_token_id, which ONLY chat() sets — we set it explicitly after
load, else the image tokens are silently never replaced. `--smoke` asserts both
before any real run.

A/B the resolution hypothesis by rerunning with --max-tiles 12 (native InternVL)
vs --max-tiles 1 (one 448 square, the Qwen-style low-res view) on the same fold.

Single GPU (pick the emptier card like the Qwen runs did):
  CUDA_VISIBLE_DEVICES=1 python internvl_train.py --fold 0 --max-tiles 12
Smoke (one batch, no checkpoint written):
  CUDA_VISIBLE_DEVICES=1 python internvl_train.py --fold 0 --smoke
"""
from __future__ import annotations

import argparse
import math
import os

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import InterpolationMode
from PIL import Image

import prompts as P
# Reuse the EXACT Qwen data pipeline so the two runs differ only in the model.
from train_rft import (load_folds, split_rows, per_region_examples,
                       balance_region_examples)

# --- transformers 5.x <-> InternVL (4.x-era remote code) load shims ----------
# 5.x's from_pretrained references attrs the older remote InternVLChatModel never
# sets; harmless class-level defaults keep loading from crashing (same fix as
# internvl_smoke.py, confirmed necessary for this checkpoint too).
from transformers.modeling_utils import PreTrainedModel as _PTM
for _a, _d in [("all_tied_weights_keys", {}), ("_tp_plan", None), ("_pp_plan", None)]:
    if not hasattr(_PTM, _a):
        setattr(_PTM, _a, _d)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG_START, IMG_END, IMG_CONTEXT = "<img>", "</img>", "<IMG_CONTEXT>"
TILE = 448


# ---------------------------------------------------------------------------
# InternVL image pipeline (standard dynamic-preprocess; matches internvl_smoke)
# ---------------------------------------------------------------------------
def build_transform(sz=TILE):
    return T.Compose([
        T.Lambda(lambda im: im.convert("RGB") if im.mode != "RGB" else im),
        T.Resize((sz, sz), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def _closest_ratio(ar, ratios, w, h, sz):
    best_d, best, area = float("inf"), (1, 1), w * h
    for r in ratios:
        d = abs(ar - r[0] / r[1])
        if d < best_d:
            best_d, best = d, r
        elif d == best_d and area > 0.5 * sz * sz * r[0] * r[1]:
            best = r
    return best


def dynamic_preprocess(image, min_num=1, max_num=12, sz=TILE, use_thumbnail=True):
    w, h = image.size
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    tar = _closest_ratio(w / h, ratios, w, h, sz)
    tw, th, cols = sz * tar[0], sz * tar[1], tar[0]
    resized = image.resize((tw, th))
    imgs = [resized.crop(((i % cols) * sz, (i // cols) * sz,
                          (i % cols + 1) * sz, (i // cols + 1) * sz))
            for i in range(tar[0] * tar[1])]
    if use_thumbnail and len(imgs) != 1:
        imgs.append(image.resize((sz, sz)))
    return imgs


def load_tiles_img(image, max_num=12):
    """PIL image -> float tensor (num_tiles, 3, 448, 448)."""
    tf = build_transform()
    imgs = dynamic_preprocess(image.convert("RGB"), max_num=max_num)
    return torch.stack([tf(im) for im in imgs])


def load_tiles(path, max_num=12):
    """-> float tensor (num_tiles, 3, 448, 448). max_num=1 => single squished tile."""
    return load_tiles_img(Image.open(path), max_num=max_num)


# ---------------------------------------------------------------------------
# prompt / target construction (internvl2_5 MPT template + our region prompts)
# ---------------------------------------------------------------------------
def _messages_for_task(region, task):
    """(system, user) message dicts for the chosen task."""
    if task == "geometry":
        return P.build_messages_geometry(region)
    if task == "injury":
        return P.build_messages_injury(region)
    return P.build_messages_region(region)          # 'legacy' (bbox+injury+vis)


def build_prompt_answer(region, target_str, tiles_per_image, num_image_token,
                        task="legacy"):
    """(prompt, answer) strings for one example.

    tiles_per_image: int (single image) OR list of ints (one per image, for the
    two-view injury task). Each image expands to num_image_token*tiles
    <IMG_CONTEXT> tokens; the alignment invariant is that the TOTAL IMG_CONTEXT
    count equals num_image_token * sum(tiles_per_image).
    """
    if isinstance(tiles_per_image, int):
        tiles_per_image = [tiles_per_image]
    sys_msg, user_msg = _messages_for_task(region, task)

    def img_block(nt):
        return IMG_START + IMG_CONTEXT * (num_image_token * nt) + IMG_END

    if len(tiles_per_image) == 1:                    # single image: original format
        question = f"{img_block(tiles_per_image[0])}\n{user_msg['content']}"
    else:                                            # multi-image: labelled blocks
        blocks = "".join(f"Image-{k+1}: {img_block(nt)}\n"
                         for k, nt in enumerate(tiles_per_image))
        question = blocks + user_msg["content"]
    prompt = (f"<|im_start|>system\n{sys_msg['content']}<|im_end|>\n"
              f"<|im_start|>user\n{question}<|im_end|>\n"
              f"<|im_start|>assistant\n")
    answer = f"{target_str}<|im_end|>\n"      # sep of internvl2_5 template
    return prompt, answer


class RegionTileDataset(Dataset):
    def __init__(self, examples, tok, max_tiles, num_image_token, img_ctx_id):
        self.ex = examples
        self.tok = tok
        self.max_tiles = max_tiles
        self.nit = num_image_token
        self.img_ctx_id = img_ctx_id

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        e = self.ex[i]
        task = e.get("task", "legacy")
        full = Image.open(e["image"]).convert("RGB")
        if task == "injury" and e.get("polygon"):
            # TWO-VIEW: full crop (context) + region-isolated (darkened-outside-
            # polygon) crop. The darkened view is rendered from the GOLD polygon at
            # train time; at inference it is rendered from the model's pass-1 polygon.
            from region_views import darken_outside_polygon
            dark = darken_outside_polygon(full, e["polygon"])
            pv1 = load_tiles_img(full, max_num=self.max_tiles)
            pv2 = load_tiles_img(dark, max_num=self.max_tiles)
            pv = torch.cat([pv1, pv2], 0)
            tiles_per_image = [pv1.shape[0], pv2.shape[0]]
        else:
            pv = load_tiles_img(full, max_num=self.max_tiles)
            tiles_per_image = [pv.shape[0]]
        num_tiles = pv.shape[0]
        prompt, answer = build_prompt_answer(e["region"], e["target"],
                                             tiles_per_image, self.nit, task)
        p_ids = self.tok(prompt, add_special_tokens=False).input_ids
        a_ids = self.tok(answer, add_special_tokens=False).input_ids
        input_ids = p_ids + a_ids
        labels = [-100] * len(p_ids) + a_ids          # supervise the answer only
        # the invariant, per example, before it ever reaches forward()
        n_ctx = input_ids.count(self.img_ctx_id)
        assert n_ctx == self.nit * num_tiles, (
            f"IMG_CONTEXT count {n_ctx} != {self.nit}*{num_tiles} for {e['image']}")
        return {"pixel_values": pv, "input_ids": input_ids,
                "labels": labels, "num_tiles": num_tiles}


def make_collate(pad_id):
    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append([1] * len(b["input_ids"]) + [0] * pad)
        pixel_values = torch.cat([b["pixel_values"] for b in batch], 0)
        # every tile is a real image tile -> image_flags all ones (shape (T,1))
        image_flags = torch.ones(pixel_values.shape[0], 1, dtype=torch.long)
        return {
            "pixel_values": pixel_values,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "image_flags": image_flags,
        }
    return collate


# ---------------------------------------------------------------------------
# model / LoRA
# ---------------------------------------------------------------------------
VIT_TARGETS = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
LLM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj"]


def load_model_tokenizer(model_id, dtype, attn_impl, lang_sdpa=False):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        model_id, torch_dtype=getattr(torch, dtype), low_cpu_mem_usage=True,
        trust_remote_code=True, attn_implementation=attn_impl)
    # InternVLChatModel's remote code rejects sdpa at the top level, but its Qwen3
    # language tower supports it. For INFERENCE, flip just the language model to sdpa
    # post-load — that is where the long (image-token) context attention cost is.
    if lang_sdpa:
        try:
            model.language_model.config._attn_implementation = "sdpa"
            model.language_model.config._attn_implementation_internal = "sdpa"
        except Exception as e:
            print(f"[internvl] lang sdpa not applied: {e}")
    # forward() reads self.img_context_token_id; ONLY chat() sets it. Set it now
    # or the <IMG_CONTEXT> positions are never replaced by vit_embeds.
    model.img_context_token_id = tok.convert_tokens_to_ids(IMG_CONTEXT)
    model.config.use_cache = False
    return model, tok


@torch.no_grad()
def generate_region(model, tok, pixel_values, vit_embeds, region, num_image_token,
                    gen_cfg, task="legacy"):
    """One per-region generation that REUSES a pre-computed vit_embeds so the ViT
    runs ONCE per frame, not once per region (7x saving on the vision side). Builds
    the SAME single-image prompt as training for `task` (legacy or geometry) and
    passes visual_features to generate (which then skips extract_feature). Returns
    the decoded completion text. (The two-view injury task can't reuse one vit_embeds
    — see generate_twoview.)"""
    from transformers import GenerationConfig
    prompt, _ = build_prompt_answer(region, "", pixel_values.shape[0], num_image_token, task)
    input_ids = torch.tensor([tok(prompt, add_special_tokens=False).input_ids],
                             device=pixel_values.device)
    attn = torch.ones_like(input_ids)
    out = model.generate(pixel_values=pixel_values, input_ids=input_ids,
                         attention_mask=attn, visual_features=vit_embeds,
                         generation_config=GenerationConfig(**gen_cfg))
    return tok.decode(out[0], skip_special_tokens=True)


@torch.no_grad()
def generate_twoview(model, tok, full_pv, dark_pv, region, num_image_token, gen_cfg):
    """Two-view INJURY generation: full crop + region-isolated (darkened) crop.
    Runs the ViT over both images (no reuse), builds the two-image injury prompt,
    and returns the decoded completion. `full_pv`/`dark_pv` are (tiles,3,448,448)."""
    from transformers import GenerationConfig
    pv = torch.cat([full_pv, dark_pv], 0)
    prompt, _ = build_prompt_answer(region, "", [full_pv.shape[0], dark_pv.shape[0]],
                                    num_image_token, "injury")
    input_ids = torch.tensor([tok(prompt, add_special_tokens=False).input_ids],
                             device=pv.device)
    attn = torch.ones_like(input_ids)
    out = model.generate(pixel_values=pv, input_ids=input_ids, attention_mask=attn,
                         generation_config=GenerationConfig(**gen_cfg))
    return tok.decode(out[0], skip_special_tokens=True)


def attach_lora(model, args):
    from peft import LoraConfig, get_peft_model
    targets = []
    if args.lora_vit:
        targets += VIT_TARGETS
    if args.lora_llm:
        targets += LLM_TARGETS
    if not targets and not args.train_proj:
        raise SystemExit("nothing to train: enable at least one of vit/proj/llm")
    modules_to_save = ["mlp1"] if args.train_proj else None   # projector, full-rank
    # LATE-LAYER SCOPING (the layer-findings): confine decoder LoRA to the late
    # lexicalization layers (e.g. 18-27) where the appearance->class-word hop lives,
    # instead of diluting capacity across all layers. `layers_pattern="layers"` also
    # matches the ViT's `encoder.layers.<i>`, so this is ONLY safe when the ViT is NOT
    # being LoRA'd (the decoder-only L2 stage). Guard accordingly.
    lt, lp = None, None
    if args.llm_lora_layers:
        lo, hi = (int(x) for x in args.llm_lora_layers.split("-"))
        if args.lora_vit:
            print(f"[lora] WARNING: --llm-lora-layers {args.llm_lora_layers} ignored "
                  f"because ViT LoRA is on (layers_pattern would also scope the ViT). "
                  f"Use it only in the decoder-only stage (--no-lora-vit).")
        else:
            lt, lp = list(range(lo, hi + 1)), "layers"
            print(f"[lora] decoder LoRA scoped to layers {lo}-{hi}")
    cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r,
        lora_dropout=0.05,
        bias="none",
        target_modules=targets or None,
        modules_to_save=modules_to_save,
        layers_to_transform=lt,
        layers_pattern=lp,
        task_type=None,          # custom top model; injection is by target_modules
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    print(f"[lora] vit={args.lora_vit} llm={args.lora_llm} proj(full)={args.train_proj} "
          f"r={args.lora_r} alpha={cfg.lora_alpha}"
          + (f" layers={args.llm_lora_layers}" if lt else ""))
    return model


# ---------------------------------------------------------------------------
# build the per-fold training examples (identical to train_rft SFT per-region)
# ---------------------------------------------------------------------------
def remap_image(path, image_root):
    """Resolve an image path that may have been recorded on another machine.

    Tries the path as-is first; if missing and --image-root is given, tries
    <root>/<parent-dir>/<file> then <root>/<file>. Lets you upload just the image
    tree to the cloud box and point --image-root at it, no path surgery in the jsonl.
    """
    if os.path.exists(path) or not image_root:
        return path
    base, parent = os.path.basename(path), os.path.basename(os.path.dirname(path))
    for cand in (os.path.join(image_root, parent, base), os.path.join(image_root, base)):
        if os.path.exists(cand):
            return cand
    return path            # unchanged -> loader will raise a clear FileNotFound


def holdout_split(rows, frac=0.12, seed=0):
    """Stratified frame hold-out that keeps ~(1-frac) of EVERY class in train.

    A single fold of this data is rare-class-skewed (one fold holds 42% of all Burn,
    89% of Closed), so holding a fold out cripples training. Instead we hold out ~frac
    of the frames CARRYING each class, bounded per class, so no class loses more than
    ~frac of its frames. Deterministic given (rows order, seed) -> train and eval get
    the IDENTICAL split. Returns (train_rows, val_rows)."""
    import random
    from collections import Counter
    POS = {"Open", "Closed", "Burn", "Amputation"}

    def classes(r):
        cs = {rg.get("injury") for rg in r.get("regions", []) if rg.get("injury") in POS}
        return cs or {"None"}                       # None-only frames capped too

    total = Counter()
    for r in rows:
        for c in classes(r):
            total[c] += 1
    target = {c: max(1, round(frac * n)) for c, n in total.items()}
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    held, cnt = set(), Counter()
    for i in order:
        cs = classes(rows[i])
        if all(cnt[c] < target[c] for c in cs):     # don't over-hold any class
            held.add(i)
            for c in cs:
                cnt[c] += 1
    val = [rows[i] for i in range(len(rows)) if i in held]
    train = [rows[i] for i in range(len(rows)) if i not in held]
    return train, val


def build_examples(args):
    """Per-region examples for the chosen --task.

      legacy   : {region, bbox, injury, visibility}      (1 image) — original.
      geometry : {region, bbox, polygon, visibility}     (1 image) — pass 1.
      injury   : {region, injury, visibility}            (2 images: full+darkened),
                 only regions that HAVE a gold polygon (so the darkened view exists).
    """
    rows = load_folds(args.data)
    if args.val_frac and args.val_frac > 0:
        train_rows, val_rows = holdout_split(rows, args.val_frac, args.seed)
        print(f"[data] stratified hold-out {args.val_frac:.0%}: "
              f"{len(train_rows)} train / {len(val_rows)} val frames (seed {args.seed})")
    else:
        train_rows, val_rows = split_rows(rows, args.fold)
    task = args.task
    ex = []
    skipped_no_poly = 0
    for r in train_rows:
        img = remap_image(r["image_local"], args.image_root)
        by = {rg.get("region"): rg for rg in r.get("regions", [])}
        for name in P.REGIONS:
            rg = by.get(name) or {"region": name, "annotated": False}
            if rg.get("region") != name:
                rg = {**rg, "region": name}
            inj = rg.get("injury")
            key = inj if inj in P.INJURY_SET else "not_assessable"
            if task == "geometry":
                ex.append({"image": img, "region": name, "task": "geometry",
                           "target": P.build_target_geometry(r, name), "injury_key": key})
            elif task == "injury":
                poly = P._poly_from_region(rg)
                if not poly:                       # no gold polygon -> no darkened view
                    skipped_no_poly += 1
                    continue
                ex.append({"image": img, "region": name, "task": "injury",
                           "polygon": poly, "target": P.build_target_injury(r, name),
                           "injury_key": key})
            else:                                   # legacy
                ex.append({"image": img, "region": name, "task": "legacy",
                           "target": P.build_target_region(r, name), "injury_key": key})
    if args.balance == "oversample":
        ex = balance_region_examples(ex, args.balance_cap)
    if args.limit:                                  # short calibration/smoke run
        import random as _r
        _r.Random(args.seed).shuffle(ex)
        ex = ex[:args.limit]
    note = f", skipped {skipped_no_poly} regions w/o gold polygon" if task == "injury" else ""
    print(f"[data] task={task} fold {args.fold}: {len(train_rows)} train / {len(val_rows)} val "
          f"frames -> {len(ex)} examples (balance={args.balance}{note})")
    return ex


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../weights/InternVL3_5-1B-Instruct")
    ap.add_argument("--data", default="export/region_reward_dataset.folds.jsonl")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--output", default="../weights/RFT_weights/internvl35")
    # tiling A/B: 12 = native InternVL resolution; 1 = single squished 448 crop
    ap.add_argument("--max-tiles", type=int, default=12)
    # SELF-CONTAINED two-pass scheme:
    #   geometry = pass 1 (bbox+polygon+visibility, 1 image)  -> train in L1 (ViT+proj)
    #   injury   = pass 2 (injury, 2 images: full+darkened)   -> train in L2 (decoder)
    #   legacy   = the original bbox+injury+visibility combined head (unchanged)
    ap.add_argument("--task", choices=["legacy", "geometry", "injury"], default="legacy")
    ap.add_argument("--val-frac", type=float, default=0.0,
                    help="if >0, use a STRATIFIED hold-out of this fraction (keeps ~1-frac "
                         "of every class in train) instead of --fold. Deterministic by "
                         "--seed; eval must use the SAME --val-frac/--seed. 0 = use --fold "
                         "(fold 99 = train on all).")
    ap.add_argument("--image-root", default=None,
                    help="fallback dir for images whose recorded path is absent "
                         "(e.g. after upload to a cloud box). Tries <root>/<parent>/<file>.")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the example count (after balancing) for a short "
                         "calibration/smoke run; 0 = use all.")
    ap.add_argument("--llm-lora-layers", default=None,
                    help="scope decoder LoRA to an inclusive layer range, e.g. '18-27' "
                         "(the late lexicalization layers). Decoder-only stage; ignored "
                         "with ViT LoRA on.")
    # what trains (all on by default per current request)
    ap.add_argument("--no-lora-vit", dest="lora_vit", action="store_false")
    ap.add_argument("--no-lora-llm", dest="lora_llm", action="store_false")
    ap.add_argument("--no-train-proj", dest="train_proj", action="store_false")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None)   # default 2r
    # CONTINUE training from an existing adapter instead of a fresh LoRA. Loads the
    # checkpoint's LoRA(ViT+LLM)+full-proj as trainable and runs --epochs MORE epochs
    # with a fresh optimizer + fresh (shorter, usually lower-LR) cosine schedule. Use
    # --start-epoch to keep the checkpoint numbering continuous (e.g. epoch4 -> save 5..).
    ap.add_argument("--init-adapter", default=None,
                    help="path to an adapter to continue training from (warm start).")
    ap.add_argument("--start-epoch", type=int, default=1,
                    help="epoch number the FIRST saved checkpoint gets (for continuation).")
    # schedule (mirrors the Qwen SFT defaults)
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--balance", choices=["oversample", "none"], default="oversample")
    ap.add_argument("--balance-cap", type=float, default=8.0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default="eager", help="sdpa|eager|flash_attention_2")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--smoke", action="store_true",
                    help="one batch: assert alignment + one fwd/bwd, write nothing")
    args = ap.parse_args()

    # ---- DDP: auto-on under torchrun (WORLD_SIZE>1); single-GPU path unchanged.
    # Every rank must build the SAME dataset (the oversampler uses RNG), so seed
    # all RNGs identically before build_examples, or DistributedSampler splits a
    # different-length dataset per rank and the ranks desync mid-epoch.
    import random
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    ddp = world_size > 1
    is_main = rank == 0
    if ddp:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl")
    device = f"cuda:{local_rank}" if ddp else "cuda"

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    try:
        import numpy as _np
        _np.random.seed(args.seed)
    except Exception:
        pass

    model, tok = load_model_tokenizer(args.model, args.dtype, args.attn)
    num_image_token = model.num_image_token
    img_ctx_id = model.img_context_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"[model] num_image_token={num_image_token} img_ctx_id={img_ctx_id} "
          f"pad_id={pad_id} template={model.config.template}")

    if args.init_adapter:
        from peft import PeftModel
        print(f"[continue] warm-start from adapter: {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        model.print_trainable_parameters()
    else:
        model = attach_lora(model, args)
    if args.grad_ckpt:
        model.enable_input_require_grads()   # needed for LoRA + checkpointing
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model.to(device)
    model.train()

    # peft_model = the thing that owns save_pretrained + the trainable params; the
    # DDP wrapper goes on top of it and is used only for the fwd/bwd.
    peft_model = model
    if ddp:
        # static_graph=True is the recommended DDP mode with activation checkpointing
        # + a fixed set of trainable params (our LoRA/proj set never changes across
        # steps), and it sidesteps the find_unused_parameters cost/pitfalls.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=False, gradient_as_bucket_view=True,
            static_graph=True)

    ex = build_examples(args)
    ds = RegionTileDataset(ex, tok, args.max_tiles, num_image_token, img_ctx_id)
    if ddp:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank,
                                     shuffle=True, seed=args.seed, drop_last=False)
        loader = DataLoader(ds, batch_size=args.bs, sampler=sampler,
                            num_workers=args.num_workers, collate_fn=make_collate(pad_id),
                            drop_last=False, pin_memory=True)
    else:
        sampler = None
        loader = DataLoader(ds, batch_size=args.bs, shuffle=True,
                            num_workers=args.num_workers, collate_fn=make_collate(pad_id),
                            drop_last=False, pin_memory=True)

    param_dtype = getattr(torch, args.dtype)

    def to_device(batch):
        batch = {k: v.to(device) for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(param_dtype)
        return batch

    # ---- smoke: one batch, prove alignment + a single fwd/bwd, write nothing --
    if args.smoke:
        batch = to_device(next(iter(loader)))
        n_ctx = int((batch["input_ids"] == img_ctx_id).sum())
        n_expect = num_image_token * batch["pixel_values"].shape[0]
        print(f"[smoke] batch tiles={batch['pixel_values'].shape[0]} "
              f"IMG_CONTEXT={n_ctx} expect={n_expect} "
              f"seq_len={batch['input_ids'].shape}")
        assert n_ctx == n_expect, "ALIGNMENT FAIL: IMG_CONTEXT != 256*tiles"
        out = model(**batch)
        print(f"[smoke] forward OK, loss={out.loss.item():.4f}")
        out.loss.backward()
        g = [p.grad.norm().item() for p in model.parameters()
             if p.requires_grad and p.grad is not None]
        print(f"[smoke] backward OK, {len(g)} trainable tensors got grad, "
              f"mean|grad|={sum(g)/max(1,len(g)):.3e}")
        print("[smoke] PASS")
        if ddp:
            torch.distributed.destroy_process_group()
        return

    steps_per_epoch = math.ceil(len(loader) / args.accum)
    total_steps = int(steps_per_epoch * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    from transformers import get_cosine_schedule_with_warmup
    # optimize over the peft_model's params (identical tensors DDP wraps).
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)
    print(f"[train] {len(loader)} batches/epoch, accum {args.accum} -> "
          f"{steps_per_epoch} opt-steps/epoch, {total_steps} total, warmup {warmup_steps}")

    n_epochs = math.ceil(args.epochs)
    global_step = 0
    opt.zero_grad()
    for epoch in range(n_epochs):
        if ddp:
            sampler.set_epoch(epoch)   # reshuffle differently each epoch, in sync
        running = 0.0
        for i, batch in enumerate(loader):
            batch = to_device(batch)
            out = model(**batch)
            loss = out.loss / args.accum
            loss.backward()
            running += out.loss.item()
            if (i + 1) % args.accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1
                if global_step % 10 == 0 and is_main:
                    print(f"  e{epoch} step {global_step}/{total_steps} "
                          f"loss {running / (i + 1):.4f} lr {sched.get_last_lr()[0]:.2e}")
        # rank 0 writes the checkpoint; params are identical across ranks (DDP keeps
        # grads in sync), so saving from rank 0 is the full trained state.
        if is_main:
            out_dir = os.path.join(args.output, f"fold{args.fold}",
                                   f"tiles{args.max_tiles}", f"epoch{args.start_epoch + epoch}")
            os.makedirs(out_dir, exist_ok=True)
            peft_model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            print(f"[save] epoch {args.start_epoch + epoch} -> {out_dir} "
                  f"(mean loss {running / len(loader):.4f})")
        if ddp:
            torch.distributed.barrier()   # non-main ranks wait for the save
    if ddp:
        torch.distributed.destroy_process_group()
    print("[train] done.")


if __name__ == "__main__":
    main()
