"""Qwen3.5-2B per-region injury SFT — SINGLE-PASS (DensePose segments, VLM classifies).

This replaces the two-pass InternVL setup (L1: VLM predicts region polygons,
L2: VLM classifies injury on its own polygon). Here the VLM never predicts
geometry. A region polygon always comes from outside the VLM:

    train  : --polygons gold            gold polygon from corrected.jsonl
             --polygons <file.jsonl>    polygons predicted by the fine-tuned DensePose
                                        (one row per image_id: {"image_id", "polygons":
                                        {region: [[x,y],...]}}), so train sees exactly
                                        the views inference will produce
    infer  : fine-tuned DensePose region model -> polygon -> this model

Per example (one casualty crop x one region):
    image 1 : full person crop
    image 2 : same crop, everything outside the region polygon dimmed (region_views)
    prompt  : prompts.build_messages_injury(region)     (identical to InternVL L2)
    target  : {"regions":[{"region","injury","visibility"}]}  (build_target_injury)

Same data, folds and rare-positive oversampling as internvl_train.py, so the
numbers are directly comparable to the InternVL runs.

Qwen3.5 is a HYBRID decoder: 18 of 24 layers are Gated-DeltaNet linear attention
(in_proj_qkv / in_proj_z / out_proj), only 6 are softmax attention (q/k/v/o_proj).
LoRA targets both kinds -- the InternVL target list would leave 75% of the
attention stack frozen.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import time

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

import prompts as P
from region_views import region_views
from train_rft import load_folds, split_rows, balance_region_examples

INJURY_CLASSES = ["None", "Open", "Closed", "Burn", "Amputation"]

# decoder: both attention kinds + MLP. in_proj_a/in_proj_b are the per-head decay /
# beta gates (output dim = num heads); LoRA there buys nothing.
LLM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
               "in_proj_qkv", "in_proj_z", "out_proj",
               "gate_proj", "up_proj", "down_proj"]
VIT_TARGETS = ["qkv", "proj", "linear_fc1", "linear_fc2"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def remap_image(path: str, image_root: str | None) -> str:
    """Recorded paths are from the old workstation; resolve <root>/<session>/<file>."""
    if os.path.exists(path) or not image_root:
        return path
    base, parent = os.path.basename(path), os.path.basename(os.path.dirname(path))
    for cand in (os.path.join(image_root, parent, base), os.path.join(image_root, base)):
        if os.path.exists(cand):
            return cand
    return path


def load_pred_polygons(path: str) -> dict:
    """{image_id: {region: polygon_norm}} from a DensePose prediction dump."""
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[r["image_id"]] = r.get("polygons") or {}
    return out


def build_examples(rows, image_root, polygons, skip_note=""):
    """One example per (row, region) that has a polygon from the chosen source."""
    pred = None if polygons == "gold" else load_pred_polygons(polygons)
    ex, skipped = [], 0
    for r in rows:
        img = remap_image(r["image_local"], image_root)
        by = {rg.get("region"): rg for rg in r.get("regions", [])}
        for name in P.REGIONS:
            rg = by.get(name) or {"region": name}
            if pred is None:
                poly = P._poly_from_region(rg)
            else:
                poly = (pred.get(r["image_id"]) or {}).get(name)
            if not poly:                     # no polygon -> region never queried at inference
                skipped += 1
                continue
            inj = rg.get("injury")
            ex.append({"image": img, "image_id": r["image_id"], "region": name,
                       "casualty": r.get("session_id") or r.get("video_id") or r["image_id"],
                       "polygon": poly, "target": P.build_target_injury(r, name),
                       "injury_key": inj if inj in P.INJURY_SET else "not_assessable",
                       "gold_injury": inj if inj in P.INJURY_SET else None})
    return ex, skipped


def build_verify_examples(examples, neg_ratio=1.5, seed=0, train=True):
    """Injury examples -> frame-checker (yes/no) examples, same images and polygons.

    injured region (gold X)      -> "shows X?"  yes   (always)
                                 -> "shows Y?"  no    (Y = another injury; half of them)
    uninjured region (gold None) -> "shows Y?"  no    (Y mostly Open: the classifier's
                                    commonest false alarm), sampled so that negatives
                                    ~= neg_ratio x positives
    Call AFTER balance_region_examples on train, so the rare classes' positives are
    already oversampled. Val (train=False): every injured region gets its positive and
    one wrong-type negative, every None region one negative -- deterministic."""
    rng = random.Random(seed)
    claims = P.VERIFY_CLAIMS
    none_w = {"Open": 0.5, "Burn": 0.2, "Closed": 0.15, "Amputation": 0.15}
    inj = [e for e in examples if e["gold_injury"] in claims]
    none = [e for e in examples if e["gold_injury"] == "None"]
    p_wrong = 0.5 if train else 1.0
    p_none = (1.0 if not train else
              min(1.0, max(0.0, neg_ratio * len(inj) - p_wrong * len(inj)) / max(1, len(none))))
    out = []
    for e in inj:
        out.append({**e, "claim": e["gold_injury"], "verify": True,
                    "target": P.build_target_verify(True)})
        if rng.random() < p_wrong:
            c = rng.choice([c for c in claims if c != e["gold_injury"]])
            out.append({**e, "claim": c, "verify": False, "target": P.build_target_verify(False)})
    for e in none:
        if rng.random() < p_none:
            c = rng.choices(list(none_w), weights=list(none_w.values()))[0]
            out.append({**e, "claim": c, "verify": False, "target": P.build_target_verify(False)})
    n_yes = sum(e["verify"] for e in out)
    print(f"[verify] {'train' if train else 'val'}: {len(out)} checks = {n_yes} yes / "
          f"{len(out) - n_yes} no (from {len(inj)} injured + {len(none)} uninjured regions)")
    return out


def build_type_examples(examples, per_class=0, seed=0):
    """Injury examples -> injury-TYPE examples (prompts.build_messages_type), injured
    regions only, same images and polygons.

    per_class > 0 (train): that many examples of each type, drawn casualty by casualty
    (round-robin over a class's casualties, then a random frame of that casualty), so a
    casualty with 40 frames counts as much as one with 4. Pass the examples BEFORE
    balance_region_examples. per_class == 0 (val): every injured region once."""
    rng = random.Random(seed)
    out = []
    for c in P.TYPE_CLASSES:
        pool = [e for e in examples if e["gold_injury"] == c]
        if not pool:
            continue
        if not per_class:
            picked = pool
        else:
            by = collections.defaultdict(list)
            for e in pool:
                by[e["casualty"]].append(e)
            cas = sorted(by)
            rng.shuffle(cas)
            picked = [rng.choice(by[cas[i % len(cas)]]) for i in range(per_class)]
            print(f"[type] {c:10s}: {len(pool):4d} regions of {len(cas):3d} casualties "
                  f"-> {per_class} examples")
        out += [{**e, "type_task": True, "target": P.build_target_type(c)} for e in picked]
    return out


def to_qwen_messages(region: str, target: str | None, claim: str | None = None,
                     type_task: bool = False):
    """prompts.build_messages_injury (or build_messages_verify when `claim` is given:
    the frame-checker task; or build_messages_type when `type_task`: the injury-type
    task) -> Qwen content-list form with 2 image slots."""
    sys_msg, user_msg = (P.build_messages_verify(region, claim) if claim
                         else P.build_messages_type(region) if type_task
                         else P.build_messages_injury(region))
    msgs = [{"role": "system", "content": [{"type": "text", "text": sys_msg["content"]}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                         {"type": "text", "text": user_msg["content"]}]}]
    if target is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return msgs


class RegionDataset(Dataset):
    def __init__(self, examples, photo_aug=0.0, photo_aug_max_ops=0):
        self.ex = examples
        self.photo_aug = photo_aug          # photo_aug.augment probability (0 = off)
        self.photo_aug_max_ops = photo_aug_max_ops

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        e = self.ex[i]
        full = Image.open(e["image"]).convert("RGB")
        if self.photo_aug > 0:              # degrade the crop BEFORE dimming -> both views match
            import photo_aug
            full = photo_aug.augment(full, self.photo_aug, max_ops=self.photo_aug_max_ops)
        full, dark = region_views(full, e["polygon"])
        return {"images": [full, dark], "region": e["region"], "target": e["target"],
                "claim": e.get("claim"), "type_task": e.get("type_task", False)}


class Collator:
    """Tokenise prompt+answer with the chat template; supervise ONLY the answer.

    Everything up to and including the assistant header (and the empty
    <think></think> block the Qwen3.5 template inserts) is masked to -100."""

    def __init__(self, proc):
        self.proc = proc
        self.tok = proc.tokenizer

    def __call__(self, batch):
        texts, prompts, images = [], [], []
        for b in batch:
            full = self.proc.apply_chat_template(
                to_qwen_messages(b["region"], b["target"], b.get("claim"), b["type_task"]),
                tokenize=False, enable_thinking=False)
            prompt = self.proc.apply_chat_template(to_qwen_messages(b["region"], None,
                                                                    b.get("claim"),
                                                                    b["type_task"]),
                                                   tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            if not full.startswith(prompt):
                raise RuntimeError("chat template: train prefix != generation prompt; "
                                   "the model would be trained on a different context "
                                   "than it is evaluated with")
            texts.append(full)
            prompts.append(prompt)
            images.extend(b["images"])
        enc = self.proc(text=texts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for i, p in enumerate(prompts):
            n_prompt = len(self.proc(text=[p], images=batch[i]["images"],
                                     return_tensors="pt")["input_ids"][0])
            # right padding: prompt tokens are the first n_prompt positions
            labels[i, :n_prompt] = -100
        enc["labels"] = labels
        return enc


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def load_model(model_id, args):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "right"
    # Pixel budget. transformers 5 reads size["longest_edge"] (max pixels) -- setting
    # .max_pixels is silently ignored. 107/530 crops are 4K close-ups (up to 3840x2160),
    # which uncapped become ~8k visual tokens PER VIEW and OOM the loss's logits upcast.
    # Default = InternVL's 12 tiles x 448^2 (~2.4 MP), the resolution that broke Burn.
    proc.image_processor.size = {"shortest_edge": 56 * 56, "longest_edge": args.max_pixels}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    return model, proc


def attach_lora(model, args):
    from peft import LoraConfig, get_peft_model
    names = []
    for n, m in model.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        leaf = n.split(".")[-1]
        in_vit = ".visual." in f".{n}."
        in_merger = ".merger." in f".{n}."
        if in_merger:
            continue                                   # merger is fully trained below
        if in_vit and args.lora_vit and leaf in VIT_TARGETS:
            names.append(n)
        elif not in_vit and args.lora_llm and "lm_head" not in n and leaf in LLM_TARGETS:
            m_layer = re.search(r"layers\.(\d+)\.", n)
            if m_layer and int(m_layer.group(1)) < args.llm_first_layer:
                continue
            names.append(n)
    if not names and not args.train_merger:
        raise SystemExit("nothing to train: --no-lora-vit, --no-lora-llm and --no-train-merger")
    if not names:      # merger only: PEFT still needs one LoRA target -> a ViT one, frozen at init
        raise SystemExit("merger-only training is not supported; keep --lora-vit or --lora-llm")
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                     target_modules=names, bias="none",
                     modules_to_save=["model.visual.merger"] if args.train_merger else None)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------
_INJ_RE = re.compile(r'"injury"\s*:\s*"([^"]+)"')


def parse_injury(text: str):
    m = _INJ_RE.search(text or "")
    if not m:
        return None
    v = m.group(1).strip()
    for c in INJURY_CLASSES:
        if v.lower() == c.lower():
            return c
    return "not_assessable" if "assess" in v.lower() else None


_ANS_RE = re.compile(r'"answer"\s*:\s*"(yes|no)"', re.I)


def parse_answer(text: str):
    m = _ANS_RE.search(text or "")
    return m.group(1).lower() if m else None


@torch.no_grad()
def evaluate_verify(model, proc, examples, limit=0):
    """Frame checker: yes-recall on true claims, no-rate on false ones, and the
    balanced accuracy of the two as `macro_f1` (the key best/ is picked on)."""
    model.eval()
    proc.tokenizer.padding_side = "left"
    ex = examples[:limit] if limit else examples
    res = collections.Counter()
    by_claim = collections.defaultdict(collections.Counter)
    for i in range(0, len(ex), 8):
        chunk = ex[i:i + 8]
        texts, imgs = [], []
        for e in chunk:
            full, dark = region_views(Image.open(e["image"]).convert("RGB"), e["polygon"])
            texts.append(proc.apply_chat_template(to_qwen_messages(e["region"], None, e["claim"]),
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False))
            imgs.extend([full, dark])
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=16, do_sample=False)
        dec = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for e, d in zip(chunk, dec):
            a = parse_answer(d)
            key = ("yes" if e["verify"] else "no") + "_" + (a or "unparsed")
            res[key] += 1
            kind = (e["claim"] if e["verify"] else
                    ("None->" if e["gold_injury"] == "None" else "wrongtype->") + e["claim"])
            by_claim[kind]["ok" if a == ("yes" if e["verify"] else "no") else "bad"] += 1
    proc.tokenizer.padding_side = "right"
    model.train()
    n_yes = res["yes_yes"] + res["yes_no"] + res["yes_unparsed"]
    n_no = res["no_yes"] + res["no_no"] + res["no_unparsed"]
    keep = res["yes_yes"] / max(1, n_yes)          # true claims kept
    veto = res["no_no"] / max(1, n_no)             # false claims vetoed
    return {"macro_f1": round((keep + veto) / 2, 4), "true_claims_kept": round(keep, 4),
            "false_claims_vetoed": round(veto, 4), "n_true": n_yes, "n_false": n_no,
            "unparsed": res["yes_unparsed"] + res["no_unparsed"],
            "by_claim": {k: dict(v) for k, v in sorted(by_claim.items())}}


_TYPE_RE = re.compile(r'"injury_type"\s*:\s*"([^"]+)"')


@torch.no_grad()
def evaluate_type(model, proc, examples, limit=0):
    """Injury-type task on injured val regions: accuracy and per-type recall."""
    model.eval()
    proc.tokenizer.padding_side = "left"
    ex = examples[:limit] if limit else examples
    ok, n = collections.Counter(), collections.Counter()
    conf = collections.Counter()
    for i in range(0, len(ex), 8):
        chunk = ex[i:i + 8]
        texts, imgs = [], []
        for e in chunk:
            full, dark = region_views(Image.open(e["image"]).convert("RGB"), e["polygon"])
            texts.append(proc.apply_chat_template(
                to_qwen_messages(e["region"], None, type_task=True), tokenize=False,
                add_generation_prompt=True, enable_thinking=False))
            imgs.extend([full, dark])
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=16, do_sample=False)
        dec = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for e, d in zip(chunk, dec):
            m = _TYPE_RE.search(d or "")
            p = m.group(1).strip() if m else "unparsed"
            n[e["gold_injury"]] += 1
            ok[e["gold_injury"]] += p == e["gold_injury"]
            if p != e["gold_injury"]:
                conf[f"{e['gold_injury']}->{p}"] += 1
    proc.tokenizer.padding_side = "right"
    model.train()
    return {"acc": round(sum(ok.values()) / max(1, sum(n.values())), 4),
            "recall": {c: f"{ok[c]}/{n[c]}" for c in P.TYPE_CLASSES if n[c]},
            "confusions": dict(conf.most_common())}


@torch.no_grad()
def evaluate(model, proc, examples, max_new_tokens=64, limit=0):
    if examples and "claim" in examples[0]:
        return evaluate_verify(model, proc, examples, limit)
    model.eval()
    proc.tokenizer.padding_side = "left"
    ex = [e for e in examples if e["gold_injury"] is not None]
    if limit:
        ex = ex[:limit]
    gold, pred = [], []
    bs = 8
    for i in range(0, len(ex), bs):
        chunk = ex[i:i + bs]
        texts, imgs = [], []
        for e in chunk:
            full, dark = region_views(Image.open(e["image"]).convert("RGB"), e["polygon"])
            texts.append(proc.apply_chat_template(to_qwen_messages(e["region"], None),
                                                  tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False))
            imgs.extend([full, dark])
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        dec = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for e, d in zip(chunk, dec):
            gold.append(e["gold_injury"])
            pred.append(parse_injury(d) or "unparsed")
    proc.tokenizer.padding_side = "right"
    model.train()
    return score(gold, pred)


def score(gold, pred):
    per = {}
    for c in INJURY_CLASSES:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        per[c] = {"P": round(pr, 4), "R": round(rc, 4), "F1": round(f1, 4), "n": tp + fn}
    present = [c for c in INJURY_CLASSES if per[c]["n"] > 0]
    macro = sum(per[c]["F1"] for c in present) / max(1, len(present))
    pos = [c for c in present if c != "None"]
    macro_pos = sum(per[c]["F1"] for c in pos) / max(1, len(pos))
    return {"macro_f1": round(macro, 4), "macro_f1_injuries": round(macro_pos, 4),
            "acc": round(sum(g == p for g, p in zip(gold, pred)) / max(1, len(gold)), 4),
            "unparsed": sum(p == "unparsed" for p in pred), "n": len(gold), "per_class": per}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default="corrected.train.jsonl")
    ap.add_argument("--test", default=None,
                    help="optional untouched test jsonl (e.g. the 21 rows of corrected.jsonl "
                         "not in corrected.train.jsonl), scored at the end")
    ap.add_argument("--image-root", default="../data/gallery_train")
    ap.add_argument("--polygons", default="gold",
                    help="'gold' or a DensePose prediction jsonl (see module doc)")
    ap.add_argument("--fold", type=int, default=0,
                    help="held-out fold; -1 = train on ALL rows (deployment model) and "
                         "use --test as the per-epoch eval / best-epoch pick")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--task", choices=["injury", "verify"], default="injury",
                    help="injury = the classifier (default); verify = the frame checker: "
                         "yes/no on one claimed injury per region (prompts.build_messages_verify)")
    ap.add_argument("--verify-neg-ratio", type=float, default=1.5,
                    help="--task verify: false claims per true claim in train")
    ap.add_argument("--type-per-class", type=int, default=0,
                    help="--task injury: also train the injury-TYPE task on injured regions "
                         "(prompts.build_messages_type), this many examples per type per "
                         "epoch, drawn evenly over casualties (0 = off)")
    ap.add_argument("--no-lora-vit", dest="lora_vit", action="store_false")
    ap.add_argument("--no-lora-llm", dest="lora_llm", action="store_false",
                    help="no decoder LoRA (staged SFT stage A: vision encoder + merger only)")
    ap.add_argument("--no-train-merger", dest="train_merger", action="store_false")
    ap.add_argument("--llm-first-layer", type=int, default=0,
                    help="LoRA only decoder layers >= this (e.g. 12 = late-decoder only)")
    ap.add_argument("--balance-cap", type=float, default=8.0)
    ap.add_argument("--no-balance", dest="balance", action="store_false")
    ap.add_argument("--max-pixels", type=int, default=12 * 448 * 448)
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1",
                    help="injury prompt version (prompts.py). v1 = what every existing "
                         "checkpoint was trained on; v2 = added burn/closed/amputation/"
                         "lighting cues. Saved in args.json; inference must use the same.")
    ap.add_argument("--photo-aug", type=float, default=0.0,
                    help="probability of a random image-quality augmentation per training "
                         "example (photo_aug.py: exposure, blur, low-res, JPEG, glare...); 0 = off")
    ap.add_argument("--photo-aug-max-ops", type=int, default=0,
                    help="at most this many augmentation ops per example (0 = no limit; 1 = mild). "
                         "p=0.7 with no limit made the model over-call Open (test21 0.28 at epoch 0)")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume-adapter", default=None,
                    help="continue from a saved epoch dir (e.g. <output>/epoch1): loads the "
                         "LoRA + merger weights instead of fresh ones. Optimizer state is not "
                         "saved, so AdamW restarts; the LR schedule resumes at --start-epoch.")
    ap.add_argument("--start-epoch", type=int, default=0,
                    help="first epoch to run (with --resume-adapter: last finished epoch + 1)")
    args = ap.parse_args()
    P.set_prompt_version(args.prompt)
    if os.environ.get("GPU_MEM_FRACTION"):          # parallel lanes on one GPU (run_sft_grpo.sh)
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRACTION"]))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.output,
              "args_resume.json" if args.resume_adapter else "args.json"), "w"), indent=1)

    rows = load_folds(args.data)
    if args.fold < 0:
        if not args.test:
            raise SystemExit("--fold -1 needs --test (the only data left to evaluate on)")
        train_rows, val_rows = rows, load_folds(args.test)
    else:
        train_rows, val_rows = split_rows(rows, args.fold)
    train_ex, sk_t = build_examples(train_rows, args.image_root, args.polygons)
    val_ex, sk_v = build_examples(val_rows, args.image_root, args.polygons)
    print(f"[data] fold {args.fold}: {len(train_rows)} train / {len(val_rows)} val frames -> "
          f"{len(train_ex)} / {len(val_ex)} region examples "
          f"(polygons={args.polygons}; skipped {sk_t}/{sk_v} regions w/o polygon)")
    missing = [e["image"] for e in train_ex + val_ex if not os.path.exists(e["image"])]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[0]}")
    type_ex, type_val = [], []
    if args.type_per_class and args.task == "injury":
        type_ex = build_type_examples(train_ex, args.type_per_class, args.seed)
        type_val = build_type_examples(val_ex)
    if args.balance:
        train_ex = balance_region_examples(train_ex, args.balance_cap)
    if type_ex:
        print(f"[type] + {len(type_ex)} type examples on top of {len(train_ex)} injury "
              f"examples; {len(type_val)} injured val regions scored on type each epoch")
        train_ex = train_ex + type_ex
    if args.task == "verify":
        train_ex = build_verify_examples(train_ex, args.verify_neg_ratio, args.seed)
        val_ex = build_verify_examples(val_ex, train=False, seed=args.seed)

    model, proc = load_model(args.model, args)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if args.resume_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
        model.print_trainable_parameters()
        print(f"[resume] adapter {args.resume_adapter} -> starting at epoch {args.start_epoch}",
              flush=True)
    else:
        model = attach_lora(model, args)

    dl = DataLoader(RegionDataset(train_ex, args.photo_aug, args.photo_aug_max_ops),
                    batch_size=args.batch, shuffle=True,
                    collate_fn=Collator(proc), num_workers=4, persistent_workers=True)
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) *
        0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm)))))

    log = open(os.path.join(args.output, "train_log.jsonl"), "a")
    best, step, t0 = -1.0, 0, time.time()
    if args.start_epoch:
        # put the cosine schedule where the interrupted run would have been
        step = args.start_epoch * steps_per_epoch
        for _ in range(step):
            sched.step()
        bj = os.path.join(args.output, "best", "val.json")
        if os.path.isfile(bj):              # don't let a worse epoch overwrite best/
            best = json.load(open(bj))["val"]["macro_f1"]
        print(f"[resume] step {step}, lr {sched.get_last_lr()[0]:.3g}, best so far {best:.4f}",
              flush=True)
    model.train()
    for ep in range(args.start_epoch, args.epochs):
        run = 0.0
        for i, batch in enumerate(dl):
            batch = {k: v.cuda() for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            run += loss.item()
            if (i + 1) % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                rec = {"step": step, "epoch": ep, "loss": round(run / 10, 4),
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                run = 0.0
            if args.max_steps and step >= args.max_steps:
                break
        # ---- end of epoch: held-out fold eval + save ----
        m = evaluate(model, proc, val_ex, limit=args.eval_limit)
        rec = {"epoch": ep, "step": step, "val": m}
        if type_val:
            rec["val_type"] = evaluate_type(model, proc, type_val, limit=args.eval_limit)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        ep_dir = os.path.join(args.output, f"epoch{ep}")
        model.save_pretrained(ep_dir)
        proc.save_pretrained(ep_dir)
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            model.save_pretrained(os.path.join(args.output, "best"))
            proc.save_pretrained(os.path.join(args.output, "best"))
            json.dump(rec, open(os.path.join(args.output, "best", "val.json"), "w"), indent=1)
        if args.max_steps and step >= args.max_steps:
            break

    if args.test and args.fold >= 0:     # fold -1 already evaluated --test every epoch
        from peft import PeftModel  # noqa: F401  (adapter already attached = last epoch)
        test_rows = load_folds(args.test)
        test_ex, _ = build_examples(test_rows, args.image_root, args.polygons)
        m = evaluate(model, proc, test_ex)
        json.dump(m, open(os.path.join(args.output, "test_last_epoch.json"), "w"), indent=1)
        print("[test]", json.dumps(m))
    print(f"[mem] peak allocated {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, "
          f"reserved {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB")
    print(f"[done] best val macro-F1 {best:.4f} -> {args.output}/best")


if __name__ == "__main__":
    main()
