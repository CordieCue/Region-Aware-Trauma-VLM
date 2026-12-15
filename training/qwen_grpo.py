"""GRPO for the Qwen3.5-2B per-region injury classifier (stage 3, after SFT).

Starts from a MERGED SFT model (merge_qwen_adapter.py) and adds a fresh LoRA
(decoder only by default). Per step it samples region examples, generates G answers
for each with sampling, rewards every answer against the gold label, and updates
with group-normalized advantages plus a KL penalty to the SFT model (= the same
model with the LoRA switched off). Same prompts, images, polygons and pixel budget
as qwen_train.py, so the result merges and serves exactly like an SFT adapter.

Reward per answer (gold g, predicted p) -- the point of RL here is that it can
punish what SFT can't single out, i.e. false alarms on healthy regions:
    p == g                          +w_g   (class weight: sqrt(n_max/n_g), capped; None = 1)
    g None, p an injury             -fa    (false alarm,   --r-false-alarm)
    g an injury, p None             -miss  (missed injury, --r-miss)
    g an injury, p another injury   -wrong (wrong type,    --r-wrong-type)
    unparsable / not_assessable     -fmt   (--r-format)

Two reward-model ideas from Perceval (Min et al., CVPR 2026, "perception-centric
process reward models"), adapted to our one-region JSON answers:
  * TOKEN-LEVEL advantage (their eq.): A'_t = A - alpha * m_t * |A|, where m_t marks the
    tokens of the WRONG claim. Our claims are the "injury" and "visibility" values; the
    gold label tells exactly which one is wrong, so the mask is exact (--token-alpha,
    paper's best 0.1; 0 = plain sequence-level GRPO).
  * PERCEPTION reward model: the frame checker (qwen_train.py --task verify) scores every
    claimed injury against the image; reward += lambda * (2 P(yes) - 1) for an injury
    claim, so claims the image does not support are pushed down even when they happen to
    match a noisy label (--checker <adapter>, --checker-weight).

Sampling is class-balanced (--none-frac of the prompts are healthy regions, the rest
split over the injury classes). A group whose G answers all get the same reward
carries no signal; it is redrawn (up to 4x the prompts per step).

  # VM: start from the best SFT checkpoint, merged
  python merge_qwen_adapter.py --adapter runs/qwen35_2b_holdout_fcb_v1/epoch1 \
      --out runs/fcb_v1_ep2_merged
  python qwen_grpo.py --model runs/fcb_v1_ep2_merged --prompt v1 \
      --data split_casualty_fcb/train.jsonl --test split_casualty_fcb/val.jsonl \
      --output runs/qwen35_2b_grpo_fcb_v1
  # serve / eval: the adapter's base is the merged SFT model
  python merge_qwen_adapter.py --base runs/fcb_v1_ep2_merged \
      --adapter runs/qwen35_2b_grpo_fcb_v1/best --out runs/grpo_merged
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
import torch.nn.functional as F
from PIL import Image

import prompts as P
from region_views import region_views
from train_rft import load_folds
from qwen_train import (build_examples, to_qwen_messages, parse_injury, load_model,
                        attach_lora, evaluate)

INJURIES = ["Open", "Closed", "Burn", "Amputation"]


_VAL_RE = {k: re.compile(r'"%s"\s*:\s*"([^"]*)"' % k) for k in ("injury", "visibility")}
_VIS_RE = re.compile(r'"visibility"\s*:\s*"([^"]*)"')


def claim_mask(tok, ids, wrong_keys):
    """1 on the completion tokens that spell the value of each key in wrong_keys."""
    pieces = [tok.decode([t]) for t in ids]
    text, starts = "", []
    for pc in pieces:
        starts.append(len(text))
        text += pc
    m = [0] * len(ids)
    for k in wrong_keys:
        hit = _VAL_RE[k].search(text)
        if not hit:
            continue
        a, b = hit.start(1), hit.end(1)
        for i, st in enumerate(starts):
            if st < b and st + len(pieces[i]) > a:
                m[i] = 1
    return m


def reward(gold, pred, w, a):
    if pred not in P.INJURY_SET:                 # unparsable / not_assessable
        return -a.r_format
    if pred == gold:
        return w[gold]
    if gold == "None":
        return -a.r_false_alarm
    if pred == "None":
        return -a.r_miss
    return -a.r_wrong_type


def class_weights(examples, cap):
    n = collections.Counter(e["gold_injury"] for e in examples if e["gold_injury"])
    top = max(n.values())
    return {c: (1.0 if c == "None" else min(cap, math.sqrt(top / n[c])) if n.get(c) else 1.0)
            for c in P.INJURY_SET}


class Sampler:
    """--none-frac healthy regions, the rest uniform over the injury classes present.
    Within a class, frames the policy already answers perfectly (all G answers right)
    are drawn --easy-weight times as often, so sampling drifts to the frames that still
    produce a learning signal."""

    def __init__(self, examples, none_frac, seed, easy_weight=1.0):
        self.easy_weight = easy_weight
        self.w = {}
        self.rng = random.Random(seed)
        self.by = collections.defaultdict(list)
        for e in examples:
            if e["gold_injury"] in P.INJURY_SET:
                self.by[e["gold_injury"]].append(e)
        self.inj = [c for c in INJURIES if self.by[c]]
        self.none_frac = none_frac if self.by["None"] else 0.0

    def __call__(self):
        c = ("None" if self.rng.random() < self.none_frac else self.rng.choice(self.inj))
        pool = self.by[c]
        return self.rng.choices(pool, weights=[self.w.get(id(e), 1.0) for e in pool])[0]

    def mark_easy(self, e):
        self.w[id(e)] = self.easy_weight

    def injured(self):
        """Uniform over the injury classes, then over that class's frames (hidden-region prompts)."""
        return self.rng.choice(self.by[self.rng.choice(self.inj)])


def hide_region(img, poly_norm):
    """Vision reward input: the region's pixels replaced by flat gray, so nothing inside the
    polygon can support an injury claim. The only right answer is then "None"."""
    from PIL import ImageDraw
    out = img.convert("RGB").copy()
    w, h = out.size
    ImageDraw.Draw(out).polygon([(float(x) * w, float(y) * h) for x, y in poly_norm],
                                fill=(127, 127, 127))
    return out


def token_logps(model, enc, comp, cmask):
    """log p(comp | prompt) per completion token. enc = the prompt encoded for
    comp.shape[0] identical copies (so pixel_values / image_grid_thw line up)."""
    ids = torch.cat([enc["input_ids"], comp], 1)
    am = torch.cat([enc["attention_mask"], cmask], 1)
    kw = {}
    for k, v in enc.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if torch.is_tensor(v) and v.dim() == 2 and v.shape == enc["input_ids"].shape:
            v = torch.cat([v, torch.zeros_like(comp, dtype=v.dtype)], 1)   # mm_token_type_ids
        kw[k] = v
    out = model(input_ids=ids, attention_mask=am, logits_to_keep=comp.shape[1] + 1, **kw)
    logits = out.logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="MERGED SFT model dir (merge_qwen_adapter.py)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", required=True, help="val jsonl, scored every --eval-every steps")
    ap.add_argument("--image-root", default="../data/gallery_train")
    ap.add_argument("--polygons", default="gold")
    ap.add_argument("--output", required=True)
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1",
                    help="MUST be the prompt the SFT model was trained with")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group", type=int, default=8, help="G answers sampled per prompt")
    ap.add_argument("--micro-batch", type=int, default=4, help="answers per forward pass")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.04, help="KL weight to the SFT model")
    ap.add_argument("--none-frac", type=float, default=0.4)
    ap.add_argument("--easy-weight", type=float, default=0.1,
                    help="sampling weight of a frame after all G answers were right (1 = off)")
    ap.add_argument("--photo-aug", type=float, default=0.0,
                    help="photo_aug.augment probability on the rollout image (as qwen_train)")
    ap.add_argument("--photo-aug-max-ops", type=int, default=1)
    ap.add_argument("--r-false-alarm", type=float, default=1.0)
    ap.add_argument("--r-miss", type=float, default=1.0)
    ap.add_argument("--r-wrong-type", type=float, default=0.5)
    ap.add_argument("--r-format", type=float, default=1.0)
    ap.add_argument("--class-weight-cap", type=float, default=3.0)
    ap.add_argument("--token-alpha", type=float, default=0.1,
                    help="Perceval token-level penalty on the wrong claim's tokens (0 = off)")
    ap.add_argument("--hidden-frac", type=float, default=0.0,
                    help="vision reward: this share of prompts shows an INJURED region with its "
                         "pixels grayed out; claiming an injury there is a false alarm (0 = off)")
    ap.add_argument("--consistency-weight", type=float, default=0.0,
                    help="vision reward: +w if a sampled answer names the same injury as the "
                         "model's greedy answer on a second, differently degraded copy of the "
                         "frame, -w if not (0 = off)")
    ap.add_argument("--checker", default=None,
                    help="frame-checker adapter (qwen_train.py --task verify) = perception reward")
    ap.add_argument("--checker-base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--checker-weight", type=float, default=0.3)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-vit", action="store_true", help="also LoRA the vision encoder")
    ap.add_argument("--llm-first-layer", type=int, default=0)
    ap.add_argument("--max-pixels", type=int, default=12 * 448 * 448)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    # grpo_extra_args.txt next to this file: flags appended to the command line. Lets a queued
    # run pick up new settings without editing a bash script that is already executing.
    import shlex
    import sys
    xf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grpo_extra_args.txt")
    extra = shlex.split(open(xf).read()) if os.path.isfile(xf) else []
    if extra:
        print(f"[grpo] extra args from {xf}: {extra}", flush=True)
    a = ap.parse_args(sys.argv[1:] + extra)
    P.set_prompt_version(a.prompt)
    if os.environ.get("GPU_MEM_FRACTION"):          # parallel lanes on one GPU (run_sft_grpo.sh)
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRACTION"]))
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.output, exist_ok=True)
    json.dump({**vars(a), "task": "injury", "method": "grpo"},
              open(os.path.join(a.output, "args.json"), "w"), indent=1)

    train_ex, _ = build_examples(load_folds(a.data), a.image_root, a.polygons)
    val_ex, _ = build_examples(load_folds(a.test), a.image_root, a.polygons)
    missing = [e["image"] for e in train_ex + val_ex if not os.path.exists(e["image"])]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[0]}")
    w = class_weights(train_ex, a.class_weight_cap)
    sample = Sampler(train_ex, a.none_frac, a.seed, a.easy_weight)
    print(f"[grpo] {len(train_ex)} train / {len(val_ex)} val region examples | class weights "
          f"{ {k: round(v, 2) for k, v in w.items()} } | none-frac {sample.none_frac}", flush=True)

    # LoRA on the merged SFT model; merger stays as merged (attach_lora's args contract)
    lora_args = argparse.Namespace(lora_vit=a.lora_vit, lora_llm=True, train_merger=False,
                                   llm_first_layer=a.llm_first_layer, lora_r=a.lora_r,
                                   lora_alpha=a.lora_alpha, max_pixels=a.max_pixels)
    model, proc = load_model(a.model, lora_args)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = attach_lora(model, lora_args)
    tok = proc.tokenizer
    checker = None
    if a.checker:
        from eval_casualty_qwen import Qwen as _Q
        checker = _Q(a.checker_base, a.max_pixels)
        checker.load(a.checker)
        cj = os.path.join(os.path.dirname(os.path.abspath(a.checker)), "args.json")
        checker_prompt = json.load(open(cj)).get("prompt", "v1") if os.path.isfile(cj) else "v1"
        print(f"[grpo] perception reward: checker {a.checker} (prompt {checker_prompt}), "
              f"weight {a.checker_weight}", flush=True)
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.pad_token_id}

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr,
                            weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup_steps))
    log = open(os.path.join(a.output, "train_log.jsonl"), "a")

    def save(tag, m=None):
        d = os.path.join(a.output, tag)
        model.save_pretrained(d)
        proc.save_pretrained(d)
        if m is not None:
            json.dump(m, open(os.path.join(d, "val.json"), "w"), indent=1)

    best, t0 = -1.0, time.time()
    hid_rng = random.Random(a.seed + 1)
    m0 = evaluate(model, proc, val_ex, limit=a.eval_limit)          # = the SFT model
    print(json.dumps({"step": 0, "val": m0}), flush=True)
    log.write(json.dumps({"step": 0, "val": m0}) + "\n")
    best = m0["macro_f1"]

    for step in range(1, a.max_steps + 1):
        st = collections.Counter()
        n_used, tries, n_tok = 0, 0, 0
        groups = []
        # ---- rollouts: keep drawing until prompts_per_step groups carry signal ----
        model.eval()
        while n_used < a.prompts_per_step and tries < 4 * a.prompts_per_step:
            tries += 1
            hidden = bool(sample.inj) and hid_rng.random() < a.hidden_frac
            e = sample.injured() if hidden else sample()
            hidden = hidden and bool(e["polygon"]) and len(e["polygon"]) >= 3
            img = Image.open(e["image"]).convert("RGB")
            img_ref = img
            if a.photo_aug > 0:                 # degrade BEFORE dimming -> both views match
                import photo_aug
                img = photo_aug.augment(img, a.photo_aug, max_ops=a.photo_aug_max_ops)
            if hidden:
                img = hide_region(img, e["polygon"])
            full, dark = region_views(img, e["polygon"])
            text = proc.apply_chat_template(to_qwen_messages(e["region"], None), tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
            with torch.no_grad():
                enc = proc(text=[text] * a.group, images=[full, dark] * a.group,
                           return_tensors="pt").to("cuda")
                out = model.generate(**enc, do_sample=True, temperature=a.temperature,
                                     top_p=1.0, top_k=0, max_new_tokens=a.max_new_tokens)
            comp = out[:, enc["input_ids"].shape[1]:]
            cmask = torch.ones_like(comp)
            for b in range(comp.shape[0]):                 # keep up to and incl. the first stop
                hits = [i for i, t in enumerate(comp[b].tolist()) if t in stop_ids]
                if hits:
                    cmask[b, hits[0] + 1:] = 0
            texts_c = proc.batch_decode(comp, skip_special_tokens=True)
            preds = [parse_injury(t) for t in texts_c]
            g = "None" if hidden else e["gold_injury"]
            r = torch.tensor([reward(g, p, w, a) for p in preds])
            if a.consistency_weight > 0:        # greedy answer on another degraded copy
                import photo_aug
                img2 = photo_aug.augment(img_ref, 1.0, max_ops=a.photo_aug_max_ops)
                if hidden:
                    img2 = hide_region(img2, e["polygon"])
                f2, d2 = region_views(img2, e["polygon"])
                with torch.no_grad():
                    enc2 = proc(text=[text], images=[f2, d2], return_tensors="pt").to("cuda")
                    out2 = model.generate(**enc2, do_sample=False, max_new_tokens=a.max_new_tokens)
                ref_pred = parse_injury(proc.batch_decode(out2[:, enc2["input_ids"].shape[1]:],
                                                          skip_special_tokens=True)[0])
                if ref_pred in P.INJURY_SET:
                    r = r + torch.tensor([a.consistency_weight * (1.0 if p == ref_pred else -1.0)
                                          for p in preds])
                    st["cons_n"] += len(preds)
                    st["cons_agree"] += sum(p == ref_pred for p in preds)
            if checker is not None:
                claims = sorted({p for p in preds if p in P.VERIFY_CLAIMS})
                if claims:
                    P.set_prompt_version(checker_prompt)
                    py = dict(zip(claims, checker.p_yes(
                        [(e["region"], full, dark, c) for c in claims], bs=len(claims))))
                    P.set_prompt_version(a.prompt)
                    r = r + torch.tensor([a.checker_weight * (2 * py[p] - 1) if p in py else 0.0
                                          for p in preds])
                    st["checker_calls"] += len(claims)
            # Perceval token mask: the wrong claim's tokens
            gvis = json.loads(e["target"])["regions"][0].get("visibility")
            tmask = torch.zeros_like(comp, dtype=torch.float)
            if a.token_alpha > 0:
                for b, (t, p) in enumerate(zip(texts_c, preds)):
                    wrong = [k for k, ok in (("injury", p == g),
                                             ("visibility", hidden or (_VIS_RE.search(t) or [None, gvis])[1] == gvis))
                             if not ok]
                    if wrong:
                        tmask[b] = torch.tensor(claim_mask(tok, comp[b].tolist(), wrong),
                                                dtype=torch.float)
            if hidden:
                st["n_hidden"] += len(preds)
                st["hidden_claims"] += sum(p in INJURIES for p in preds)
            else:
                st[f"n_{g}"] += len(preds)
                st[f"ok_{g}"] += sum(p == g for p in preds)
                if g == "None":
                    st["false_alarm"] += sum(p in INJURIES for p in preds)
            st["reward_sum"] += float(r.sum())
            st["answers"] += len(preds)
            if float(r.std()) < 1e-6:
                st["flat_groups"] += 1
                if not hidden and all(p == g for p in preds):
                    sample.mark_easy(e)
                continue
            adv = ((r - r.mean()) / (r.std() + 1e-4)).to("cuda")
            # A'_t = A - alpha * m_t * |A|   (per token)
            adv_t = adv[:, None] - a.token_alpha * tmask.to("cuda") * adv.abs()[:, None]
            st["masked_tokens"] += int(tmask.sum())
            groups.append((text, full, dark, comp, cmask, adv_t))
            n_used += 1
        model.train()

        # ---- policy update ----
        kl_sum, n_mb = 0.0, 0
        for text, full, dark, comp, cmask, adv in groups:
            for i in range(0, comp.shape[0], a.micro_batch):
                c, cm, ad = comp[i:i + a.micro_batch], cmask[i:i + a.micro_batch], adv[i:i + a.micro_batch]
                enc = proc(text=[text] * c.shape[0], images=[full, dark] * c.shape[0],
                           return_tensors="pt").to("cuda")
                with torch.no_grad(), model.disable_adapter():
                    ref = token_logps(model, enc, c, cm)
                lp = token_logps(model, enc, c, cm)
                d = ref - lp
                kl = torch.exp(d) - d - 1                       # k3 estimator, >= 0
                per_tok = -torch.exp(lp - lp.detach()) * ad + a.beta * kl
                m = cm.float()
                loss = ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).sum()
                (loss / (len(groups) * a.group)).backward()
                kl_sum += float(((kl.detach() * m).sum(1) / m.sum(1).clamp(min=1)).sum())
                n_mb += c.shape[0]
                n_tok += int(m.sum())
        if groups:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        rec = {"step": step, "groups": len(groups), "flat_groups": st["flat_groups"],
               "reward": round(st["reward_sum"] / max(1, st["answers"]), 4),
               "kl": round(kl_sum / max(1, n_mb), 5),
               "masked_tokens": st["masked_tokens"], "checker_calls": st["checker_calls"],
               "false_alarm_rate": round(st["false_alarm"] / max(1, st["n_None"]), 4),
               "consistency_agree": round(st["cons_agree"] / max(1, st["cons_n"]), 4),
               "hidden_prompts": st["n_hidden"] // max(1, a.group),
               "hidden_claim_rate": round(st["hidden_claims"] / max(1, st["n_hidden"]), 4),
               "sample_acc": {c: round(st[f"ok_{c}"] / st[f"n_{c}"], 3)
                              for c in P.INJURY_SET if st[f"n_{c}"]},
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

        if step % a.eval_every == 0 or step == a.max_steps:
            m = evaluate(model, proc, val_ex, limit=a.eval_limit)
            print(json.dumps({"step": step, "val": m}), flush=True)
            log.write(json.dumps({"step": step, "val": m}) + "\n")
            log.flush()
            save(f"step{step}", m)
            if m["macro_f1"] > best:
                best = m["macro_f1"]
                save("best", {"step": step, "val": m})
    print(f"[done] best val macro-F1 {best:.4f} (step-0 SFT model: {m0['macro_f1']:.4f}) "
          f"-> {a.output}/best" + ("" if os.path.isdir(os.path.join(a.output, "best")) else
                                   "  (no step beat the SFT model; best/ not written)"))


if __name__ == "__main__":
    main()
