"""
RFT training for the Qwen3-VL-2B triage region model.

Two stages, one script:
  --stage sft   : supervised warm-start on the gold JSON targets (teaches the
                  output grammar so GRPO doesn't waste rollouts learning format)
  --stage grpo  : GRPO on the four rewards from rewards.py
  --stage both  : sft then grpo (grpo resumes from the sft adapter)

k-fold: --fold i holds out sessions with fold==i for eval; everything else
trains. Reward class-weights are fit on the TRAIN split only (no val leakage).

Environment (verified): trl 1.5.1, transformers 5.14.0.dev0, peft 0.19.1,
torch 2.11+cu130, 2x RTX 5060 Ti 16 GB, no deepspeed. vLLM 0.25.1 is installed
but outside TRL's supported 0.12-0.18 range, so generation uses HF (use_vllm
stays False). LoRA keeps the reference model free (adapter-disabled base).

Launch (both GPUs, DDP — the 2B fits per-GPU so data-parallel is fastest):
  accelerate launch --num_processes 2 train_rft.py --stage both --fold 0
Single GPU:
  CUDA_VISIBLE_DEVICES=0 python train_rft.py --stage both --fold 0
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from typing import List

import prompts as P
import rewards as R


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_folds(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def split_rows(rows: List[dict], fold: int):
    train = [r for r in rows if r.get("fold") != fold]
    val = [r for r in rows if r.get("fold") == fold]
    return train, val


SCORABLE = {"None", "Open", "Closed", "Burn", "Amputation"}


def frame_labels(row: dict) -> List[str]:
    return [g.get("injury") for g in row.get("regions", [])
            if g.get("annotated") and g.get("injury") in SCORABLE]


def balance_rows(rows: List[dict], cap: float = 8.0, verbose: bool = True) -> List[dict]:
    """Oversample frames carrying rare injuries, for the SFT stage.

    WHY: SFT is plain cross-entropy on the gold JSON. The class weights in
    rewards.py apply ONLY to the GRPO reward — and GRPO was measured barely
    moving the policy (fold 2: KL 0.001 over 10 epochs, injury 0.496 -> 0.378).
    So SFT decides what the model says, and SFT sees None on 366 of 502 scorable
    regions. It learns to say None: held-out Open recall was 0.154, with 62% of
    open wounds called None.

    A frame repeats by the rarity of the RAREST LABEL IT CONTAINS, at REGION
    level. NOT by make_splits' `stratum` (the session's rarest class): measured,
    stratum weighting DROPS Open from 14.3% to 6.5%, because Open-stratum
    sessions are the common ones and get x1 while every other session multiplies
    around them. That is the opposite of the fix.

    KNOW THE CEILING. Every frame carries ~5-7 regions and most are None, so
    duplicating WHOLE FRAMES can never make None rare — the imbalance is inside
    each frame, not across frames. Measured on fold 0, this moves the region-
    level mix only:
        None 72.9% -> 66.2% | Open 14.3% -> 14.1% | Burn 9.6% -> 14.8%
        Amputation 2.8% -> 4.3% | Closed 0.4% -> 0.6%   (102 -> 519 frames)
    Real per-region rebalancing needs a WEIGHTED LOSS over the tokens of each
    region, not frame duplication — see RFT.txt section 10.4. This is the cheap
    version that needs no custom loss and no change to TRL's collator.

    Fit reward weights on the ORIGINAL rows, never these — duplication would
    flatten the very frequencies those weights encode.
    """
    from collections import Counter
    counts = Counter(l for r in rows for l in frame_labels(r))
    if not counts:
        return list(rows)
    top = max(counts.values())
    w = {c: min(cap, top / max(1, n)) for c, n in counts.items()}

    out = []
    for r in rows:
        labs = frame_labels(r)
        reps = max(1, int(round(max([w.get(l, 1.0) for l in labs] or [1.0]))))
        out.extend([r] * reps)

    if verbose:
        after = Counter(l for r in out for l in frame_labels(r))
        tb, ta = sum(counts.values()), sum(after.values())
        print(f"[sft] rare-class oversampling (cap {cap:g}): "
              f"{len(rows)} -> {len(out)} frames")
        for c in sorted(counts, key=lambda k: -counts[k]):
            print(f"       {c:11s} {100*counts[c]/tb:5.1f}% -> {100*after[c]/ta:5.1f}%"
                  f"   (weight x{w[c]:.1f})")
    return out


def make_dataset(rows: List[dict], with_completion: bool):
    """Build a datasets.Dataset. `image` is cast to Image() so it loads lazily.

    with_completion=True  -> SFT prompt-completion format. TRL's VLM collator
        needs the keys "prompt" and "completion" (NOT "messages"; a "messages"
        key routes to the language-modeling collator, which rejects
        completion_only_loss). Only these three columns are emitted so nothing
        confuses the collator.

    with_completion=False -> GRPO rollout format: "prompt" + "image" + the
        JSON-string "regions" the reward funcs consume.
    """
    from datasets import Dataset, Image

    records = []
    for r in rows:
        img = r["image_local"]
        if with_completion:
            records.append({
                "prompt": P.build_messages(),   # text-only system+user turns
                "completion": [{"role": "assistant", "content": P.build_target(r)}],
                "image": img,
            })
        else:
            records.append({
                "prompt": P.build_messages(),
                "image": img,
                "regions": json.dumps(r["regions"]),   # forwarded to reward funcs
            })

    ds = Dataset.from_list(records)
    ds = ds.cast_column("image", Image())            # path string -> lazy PIL
    return ds


# ---------------------------------------------------------------------------
# per-region ("single-label") task
# ---------------------------------------------------------------------------
# The framing sweep proved the region-crop model beat the whole-body model
# (0.529 vs 0.265) NOT because of cropping — every framing tied — but because of
# three things the 7-region dump cannot have: a single-label target, ~all of the
# loss on the one injury token (vs ~1/7), and per-CLASS balancing. Asking about
# ONE region per example delivers all three AND keeps the box, so localization
# stays load-bearing. Output schema is still {"regions":[ <one region> ]} so
# rewards.py is used unchanged — its funcs already match region-by-region.

OVERSAMPLE = {"Open", "Closed", "Burn", "Amputation"}   # scored positives only


def per_region_examples(rows: List[dict]) -> List[dict]:
    """Expand each frame into 7 single-region examples.

    Every region becomes its own example, including occluded ones (target =
    not_assessable/occluded/null-bbox) so the model still learns to abstain. The
    `injury_key` drives balancing: the region's injury if it is a scored class,
    else the not_assessable bucket (never oversampled)."""
    out = []
    for r in rows:
        img = r["image_local"]
        by = {rg.get("region"): rg for rg in r.get("regions", [])}
        for name in P.REGIONS:
            rg = by.get(name) or {"region": name, "annotated": False}
            if rg.get("region") != name:
                rg = {**rg, "region": name}
            inj = rg.get("injury")
            key = inj if inj in SCORABLE else "not_assessable"
            out.append({
                "image": img,
                "region": name,
                "target": P.build_target_region(r, name),   # SFT completion
                "gt": [rg],                                  # forwarded to rewards
                "injury_key": key,
            })
    return out


def balance_region_examples(examples: List[dict], cap: float = 8.0,
                            verbose: bool = True) -> List[dict]:
    """Oversample rare SCORED positives at the example (= single label) level.

    This is win #3, and the reason it works here and NOT in balance_rows: there,
    a frame carried 5-7 regions so duplicating it dragged None along and could
    never make None rare (72.9% -> 66.2% was the ceiling). Here one example
    carries one label, so Open/Burn/Amputation/Closed lift cleanly while None and
    not_assessable stay x1. Same proven scheme as train_region.balance()."""
    from collections import Counter
    counts = Counter(e["injury_key"] for e in examples)
    if not counts:
        return list(examples)
    top = max(counts.values())
    reps = {k: (min(int(cap), max(1, int(round(top / n)))) if k in OVERSAMPLE else 1)
            for k, n in counts.items()}
    out = [e for e in examples for _ in range(reps[e["injury_key"]])]
    if verbose:
        after = Counter(e["injury_key"] for e in out)
        tb, ta = sum(counts.values()), sum(after.values())
        print(f"[sft/per-region] rare-positive oversampling (cap {cap:g}): "
              f"{len(examples)} -> {len(out)} examples")
        for c in sorted(counts, key=lambda k: -counts[k]):
            print(f"       {c:15s} {counts[c]:4d} x{reps[c]:<2d} -> {after[c]:4d}"
                  f"   ({100*counts[c]/tb:5.1f}% -> {100*after[c]/ta:5.1f}%)")
    return out


def make_region_dataset(examples: List[dict], with_completion: bool):
    """Per-region analogue of make_dataset. Same collator contract: SFT gets
    prompt/completion/image; GRPO gets prompt/image/regions (one-element list)."""
    from datasets import Dataset, Image

    records = []
    for e in examples:
        if with_completion:
            records.append({
                "prompt": P.build_messages_region(e["region"]),
                "completion": [{"role": "assistant", "content": e["target"]}],
                "image": e["image"],
            })
        else:
            records.append({
                "prompt": P.build_messages_region(e["region"]),
                "image": e["image"],
                "regions": json.dumps(e["gt"]),
            })
    ds = Dataset.from_list(records)
    ds = ds.cast_column("image", Image())
    return ds


# ---------------------------------------------------------------------------
# model / processor
# ---------------------------------------------------------------------------

def load_model_and_processor(model_id: str, max_pixels: int, dtype="bfloat16",
                             device_map=None, max_memory=None):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    processor = AutoProcessor.from_pretrained(
        model_id,
        # cap vision tokens: a 548x384 crop is small, but bound it so an
        # 8-way GRPO group of images fits in 16 GB.
        max_pixels=max_pixels,
        padding_side="left",   # generation needs left padding
    )
    load_kw = dict(dtype=getattr(torch, dtype), attn_implementation="sdpa")
    if device_map:
        # MODEL-PARALLEL: dispatch the model's layers across the GPUs so the two
        # cards act as one memory pool (GPU0 filled first up to its max_memory
        # cap, the rest spilled to GPU1). Single process ONLY -- must not be
        # launched under accelerate DDP, which would instead put a full model on
        # each card. HF Trainer detects hf_device_map and skips DDP / .to(device).
        load_kw["device_map"] = device_map
        if max_memory:
            load_kw["max_memory"] = max_memory
    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
    model.config.use_cache = False
    if device_map and hasattr(model, "hf_device_map"):
        placed = collections.Counter(model.hf_device_map.values())
        print(f"[device-map] {device_map} -> modules per device: {dict(placed)}")
    return model, processor


def _parse_max_memory(spec):
    """'0=12GiB,1=15GiB' -> {0:'12GiB', 1:'15GiB'}. Empty/None -> {}."""
    out = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        out[int(k.strip())] = v.strip()
    return out


def resolve_device_map(args):
    """(device_map, max_memory) for model-parallel loading, or (None, None) to
    keep the default single-device / DDP placement.

    auto     : fill GPU0 up to its cap, then spill remaining layers to GPU1
               (matches "focus GPU0, overflow to the second card").
    balanced : split layers ~evenly across both cards -- the best OOM relief,
               since activation/KV pressure is then shared, not piled on GPU0.
    Default cap leaves a few GiB free on GPU0 (it also holds the desktop) so the
    GRPO KV cache does not OOM it."""
    dm = getattr(args, "device_map", "none")
    if dm in (None, "none"):
        return None, None
    import torch
    n = torch.cuda.device_count()
    if n < 2:
        print(f"[device-map] {n} GPU visible -- need >=2; ignoring --device-map")
        return None, None
    if dm == "split-vision":
        # Put the vision encoder on GPU 1, and the LLM (model.layers, lm_head, etc.) on GPU 0
        return {"model.visual": 1, "": 0}, None
    mm = _parse_max_memory(args.max_memory)
    if not mm:
        gib = [torch.cuda.get_device_properties(i).total_memory // (1024 ** 3)
               for i in range(n)]
        mm = {0: f"{max(1, gib[0] - 3)}GiB"}          # headroom for KV cache + desktop
        for i in range(1, n):
            mm[i] = f"{max(1, gib[i] - 1)}GiB"
    return dm, mm


# LoRA target sets. LLM = language tower (unchanged). VISION = the Qwen3-VL
# vision encoder — these leaf names exist ONLY in the ViT/mergers, never the LLM,
# so PEFT's endswith-match can't leak into the language tower:
#   attn.qkv / attn.proj      -> vision self-attention (24 blocks)
#   linear_fc1 / linear_fc2   -> vision MLP (24 blocks) + main merger + 3 deepstack mergers
LLM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
VISION_TARGETS = ["attn.qkv", "attn.proj", "linear_fc1", "linear_fc2"]
# projector = the vision->LLM merger(s). Targeted by FULL PATH so we DON'T also
# hit the vision ENCODER blocks' MLP (which share the linear_fc1/2 suffix).
PROJECTOR_TARGETS = [
    "model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2",
    "model.visual.deepstack_merger_list.0.linear_fc1", "model.visual.deepstack_merger_list.0.linear_fc2",
    "model.visual.deepstack_merger_list.1.linear_fc1", "model.visual.deepstack_merger_list.1.linear_fc2",
    "model.visual.deepstack_merger_list.2.linear_fc1", "model.visual.deepstack_merger_list.2.linear_fc2",
]


def lora_config(target="llm", r=16, alpha=None):
    from peft import LoraConfig
    tm = {"llm": LLM_TARGETS, "vision": VISION_TARGETS,
          "both": LLM_TARGETS + VISION_TARGETS,
          # decoder (LLM) + projector, vision ENCODER frozen. q_proj/etc. hit only
          # the decoder (encoder uses fused attn.qkv); merger by full path.
          "decoder-proj": LLM_TARGETS + PROJECTOR_TARGETS}[target]
    return LoraConfig(
        r=r,
        lora_alpha=alpha if alpha is not None else 2 * r,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=tm,
    )


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

def run_sft(args, train_rows, val_rows):
    from trl import SFTConfig, SFTTrainer

    dm, mm = resolve_device_map(args)
    model, processor = load_model_and_processor(args.model, args.max_pixels,
                                                device_map=dm, max_memory=mm)
    # --init-adapter: bake an existing adapter (e.g. the fold-0 GRPO language-tower
    # LoRA) into the BASE weights, then attach the NEW LoRA on top. This warm-starts
    # vision-encoder training from the best language model while keeping the language
    # tower frozen (its knowledge is now in the merged base, not a trainable adapter).
    if args.init_adapter and args.init_adapter != "none":
        from peft import PeftModel
        print(f"[sft] merging init adapter into base: {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter)
        model = model.merge_and_unload()
    if args.task == "per-region":
        ex = per_region_examples(train_rows)
        if args.sft_balance == "oversample":
            ex = balance_region_examples(ex, args.sft_balance_cap)
        train_ds = make_region_dataset(ex, with_completion=True)
        # eval stays UNBALANCED and expanded to every region
        eval_ds = (make_region_dataset(per_region_examples(val_rows), with_completion=True)
                   if val_rows else None)
    else:
        sft_rows = (balance_rows(train_rows, args.sft_balance_cap)
                    if args.sft_balance == "oversample" else train_rows)
        train_ds = make_dataset(sft_rows, with_completion=True)
        # eval stays UNBALANCED — a balanced eval set would report a number that
        # no real distribution produces
        eval_ds = make_dataset(val_rows, with_completion=True) if val_rows else None

    out = os.path.join(args.output, f"fold{args.fold}", "sft")
    cfg = SFTConfig(
        output_dir=out,
        num_train_epochs=args.sft_epochs,
        per_device_train_batch_size=args.sft_bs,
        gradient_accumulation_steps=args.sft_accum,
        learning_rate=args.sft_lr,
        warmup_ratio=0.05,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="epoch",
        report_to=args.report_to,
        completion_only_loss=True,     # train on the assistant JSON, not the prompt
        dataset_kwargs={"skip_prepare_dataset": True},  # we pass images ourselves
        remove_unused_columns=False,
        max_length=args.max_length,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,
        peft_config=lora_config(args.lora_target, args.lora_r),
    )
    print(f"[sft] LoRA target={args.lora_target} r={args.lora_r} "
          f"({'+init '+args.init_adapter if args.init_adapter and args.init_adapter!='none' else 'no init'})")
    # --resume-sft: continue an interrupted SFT from a checkpoint instead of
    # restarting. "auto" (the bare flag) resumes the latest checkpoint in `out`;
    # a path resumes that exact one. HF Trainer restores optimizer/scheduler/RNG
    # and the step counter, so the completed steps are not redone. None => fresh.
    resume = args.resume_sft
    if resume == "auto":
        resume = True
    if resume:
        print(f"[sft] resuming from checkpoint: "
              f"{('latest in ' + out) if resume is True else resume}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(out)
    print(f"[sft] saved adapter -> {out}")
    return out


def run_grpo(args, train_rows, val_rows, resume_adapter=None):
    from trl import GRPOConfig, GRPOTrainer

    dm, mm = resolve_device_map(args)
    model, processor = load_model_and_processor(args.model, args.max_pixels,
                                                device_map=dm, max_memory=mm)

    # fit reward weights on TRAIN ONLY, then build the reward callables. Weights
    # are class frequencies over regions, so they are task-independent — fit on
    # the original whole-body rows regardless of --task.
    reward_funcs, meta = R.make_reward_funcs(train_rows, verbose=True)

    if args.task == "per-region":
        train_ds = make_region_dataset(per_region_examples(train_rows), with_completion=False)
        eval_ds = (make_region_dataset(per_region_examples(val_rows), with_completion=False)
                   if val_rows else None)
    else:
        train_ds = make_dataset(train_rows, with_completion=False)
        eval_ds = make_dataset(val_rows, with_completion=False) if val_rows else None

    out = os.path.join(args.output, f"fold{args.fold}", "grpo")
    # Where the Trainer writes per-epoch checkpoints. Default = `out` (same dir
    # as the final adapter). --grpo-ckpt-dir redirects them elsewhere (e.g. a
    # bigger/scratch disk) while the final adapter still lands in `out`.
    ckpt_out = (os.path.join(args.grpo_ckpt_dir, f"fold{args.fold}", "grpo")
                if args.grpo_ckpt_dir else out)
    print(f"[grpo] checkpoints -> {ckpt_out} (per epoch)")
    cfg = GRPOConfig(
        output_dir=ckpt_out,
        num_train_epochs=args.grpo_epochs,
        per_device_train_batch_size=args.num_generations,   # 1 prompt -> G completions / device
        gradient_accumulation_steps=args.grpo_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,   # sampling diversity of the G completions
        learning_rate=args.grpo_lr,
        warmup_ratio=0.05,
        beta=args.beta,                 # KL to the (adapter-disabled) reference
        epsilon=args.epsilon,           # lower PPO clip: ratio floor (1 - eps)
        epsilon_high=args.epsilon_high, # upper clip (1 + eps_high); >eps = "clip-higher"
        scale_rewards=True,             # divide advantage by group std (standard GRPO)
        reward_weights=[0.2, 1.0, 1.0, 1.0],   # format, localization, injury, visibility
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,                 # vLLM 0.25.1 unsupported by trl 1.5.1
        logging_steps=2,
        log_completions=True,
        num_completions_to_print=2,
        save_strategy="epoch",
        report_to=args.report_to,
        remove_unused_columns=False,    # keep `regions` for the reward funcs
    )

    # Resume from the SFT adapter: load it as a TRAINABLE PeftModel before the
    # trainer sees it, then pass peft_config=None so GRPO trains this existing
    # adapter (reference = adapter-disabled base). A fresh run instead hands
    # GRPOTrainer a lora_config to attach a new adapter.
    if resume_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
        peft_cfg = None
    else:
        peft_cfg = lora_config(args.lora_target, args.lora_r)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,
        peft_config=peft_cfg,
    )
    # --resume-grpo: continue an interrupted GRPO run from a per-epoch checkpoint
    # instead of restarting. "auto" (bare flag) = latest checkpoint in ckpt_out;
    # a path resumes that exact one. HF Trainer restores optimizer/scheduler/RNG/
    # step count. This is distinct from --resume-adapter (which warm-starts a
    # FRESH GRPO run from an SFT adapter). None => start from step 0.
    resume = args.resume_grpo
    if resume == "auto":
        resume = True
    if resume:
        print(f"[grpo] resuming from checkpoint: "
              f"{('latest in ' + ckpt_out) if resume is True else resume}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(out)
    with open(os.path.join(out, "reward_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[grpo] saved adapter -> {out}")
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="export/region_reward_dataset.folds.jsonl")
    ap.add_argument("--model", default="../weights/hf_cache/hub/"
                    "models--Qwen--Qwen3-VL-2B-Instruct/snapshots/"
                    "89644892e4d85e24eaac8bacfd4f463576704203")
    ap.add_argument("--stage", choices=["sft", "grpo", "both"], default="both")
    ap.add_argument("--task", choices=["whole-body", "per-region"], default="whole-body",
                    help="whole-body: one example = one frame, 7-region JSON (the "
                         "original). per-region: one example = ONE region — the three "
                         "things that beat the whole-body model in the framing sweep "
                         "(single-label shape, loss on the injury token, real per-class "
                         "balancing) while keeping the box. Inference must match "
                         "(infer.py --task per-region).")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--output", default="runs")
    ap.add_argument("--report-to", default="none")
    ap.add_argument("--resume-adapter", default=None,
                    help="adapter to warm-start GRPO from. Default: auto-use "
                         "runs/fold<F>/sft if present. Pass 'none' to force a fresh LoRA.")
    ap.add_argument("--lora-target", choices=["llm", "vision", "both", "decoder-proj"], default="llm",
                    help="which tower gets LoRA adapters. llm (default) = language "
                         "tower; vision = Qwen3-VL vision encoder (attn+MLP+mergers); "
                         "both = union. Use 'vision' to train the vision path.")
    ap.add_argument("--lora-r", type=int, default=16,
                    help="LoRA rank (alpha defaults to 2r). Use 8 for vision to keep "
                         "trainable params ~3M.")
    ap.add_argument("--init-adapter", default=None,
                    help="SFT only: merge this adapter into the BASE before attaching "
                         "the new LoRA (warm-start vision training from the fold-0 GRPO "
                         "language adapter while keeping the language tower frozen).")
    ap.add_argument("--max-pixels", type=int, default=1003520)   # 980 vision tokens (1003520/1024), bounds vision tokens
    ap.add_argument("--max-length", type=int, default=2048)
    # Observed completions average ~300 tokens with clipped_ratio 0.000 at a
    # 768 cap -- nothing came close. 512 keeps ample headroom and shrinks the
    # generation KV cache, which is pure OOM relief at no quality cost.
    ap.add_argument("--max-completion-length", type=int, default=512)
    # sft
    # 3 epochs (12 steps) was far too few to overwrite Qwen's pretrained
    # coordinate prior -- the model kept emitting [0,1000] boxes. More SFT is
    # the cheapest lever on localization.
    ap.add_argument("--sft-epochs", type=float, default=4.0)
    ap.add_argument("--sft-bs", type=int, default=2)
    ap.add_argument("--sft-accum", type=int, default=8)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    ap.add_argument("--sft-balance", default="oversample", choices=["oversample", "none"],
                    help="oversample frames carrying rare injuries during SFT. "
                         "SFT is unweighted cross-entropy and is where this model "
                         "actually learns, so without this it fits the 462-None "
                         "majority and says None (Open recall was 0.154).")
    ap.add_argument("--sft-balance-cap", type=float, default=8.0,
                    help="max repeats for the rarest stratum")
    ap.add_argument("--resume-sft", nargs="?", const="auto", default=None,
                    metavar="CKPT",
                    help="continue an interrupted SFT from a checkpoint instead of "
                         "restarting. Bare flag = latest checkpoint in "
                         "<output>/fold<F>/sft; give a path to resume a specific one. "
                         "Restores optimizer/scheduler/RNG/step count. Only affects "
                         "--stage sft/both; GRPO warm-start is --resume-adapter.")
    ap.add_argument("--skip-sft-if-done", action="store_true",
                    help="with --stage both: if this fold's SFT adapter already "
                         "exists (<output>/fold<F>/sft/adapter_config.json), skip the "
                         "whole SFT stage and go straight to GRPO, warm-starting from "
                         "it. Lets one --stage both command resume a run whose SFT "
                         "finished but whose GRPO died. No effect on --stage sft/grpo.")
    ap.add_argument("--device-map", choices=["none", "auto", "balanced", "split-vision"], default="none",
                    help="none: one FULL model per GPU via accelerate DDP (default; "
                         "fast, but each card holds the whole model + its own GRPO KV "
                         "cache and can OOM alone). auto/balanced: MODEL-PARALLEL -- "
                         "split the model across the cards so they act as one ~32 GB "
                         "pool. auto fills GPU0 first then spills to GPU1; balanced "
                         "splits layers evenly (best OOM relief). split-vision: puts "
                         "the vision encoder on GPU 1 and the LLM on GPU 0. MUST run single "
                         "process (NPROC=1 / plain `python`, not accelerate DDP); "
                         "slower than DDP but survives the per-card OOM.")
    ap.add_argument("--max-memory", default=None, metavar="SPEC",
                    help="per-GPU cap for --device-map, e.g. '0=12GiB,1=15GiB'. Keep "
                         "GPU0 a few GiB under 16 to leave room for activations + the "
                         "GRPO KV cache. Default: auto (GPU0 total-3GiB, GPU1 total-1GiB).")
    # grpo
    ap.add_argument("--resume-grpo", nargs="?", const="auto", default=None,
                    metavar="CKPT",
                    help="continue an interrupted GRPO run from a checkpoint "
                         "instead of restarting. Bare flag = latest checkpoint in "
                         "the GRPO checkpoint dir (--grpo-ckpt-dir or "
                         "<output>/fold<F>/grpo); give a path to resume a specific "
                         "one. Restores optimizer/scheduler/RNG/step count. Distinct "
                         "from --resume-adapter, which warm-starts a FRESH GRPO run "
                         "from an SFT adapter.")
    ap.add_argument("--grpo-ckpt-dir", default=None, metavar="DIR",
                    help="base directory for GRPO per-epoch checkpoints; the run "
                         "writes to <DIR>/fold<F>/grpo. Default: alongside the "
                         "final adapter in <output>/fold<F>/grpo. Use this to park "
                         "checkpoints on a bigger/scratch disk while keeping the "
                         "final adapter under --output.")
    ap.add_argument("--grpo-epochs", type=float, default=10.0)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--grpo-accum", type=int, default=4)
    # GRPO HAD NO AUTHORITY AT THE OLD SETTINGS (1e-6 / beta 0.04). Fold 2,
    # 10 epochs / 120 steps, measured start -> end:
    #     localization 0.5088 -> 0.5165   (+0.008)
    #     injury       0.4959 -> 0.3775   (WORSE)
    #     visibility   0.4033 -> 0.3282   (WORSE)
    #     kl           0.0003 -> 0.0010
    # A KL that small means the policy never left the reference: the LR was 100x
    # below the SFT LR (1e-4) and beta pulled back what little moved. Whatever
    # the model does was decided by SFT. 1e-5 gives RL enough step to matter and
    # beta 0.02 loosens the leash.
    # WATCH IT: injury FELL at the old setting, so a bigger step can also make
    # things worse faster. Run ONE fold and read rewards/injury/mean and kl
    # before committing five.
    ap.add_argument("--grpo-lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    # PPO clip range on the importance ratio: keep (1 - epsilon), and CLIP-HIGHER
    # raises the top to (1 + epsilon_high) > (1 + epsilon) so RL has more room to
    # push up under-probable-but-good tokens (the rare-injury calls) without the
    # symmetric-0.2 ceiling capping them. In the dead fold-2 run clip_ratio was
    # 0.000 (ratio never hit 0.8/1.2), so epsilon only starts to bite once the
    # bigger LR/beta actually move the policy -- watch clip_ratio/high_mean.
    ap.add_argument("--epsilon", type=float, default=0.2,
                    help="lower PPO clip; ratio floor is (1 - epsilon).")
    ap.add_argument("--epsilon-high", type=float, default=0.3,
                    help="upper PPO clip; ceiling is (1 + epsilon_high). Set above "
                         "--epsilon for clip-higher (default 0.3 vs 0.2) -- only the "
                         "upper bound gets room, so RL can push up under-probable-but-"
                         "correct tokens (the rare-injury calls).")
    # Generation temperature for the G completions. This model is already near-
    # deterministic after SFT (GRPO entropy ~0.1, frac_reward_zero_std up to 0.5),
    # so LOWERING temp starves the group diversity GRPO needs -- keep 1.0, or go UP
    # (~1.1) if exploration looks dead. Do NOT drop it to "restrain randomness":
    # that just makes more groups identical and zero-signal.
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature for GRPO completions (default 1.0). "
                         "Higher = more group diversity/exploration; lower raises "
                         "frac_reward_zero_std and can kill the learning signal.")
    args = ap.parse_args()

    import torch
    if torch.cuda.device_count() > 1 and os.environ.get("LOCAL_RANK") is None and args.device_map == "none":
        raise ValueError(
            "Multiple GPUs are visible but DDP is not initialized (no LOCAL_RANK). "
            "Transformers Trainer will fall back to `nn.DataParallel`, which is incompatible "
            "with Vision-Language Models like Qwen3-VL (it incorrectly splits `pixel_values` "
            "across GPUs, causing tensor size mismatches). \n\n"
            "Please either:\n"
            "  1. Run with DDP: `accelerate launch --num_processes 2 train_rft.py ...`\n"
            "  2. Run with single GPU: `CUDA_VISIBLE_DEVICES=0 python train_rft.py ...`\n"
            "  3. Run with Model Parallelism: add `--device-map balanced` or `--device-map split-vision` to your command."
        )

    rows = load_folds(args.data)
    train_rows, val_rows = split_rows(rows, args.fold)
    print(f"fold {args.fold}: train={len(train_rows)} frames  val={len(val_rows)} frames")

    sft_adapter = None
    if args.stage in ("sft", "both"):
        done_dir = os.path.join(args.output, f"fold{args.fold}", "sft")
        if (args.stage == "both" and args.skip_sft_if_done
                and os.path.exists(os.path.join(done_dir, "adapter_config.json"))):
            sft_adapter = done_dir
            print(f"[sft] --skip-sft-if-done: adapter already at {done_dir} "
                  f"-- skipping SFT, going straight to GRPO warm-started from it")
        else:
            sft_adapter = run_sft(args, train_rows, val_rows)

    if args.stage in ("grpo", "both"):
        # Running GRPO alone (e.g. retrying after an OOM) should still warm-start
        # from this fold's SFT adapter rather than throwing away that training.
        if sft_adapter is None and args.resume_adapter != "none":
            cand = args.resume_adapter or os.path.join(args.output, f"fold{args.fold}", "sft")
            if os.path.exists(os.path.join(cand, "adapter_config.json")):
                sft_adapter = cand
                print(f"[grpo] warm-starting from existing SFT adapter: {cand}")
            else:
                print(f"[grpo] no SFT adapter at {cand} -- starting from a fresh LoRA")
        run_grpo(args, train_rows, val_rows, resume_adapter=sft_adapter)


if __name__ == "__main__":
    main()
