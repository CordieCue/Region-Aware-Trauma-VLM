"""Merge a qwen_train.py LoRA adapter into Qwen3.5-2B -> a standalone model dir for vLLM.

vLLM's LoRA path cannot serve these adapters as-is: they put LoRA on the VISION
tower and carry a fully-trained merger (peft modules_to_save), neither of which
vLLM's adapter loader applies. So each adapter is baked into the base weights.

The processor is saved with the SAME pixel budget training used
(image_processor.size longest_edge = 12*448*448), so vLLM's server-side resize
matches qwen_train / deploy_qwen exactly.

  python merge_qwen_adapter.py --adapter ../weights/qwen35_2b_gold_f0/best \
      --out ../weights/qwen35_2b_gold_f0_merged
  # adapter trained on top of an already-merged model (staged SFT stage B, GRPO):
  python merge_qwen_adapter.py --base <stageA_merged> --adapter <stageB>/best --out <final>
"""
from __future__ import annotations

import argparse
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pixels", type=int, default=12 * 448 * 448)
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from peft import PeftModel

    base = Qwen3_5ForConditionalGeneration.from_pretrained(args.base, dtype=torch.bfloat16)
    ref = {k: v.clone() for k, v in base.state_dict().items() if "visual.merger" in k}
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()

    # the trained merger (modules_to_save) must have replaced the base one -- unless the
    # adapter never trained it (staged-SFT stage B, GRPO: decoder-only LoRA on a merged base)
    acfg = json.load(open(os.path.join(args.adapter, "adapter_config.json")))
    merger_trained = bool(acfg.get("modules_to_save"))
    sd = model.state_dict()
    changed = [k for k in ref if not torch.equal(ref[k], sd[k])]
    if merger_trained and not changed:
        raise SystemExit("merger weights unchanged after merge -- modules_to_save not applied")

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    proc = AutoProcessor.from_pretrained(args.base)
    proc.image_processor.size = {"shortest_edge": 56 * 56, "longest_edge": args.max_pixels}
    proc.save_pretrained(args.out)
    json.dump({"base": args.base, "adapter": os.path.abspath(args.adapter),
               "max_pixels": args.max_pixels, "merger_tensors_changed": len(changed)},
              open(os.path.join(args.out, "merge_info.json"), "w"), indent=1)
    print(f"[merge] {args.adapter} -> {args.out}  (merger tensors changed: {len(changed)})")


if __name__ == "__main__":
    main()
