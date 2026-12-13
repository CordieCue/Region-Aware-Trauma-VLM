"""Sapiens2 0.8B region model with FP4 weights (E2M1 + one bf16 scale per 16 weights).

The fine-tuned region model (weights/sapiens2_regions_all_bf16, base facebook/sapiens2-seg-0.8b)
is 98% Linear layers (812 M of 827 M parameters). Those are stored as 4-bit E2M1 codes, two per
byte, with a bf16 scale per group of GROUP input weights (the NVFP4 layout, with a bf16 instead of
an FP8 scale); the conv head, norms and embeddings stay bf16. 1.66 GB -> ~0.5 GB on disk and in
GPU memory. The Orin (sm_87) has no FP4 math: each layer's weights are expanded to bf16 right
before its matmul (one layer at a time), so the saving is memory, not speed. No extra packages:
plain PyTorch + safetensors + transformers.

    python3 sapiens_fp4.py quantize weights/sapiens2_regions_all_bf16 weights/sapiens2_regions_0.8b_fp4
    python3 sapiens_fp4.py compare  weights/sapiens2_regions_all_bf16 weights/sapiens2_regions_0.8b_fp4 <images...>

Load: load_fp4(model_dir, device) (segmenter.SapiensRegions does it for a folder holding
quant_config.json).
"""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP = 16
# E2M1: sign bit + the 8 magnitudes below; code = sign << 3 | index
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_BOUNDS = (E2M1[1:] + E2M1[:-1]) / 2           # round to nearest magnitude
LUT = torch.cat([E2M1, -E2M1])                  # 16 code values


def quantize_weight(w, group=GROUP):
    """[out, in] float -> (packed uint8 [out, in/2], bf16 scales [out, in/group])."""
    out_f, in_f = w.shape
    g = w.float().reshape(out_f, in_f // group, group)
    scale = (g.abs().amax(-1, keepdim=True) / 6.0).clamp(min=1e-12)
    scale = scale.to(torch.bfloat16).float().clamp(min=1e-12)      # what will be stored
    x = g / scale
    idx = torch.bucketize(x.abs(), _BOUNDS.to(x.device))           # 0..7
    code = (idx | ((x < 0).to(idx.dtype) << 3)).to(torch.uint8).reshape(out_f, in_f)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed.contiguous(), scale.squeeze(-1).to(torch.bfloat16).contiguous()


def dequantize_weight(packed, scales, dtype=torch.bfloat16, lut=None):
    out_f = packed.shape[0]
    lut = LUT.to(packed.device, dtype) if lut is None else lut
    code = torch.stack([packed & 0xF, packed >> 4], -1).reshape(out_f, -1)
    w = lut[code.long()]
    group = w.shape[1] // scales.shape[1]
    return (w.reshape(out_f, -1, group) * scales.to(dtype).unsqueeze(-1)).reshape(out_f, -1)


class FP4Linear(nn.Module):
    """nn.Linear with FP4 weights, expanded to bf16 per call."""

    def __init__(self, in_features, out_features, bias=True, group=GROUP):
        super().__init__()
        self.in_features, self.out_features, self.group = in_features, out_features, group
        self.register_buffer("qweight", torch.empty(out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty(out_features, in_features // group, dtype=torch.bfloat16))
        self.register_buffer("lut", LUT.clone().to(torch.bfloat16), persistent=False)
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16)) if bias else None

    def forward(self, x):
        w = dequantize_weight(self.qweight, self.scales, x.dtype, self.lut.to(x.dtype))
        return F.linear(x, w, None if self.bias is None else self.bias.to(x.dtype))


def quantize_dir(src, dst, group=GROUP):
    from safetensors.torch import save_file
    from transformers import Sapiens2ForSemanticSegmentation
    model = Sapiens2ForSemanticSegmentation.from_pretrained(src, dtype=torch.bfloat16).eval()
    os.makedirs(dst, exist_ok=True)
    state, names = {}, []
    lin = {n for n, m in model.named_modules()
           if isinstance(m, nn.Linear) and m.in_features % group == 0}
    for n, m in model.named_modules():
        if n in lin:
            q, s = quantize_weight(m.weight.data, group)
            state[f"{n}.qweight"], state[f"{n}.scales"] = q, s
            if m.bias is not None:
                state[f"{n}.bias"] = m.bias.data.to(torch.bfloat16).contiguous()
            names.append(n)
    for k, v in model.state_dict().items():
        mod = k.rsplit(".", 1)[0]
        if mod not in lin:
            state[k] = v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous()
    save_file(state, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(dst)
    for f in ("preprocessor_config.json",):
        if os.path.exists(os.path.join(src, f)):
            with open(os.path.join(src, f)) as a, open(os.path.join(dst, f), "w") as b:
                b.write(a.read())
    with open(os.path.join(dst, "quant_config.json"), "w") as f:
        json.dump({"format": "fp4_e2m1", "group_size": group, "scale_dtype": "bfloat16",
                   "source": os.path.abspath(src), "modules": names}, f, indent=1)
    mb = os.path.getsize(os.path.join(dst, "model.safetensors")) / 1e6
    print(f"{len(names)} Linear layers -> FP4 (group {group}); {dst}/model.safetensors {mb:.0f} MB")


def load_fp4(model_dir, device="cuda"):
    """The FP4 folder -> Sapiens2ForSemanticSegmentation (eval) on `device`, bf16 elsewhere."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, Sapiens2ForSemanticSegmentation
    with open(os.path.join(model_dir, "quant_config.json")) as f:
        qc = json.load(f)
    if qc.get("format") != "fp4_e2m1":
        raise ValueError(f"{model_dir}: unknown quantization {qc.get('format')!r}")
    config = AutoConfig.from_pretrained(model_dir)
    with torch.device("meta"):
        model = Sapiens2ForSemanticSegmentation(config)
        for n in qc["modules"]:                              # nothing allocated until to_empty
            parent, _, child = n.rpartition(".")
            old = model.get_submodule(n)
            setattr(model.get_submodule(parent) if parent else model, child,
                    FP4Linear(old.in_features, old.out_features, old.bias is not None, qc["group_size"]))
    model = model.to_empty(device=device)
    state = load_file(os.path.join(model_dir, "model.safetensors"), device=str(device))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith((".lut", "inv_freq"))]
    if missing or unexpected:
        raise RuntimeError(f"{model_dir}: missing {missing[:5]} unexpected {unexpected[:5]}")
    for name, mod in model.named_modules():                 # buffers not in the checkpoint
        if isinstance(mod, FP4Linear):
            mod.lut = LUT.to(device, torch.bfloat16)
        elif hasattr(mod, "inv_freq"):
            mod.inv_freq = type(mod)(config).inv_freq.to(device)
    for p in model.parameters():
        if p.is_floating_point():
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def _compare(ref_dir, fp4_dir, images):
    """Per-pixel label agreement + per-region IoU, bf16 vs FP4, on the segmenter's own path."""
    import time
    import numpy as np
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from segmenter import SapiensRegions
    a = SapiensRegions(ref_dir, rotate="none")
    b = SapiensRegions(fp4_dir, rotate="none")
    agree, inter, union = [], np.zeros(8), np.zeros(8)
    ta = tb = 0.0
    for p in images:
        img = Image.open(p).convert("RGB")
        t = time.perf_counter(); la, _ = a._raw_labels(img); ta += time.perf_counter() - t
        t = time.perf_counter(); lb, _ = b._raw_labels(img); tb += time.perf_counter() - t
        agree.append((la == lb).mean())
        for c in range(1, 8):
            inter[c] += ((la == c) & (lb == c)).sum()
            union[c] += ((la == c) | (lb == c)).sum()
    n = len(images)
    iou = {c: round(inter[c] / union[c], 3) for c in range(1, 8) if union[c]}
    print(f"{n} images: pixel agreement {np.mean(agree):.4f} (min {np.min(agree):.4f}); "
          f"region IoU bf16 vs fp4 {iou}; mean {np.mean(list(iou.values())):.3f}")
    print(f"time per image: bf16 {ta / n * 1000:.0f} ms, fp4 {tb / n * 1000:.0f} ms")
    if torch.cuda.is_available():
        print(f"GPU memory now: {torch.cuda.memory_allocated() / 1e9:.2f} GB (both models)")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "quantize":
        quantize_dir(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 5 and sys.argv[1] == "compare":
        _compare(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        print(__doc__)
        sys.exit(1)
