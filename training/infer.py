"""
Inference for the Qwen3-VL-2B triage region model, served by llama.cpp.

Modeled on an earlier internal llama.cpp client: an OpenAI-compatible
client against a running llama-server, prompts taken byte-for-byte from what the
model was trained on. The input here is VIDEO — every sampled frame goes through
YOLO to get the casualty's person box, and the resulting person CROP is what the
model sees, exactly as the training set was built.

  # server already up on :8081
  python infer.py --videos /path/to/clips            # or a dir, or globs
  python infer.py --videos clip.mp4 --draw --out vid_out
  python infer.py --videos clips/ --best-frame-only  # DUAL_VLM behaviour
  python infer.py --images crops/*.jpg               # pre-made crops, no YOLO
  python infer.py --eval 0                           # score a fold's val split

  # or let it start the server itself
  python infer.py --videos clip.mp4 --spawn

WHY THE CROP MATH IS DUPLICATED HERE
The model was trained on person crops built by DUAL_VLM/extract_distill_frames.py
(_person_box, pad_frac=0.12) finished by zs_pose.PoseProvider._finish(min_side=384,
max_upscale=2.0). Feeding it anything else — a full frame, a differently padded
box — is off-distribution, and since every bbox it emits is normalized TO THE CROP,
a different crop silently changes what those coordinates mean. The formulas are
copied here verbatim rather than imported because DUAL_VLM has its own .venv;
they are pinned by test_crop_parity.py. If extract_distill_frames.py changes,
change these.

PROMPTS ARE THE TRAINING PROMPTS, NOT AN INSTRUCTION
prompts.SYSTEM_PROMPT / USER_PROMPT are sent unmodified. A model SFT'd on a single
constant prompt treats that string as a lookup key, not something it interprets;
any other wording is off-distribution and degrades output rather than steering it.
This is the exact bug that made the DUAL_VLM runner understate its model for weeks.
"""

from __future__ import annotations

import argparse
import base64
import collections
import csv
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

import prompts as P
import rewards as R

# --- defaults ---------------------------------------------------------------
LLAMA_SERVER = "llama-server"
DEFAULT_GGUF = "../weights/qwen3vl-2b-triage-fold0-f16.gguf"
DEFAULT_MMPROJ = "../weights/mmproj-Qwen3VL-2B-Instruct-F16.gguf"
# HF backend (default): the GGUF/llama.cpp path silently drops rare-class (Burn/Amp)
# recognition — the mmproj conversion degrades the vision tower — so inference runs
# the HF weights directly. The gold-SFT vision adapter is the validated model.
DEFAULT_HF_ADAPTER = "runs/qwen2b_vis_gold_both/fold1/sft"   # applied on base + fold0-GRPO
DEFAULT_HF_BASE = None                                       # None -> stock Qwen3-VL-2B base
# InternVL3.5 tiling backend (see internvl_ft.md). Per-region SFT/GRPO adapters
# live under .../internvl35/fold<F>/tiles<N>/epoch<K>; default adapter=None (base).
DEFAULT_INTERNVL_MODEL = "../weights/InternVL3_5-1B-Instruct"
# bare filenames -> ultralytics auto-downloads them on first use (portable);
# override with --yoloe-weights / --yolo-weights to point at a local .pt file.
YOLOE_WEIGHTS = "yoloe-11l-seg.pt"
YOLO_POSE_WEIGHTS = "yolo11x-pose.pt"   # legacy
YOLO_DET_WEIGHTS = "yolo11x.pt"         # legacy fallback

# Crop geometry — MUST match extract_distill_frames.py / zs_pose.py.
PERSON_PAD_FRAC = 0.12
CROP_MIN_SIDE = 384
CROP_MAX_UPSCALE = 2.0

# Frame sampling (VideoFrameExtractor defaults from DUAL_VLM/video_to_cropped.py).
#
# The metric is NOT the upstream one. video_to_cropped.py compares frames with
# TM_CCORR_NORMED, which correlates raw intensities and therefore sits at ~0.99
# for ANY two daylight frames — measured 0.966-0.997 between visibly different
# frames of a test clip, all above the 0.92 cutoff, so it discarded 139 of 140
# sampled frames. TM_CCOEFF_NORMED subtracts the mean first and spans 0.049-0.937
# on that same clip, which makes 0.92 mean what it was supposed to mean:
# "near-identical". Keep the threshold, fix the metric.
DEDUP_THRESHOLD = 0.92
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

# Worst-injury-wins ordering for the per-video aggregate. not_assessable is not
# ranked: a region nobody could see must not outrank one somebody assessed.
# Order MUST match DUAL_VLM/zs_common.py SEVERITY (Amputation 4 > Open 3 >
# Burn 2 > Closed 1 > None 0). An earlier version of this file had Burn above
# Open, which silently disagreed with the rest of the project and let a single
# Burn frame outrank seven Open ones.
SEVERITY = ["None", "Closed", "Burn", "Open", "Amputation"]

# --- ground-truth interop (DUAL_VLM/zs_common.py + prompts.py) ---------------
# GT CSVs are keyed by video_id with one integer column per region:
#   0=amputation 1=open 2=closed 3=burn 4=none
INJURY_TO_CODE = {"Amputation": 0, "Open": 1, "Closed": 2, "Burn": 3, "None": 4}
CODE_TO_INJURY = {v: k for k, v in INJURY_TO_CODE.items()}
INJURY_ORDER = [0, 1, 2, 3, 4]

# per-class confidence (HFClient.predict_region_conf): the first generated token id
# of each injury VALUE, used to read the model's own distribution at the injury step.
# Verified distinct for this tokenizer (Amputation begins with the 'Am' piece).
INJURY_CLASSES = ["None", "Open", "Closed", "Burn", "Amputation"]
CLASS_FIRST_ID = {4064: "None", 5002: "Open", 26884: "Closed",
                  66213: "Burn", 6091: "Amputation"}

# Compact per-frame labels. R/L is the CASUALTY's own right/left, and it is
# always shown — see summarize().
REGION_ABBR = {
    "Head": "Head",
    "Torso-Front": "TorsoF",
    "Torso-Back": "TorsoB",
    "Arm-Right": "ArmR",
    "Arm-Left": "ArmL",
    "Leg-Right": "LegR",
    "Leg-Left": "LegL",
}

# our region names -> GT column names
REGION_TO_GT_COL = {
    "Head": "trauma_head",
    "Torso-Front": "trauma_torso_front",
    "Torso-Back": "trauma_torso_back",
    "Arm-Right": "trauma_arm_right",
    "Arm-Left": "trauma_arm_left",
    "Leg-Right": "trauma_leg_right",
    "Leg-Left": "trauma_leg_left",
}


# ---------------------------------------------------------------------------
# llama.cpp client
# ---------------------------------------------------------------------------

def image_to_data_url(img, quality: int = 95) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class TriageClient:
    """OpenAI-compatible chat client for one llama-server holding the triage GGUF."""

    def __init__(self, base_url: str = "http://127.0.0.1:8081", timeout: int = 180):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._proc = None
        self._log = None

    @classmethod
    def spawn(cls, model: str, mmproj: str, port: int = 8081, ctx: int = 16384,
              wait_secs: int = 180, image_max_tokens: int = 980) -> "TriageClient":
        c = cls(base_url=f"http://127.0.0.1:{port}")
        cmd = [LLAMA_SERVER, "--model", model, "--mmproj", mmproj,
               "--host", "127.0.0.1", "--port", str(port),
               "-c", str(ctx), "-ngl", "99", "--parallel", "1",
               "--chat-template-kwargs", '{"enable_thinking":false}',
               # match training resolution: max_pixels=1003520 -> 980 vision tokens
               # (1003520/(16*16*2*2)). Without this llama.cpp uses its own default
               # and feeds the model a resolution it was never trained on.
               "--image-max-tokens", str(image_max_tokens)]
        print("+ " + " ".join(cmd))
        c._log = open("infer_server.log", "w")
        # the .so files sit next to the binary and it carries no RPATH
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.path.dirname(LLAMA_SERVER) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        c._proc = subprocess.Popen(cmd, stdout=c._log, stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + wait_secs
        while time.time() < deadline:
            if c.healthy():
                print("server ready")
                return c
            if c._proc.poll() is not None:
                sys.exit("!! llama-server died on startup — see infer_server.log")
            time.sleep(2)
        sys.exit("!! llama-server never became healthy — see infer_server.log")

    def healthy(self) -> bool:
        try:
            urllib.request.urlopen(f"{self.base_url}/health", timeout=2)
            return True
        except Exception:
            return False

    def model_info(self) -> str:
        """Which GGUF the server is actually holding.

        Without this the report records the infer.py argv but NOT the model that
        produced the numbers — and when you attach to an already-running server
        (the normal case) infer.py has no other way to know. A scoring report
        that cannot name its own model is not evidence of anything.
        """
        try:
            with urllib.request.urlopen(f"{self.base_url}/props", timeout=5) as res:
                d = json.loads(res.read().decode())
            return (f"{d.get('model_path') or d.get('model_alias', '?')}"
                    f"  (llama.cpp {d.get('build_info', '?')})")
        except Exception as e:
            return f"<could not read /props: {e}>"

    def close(self):
        if self._proc:
            self._proc.terminate()
            self._proc.wait()
            self._proc = None
        if self._log:
            self._log.close()
            self._log = None

    def _chat(self, messages, max_tokens: int, temperature: float,
              force_json: bool) -> str:
        """POST one chat completion. Returns the assistant string ("" on error)."""
        payload = {
            "messages": messages,
            # Greedy by default: the SFT targets are one deterministic string per
            # image, so sampling only adds schema noise. --temperature reopens it.
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if force_json:
            # llama-server's json_object grammar makes unparseable output nearly
            # impossible. Safe here because the SFT targets are bare JSON with no
            # <think> block — if you train a thinking variant, turn this off.
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                return json.loads(res.read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"  !! server error: {e}")
            return ""

    def predict(self, image, max_tokens: int = 768, temperature: float = 0.0,
                force_json: bool = True) -> str:
        """One WHOLE-BODY assessment (all 7 regions). Raw assistant string."""
        return self._chat([
            {"role": "system", "content": P.SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": P.USER_PROMPT},
                {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            ]},
        ], max_tokens, temperature, force_json)

    def predict_region(self, image, region: str, max_tokens: int = 128,
                       temperature: float = 0.0, force_json: bool = True) -> str:
        """One SINGLE-REGION assessment. Same image, prompt names one region.

        Matches --task per-region training: the model was SFT'd on this exact
        per-region prompt, so it must be asked the same way at inference or it is
        off-distribution. The output is the single-element {"regions":[...]} form,
        which assess() merges back into the 7-region dict the rest of the pipeline
        consumes."""
        return self._chat([
            {"role": "system", "content": P.SINGLE_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": P._single_user_prompt(region)},
                {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            ]},
        ], max_tokens, temperature, force_json)


class HFClient:
    """Drop-in for TriageClient that runs the HF weights directly (transformers),
    NOT llama.cpp. Same predict()/predict_region() interface so assess() and the
    rest of the pipeline are unchanged.

    Why this is the default: the GGUF path loses Burn/Amputation recognition — the
    mmproj conversion degrades the vision tower (decproj-HF fires Amp 10/12 where
    decproj-GGUF fires 2/12; Burn 5/12 vs 0). The HF model is correct, so we serve
    it. Loads base (+ fold0-GRPO language unless --hf-skip-grpo-merge) + the vision
    adapter via eval_qwen_sft.load(), the exact merge used to validate these models.
    """
    def __init__(self, base_model, vision_adapter, skip_grpo_merge):
        from eval_qwen_sft import load
        self.model, self.proc = load(vision_adapter, base_model, skip_grpo_merge)
        self.base_url = "HF (transformers, in-process)"
        self._desc = (f"HF base={base_model or 'Qwen3-VL-2B'} "
                      f"adapter={vision_adapter or 'none'} "
                      f"grpo_merged={not skip_grpo_merge}")

    def _gen(self, system, user_text, image, max_tokens, temperature):
        import torch
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_text}]},
        ]
        inputs = self.proc.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        kw = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
        if temperature > 0:
            kw["temperature"] = temperature
        with torch.no_grad():
            out = self.model.generate(**inputs, **kw)
        return self.proc.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    def predict(self, image, max_tokens: int = 768, temperature: float = 0.0,
                force_json: bool = True) -> str:
        return self._gen(P.SYSTEM_PROMPT, P.USER_PROMPT, image, max_tokens, temperature)

    def predict_region(self, image, region: str, max_tokens: int = 128,
                       temperature: float = 0.0, force_json: bool = True) -> str:
        return self._gen(P.SINGLE_SYSTEM_PROMPT, P._single_user_prompt(region),
                         image, max_tokens, temperature)

    def predict_region_conf(self, image, region: str, max_tokens: int = 128,
                            temperature: float = 0.0, force_json: bool = True):
        """Like predict_region, but ALSO returns the model's per-class confidence.

        Reads the model's own next-token distribution at the injury step during
        greedy decoding (output_scores) and renormalizes over the 5 injury classes.
        The distribution's argmax equals the decoded label by construction, so it is
        a faithful "how sure was it, per class" for THIS frame. Returns
        (raw_json_str, {class: prob} | None)."""
        import torch
        import torch.nn.functional as F
        messages = [
            {"role": "system", "content": P.SINGLE_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": P._single_user_prompt(region)}]},
        ]
        inputs = self.proc.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        plen = inputs["input_ids"].shape[1]
        kw = dict(max_new_tokens=max_tokens, do_sample=temperature > 0,
                  return_dict_in_generate=True, output_scores=True)
        if temperature > 0:
            kw["temperature"] = temperature
        with torch.no_grad():
            out = self.model.generate(**inputs, **kw)
        gen_only = out.sequences[0][plen:].tolist()
        raw = self.proc.decode(gen_only, skip_special_tokens=True)
        # first generated token that is a class id AND after the word "injury"
        val_t = None
        for t, tid in enumerate(gen_only):
            if tid in CLASS_FIRST_ID and "injury" in self.proc.decode(
                    gen_only[:t], skip_special_tokens=True):
                val_t = t
                break
        if val_t is None:
            return raw, None
        dist = F.softmax(out.scores[val_t][0].float(), dim=-1)
        raw_p = {c: dist[cid].item() for cid, c in CLASS_FIRST_ID.items()}
        s = sum(raw_p.values())
        conf = {c: round(raw_p[c] / s, 4) for c in INJURY_CLASSES} if s > 0 else None
        return raw, conf

    def model_info(self) -> str:
        return self._desc

    def healthy(self) -> bool:
        return True

    def close(self):
        pass


class InternVLClient:
    """InternVL3.5 tiling backend — runs the InternVL weights directly (transformers)
    with dynamic high-res tiling, same predict()/predict_region()/predict_region_conf()
    interface as HFClient so assess() and the whole pipeline are UNCHANGED.

    Why it exists: InternVL's dynamic tiling gives the injury patch much higher
    effective resolution than a single squished crop, which lifted Burn recall from
    the 0.20 wall to ~0.6-0.7 on the held-out fold (see internvl_ft.md). The model is
    SFT'd PER-REGION, so predict_region is the load-bearing call — run with
    --task per-region. --internvl-max-tiles MUST match the adapter's training tiles
    (12 for the tiles12 checkpoints; 1 = the low-res control).
    """
    def __init__(self, model_id, adapter, max_tiles=12, dtype="bfloat16", attn="eager"):
        import torch
        from internvl_train import load_model_tokenizer, IMG_CONTEXT
        self.torch = torch
        self.max_tiles = max_tiles
        self.dtype = dtype
        self._enc = None    # (image_ref, pixel_values, vit_embeds) — reuse across the 7 regions
        model, tok = load_model_tokenizer(model_id, dtype, attn, lang_sdpa=True)
        if adapter and adapter not in ("none", "None"):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            # PeftModel -> LoraModel (.base_model) -> InternVLChatModel (.model)
            core = model.base_model.model
        else:
            # no adapter: load_model_tokenizer already returns the InternVLChatModel.
            # (Do NOT getattr(.,"model") here — that walks into the Qwen3 language
            # tower, which has no num_image_token / img_context_token_id.)
            core = model
        # inference-critical: forward/generate read img_context_token_id (only chat()
        # sets it); system_message overrides the template's default sys prompt.
        core.img_context_token_id = tok.convert_tokens_to_ids(IMG_CONTEXT)
        core.system_message = P.SINGLE_SYSTEM_PROMPT
        self.core = core
        self.model = model.to("cuda").eval()
        self.tok = tok
        self.nit = core.num_image_token
        # per-class first-token ids from THIS tokenizer (Qwen3) for predict_region_conf
        self.class_id = {c: tok(c, add_special_tokens=False).input_ids[0]
                         for c in INJURY_CLASSES}
        self.class_first = {v: k for k, v in self.class_id.items()}
        self.base_url = "InternVL3.5 (transformers, in-process)"
        self._desc = (f"InternVL3.5 base={os.path.basename(model_id.rstrip('/'))} "
                      f"adapter={adapter or 'none'} tiles={max_tiles}")

    def _pixel_values(self, image):
        from internvl_train import build_transform, dynamic_preprocess
        from PIL import Image
        import numpy as np
        if isinstance(image, str):
            pil = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil = Image.fromarray(image).convert("RGB")
        else:
            pil = image.convert("RGB")
        tf = build_transform()
        imgs = dynamic_preprocess(pil, max_num=self.max_tiles)
        return self.torch.stack([tf(im) for im in imgs]).to(
            "cuda", getattr(self.torch, self.dtype))

    def _encode(self, image):
        """Tile + ViT-encode ONCE per frame; reuse across the 7 region calls."""
        if self._enc is not None and self._enc[0] is image:
            return self._enc[1], self._enc[2]
        pv = self._pixel_values(image)
        with self.torch.no_grad():
            vit = self.model.extract_feature(pv)
        self._enc = (image, pv, vit)
        return pv, vit

    def predict(self, image, max_tokens: int = 768, temperature: float = 0.0,
                force_json: bool = True) -> str:
        # whole-body path (not the hot per-region path): plain chat
        self.core.system_message = P.SYSTEM_PROMPT
        pv = self._pixel_values(image)
        gen = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
        with self.torch.no_grad():
            return self.model.chat(self.tok, pv, P.USER_PROMPT, gen, verbose=False)

    def predict_region(self, image, region: str, max_tokens: int = 128,
                       temperature: float = 0.0, force_json: bool = True) -> str:
        from internvl_train import generate_region
        pv, vit = self._encode(image)
        gen = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
        if temperature > 0:
            gen["temperature"] = temperature
        return generate_region(self.model, self.tok, pv, vit, region, self.nit, gen)

    def predict_region_conf(self, image, region: str, max_tokens: int = 128,
                            temperature: float = 0.0, force_json: bool = True):
        """predict_region + the model's per-class injury confidence (renormalized
        over the 5 classes at the injury-value token). Returns (raw_json, {cls:prob}|
        None). Mirrors HFClient but with InternVL's image-token generate path."""
        import torch.nn.functional as F
        from transformers import GenerationConfig
        from internvl_train import build_prompt_answer
        pv, vit = self._encode(image)                     # reuse the per-frame ViT encode
        prompt, _ = build_prompt_answer(region, "", pv.shape[0], self.nit)
        input_ids = self.torch.tensor(
            [self.tok(prompt, add_special_tokens=False).input_ids], device=pv.device)
        attn = self.torch.ones_like(input_ids)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        gcfg = GenerationConfig(max_new_tokens=max_tokens, do_sample=temperature > 0,
                                return_dict_in_generate=True, output_scores=True,
                                pad_token_id=pad)
        with self.torch.no_grad():
            out = self.model.generate(pixel_values=pv, input_ids=input_ids,
                                      attention_mask=attn, visual_features=vit,
                                      generation_config=gcfg)
        # generate() is driven by inputs_embeds internally -> sequences hold ONLY the
        # generated continuation, aligned 1:1 with out.scores.
        gen_only = out.sequences[0].tolist()
        raw = self.tok.decode(gen_only, skip_special_tokens=True)
        val_t = None
        for t, tid in enumerate(gen_only):
            if tid in self.class_first and "injury" in self.tok.decode(
                    gen_only[:t], skip_special_tokens=True):
                val_t = t
                break
        if val_t is None or val_t >= len(out.scores):
            return raw, None
        dist = F.softmax(out.scores[val_t][0].float(), dim=-1)
        raw_p = {c: dist[self.class_id[c]].item() for c in INJURY_CLASSES}
        s = sum(raw_p.values())
        conf = {c: round(raw_p[c] / s, 4) for c in INJURY_CLASSES} if s > 0 else None
        return raw, conf

    def model_info(self) -> str:
        return self._desc

    def healthy(self) -> bool:
        return True

    def close(self):
        pass


def _sq_iou(a, b) -> float:
    """IoU of two [x1,y1,x2,y2] boxes (module-level; used by limb resolution)."""
    if not (isinstance(a, (list, tuple)) and len(a) == 4): return 0.0
    if not (isinstance(b, (list, tuple)) and len(b) == 4): return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0: return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def _bbox_contains(outer, inner, frac=0.8) -> bool:
    """True if >= `frac` of `inner`'s area lies inside `outer` (limb box swallowed
    by its partner — the side-view collapse where both boxes land on one limb)."""
    if not (outer and inner and len(outer) == 4 and len(inner) == 4):
        return False
    x1, y1 = max(outer[0], inner[0]), max(outer[1], inner[1])
    x2, y2 = min(outer[2], inner[2]), min(outer[3], inner[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ai = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return ai > 0 and inter / ai >= frac


def _resolve_limbs(merged, region_area):
    """Fix the side-view limb collapse: when a left/right pair's boxes overlap
    heavily (IoU>0.5 or one swallows the other), the model has put BOTH on the one
    visible limb. Decide which to keep — DensePose-authoritative when available:

      * DensePose saw exactly ONE of the pair -> keep it, occlude the other.
      * DensePose saw BOTH  -> keep both (they are genuinely both in view; the
        overlapping boxes are just sloppy, not a collapse).
      * DensePose saw NEITHER / no DensePose -> fall back to visibility, tie broken
        by keeping the LARGER box (more likely the real limb) not an arbitrary side.
    """
    dp = region_area or {}
    vis_score = {"visible": 2, "partial": 1, "occluded": 0}
    _iou = _sq_iou

    def _occlude(name):
        merged[name]["injury"] = P.NOT_ASSESSABLE
        merged[name]["visibility"] = "occluded"
        merged[name]["bbox"] = None

    def _area(b):
        return (b[2] - b[0]) * (b[3] - b[1]) if (b and len(b) == 4) else 0.0

    for R, L in [("Arm-Right", "Arm-Left"), ("Leg-Right", "Leg-Left")]:
        bR, bL = merged[R].get("bbox"), merged[L].get("bbox")
        if not (bR and bL):
            continue
        if not (_iou(bR, bL) > 0.5 or _bbox_contains(bR, bL) or _bbox_contains(bL, bR)):
            continue
        aR, aL = dp.get(R), dp.get(L)          # DensePose areas (None = not seen)
        if (aR is not None) != (aL is not None):        # DensePose saw exactly one
            _occlude(L if aR is not None else R)
        elif aR is not None and aL is not None:         # DensePose saw both -> keep both
            continue
        else:                                           # no DensePose signal -> visibility
            vR = vis_score.get(merged[R].get("visibility", "occluded"), 0)
            vL = vis_score.get(merged[L].get("visibility", "occluded"), 0)
            if vR != vL:
                _occlude(L if vR > vL else R)
            else:                                       # tie -> keep the larger box
                _occlude(L if _area(bR) >= _area(bL) else R)


def assess(client, image, args, region_area=None):
    """One image -> (raw {"regions":[...]} JSON string, injury_conf), task-aware.

    whole-body: a single call returns all 7 regions.
    per-region: 7 calls (one per region), reassembled into the SAME 7-region
        shape so aggregate()/summarize()/draw()/scoring are all unchanged. A
        region the model fails to return collapses to not_assessable/occluded,
        exactly as a missing region does in the whole-body output.

    injury_conf is {region: {class: prob}} — the model's per-class confidence at
    the injury step — when the backend can supply it (HF per-region), else None.
    Used by aggregate(confidence) to soft-vote and surfaced per frame in the output.

    region_area (DensePose per-region area for THIS frame, gallery path) makes the
    left/right limb resolution DensePose-authoritative — see _resolve_limbs.

    Costs 7x the server calls per frame — the price of matching the per-region
    training prompt. The model stops at EOS well under max_tokens, so each call
    is short.
    """
    if getattr(args, "task", "whole-body") != "per-region":
        return client.predict(image, args.max_new_tokens, args.temperature,
                              not args.no_force_json), None
    merged = {}
    injury_conf = {}
    want_conf = getattr(args, "class_conf", True) and hasattr(client, "predict_region_conf")
    for region in P.REGIONS:
        if want_conf:
            raw, conf = client.predict_region_conf(image, region, args.region_max_tokens,
                                                   args.temperature, not args.no_force_json)
            if conf:
                injury_conf[region] = conf
        else:
            raw = client.predict_region(image, region, args.region_max_tokens,
                                        args.temperature, not args.no_force_json)
        pr = R.parse_prediction(raw)
        if pr and region in pr:
            merged[region] = pr[region]
        else:
            merged[region] = {"region": region, "bbox": None,
                              "injury": P.NOT_ASSESSABLE, "visibility": "occluded"}

    _resolve_limbs(merged, region_area)

    return json.dumps({"regions": [merged[r] for r in P.REGIONS]}), (injury_conf or None)


# ---------------------------------------------------------------------------
# YOLO person box  (formulas copied from DUAL_VLM, see module docstring)
# ---------------------------------------------------------------------------

_KP_THR = 0.3


@dataclass
class PersonPose:
    kpts: np.ndarray            # [17,2] px
    scores: np.ndarray          # [17]
    bbox: Optional[list]        # [x1,y1,x2,y2] px — YOLO's person box
    has_pose: bool = True       # False when this came from the detector fallback


# How hard to discount an off-centre detection when choosing the focus casualty.
# Mirrors densepose_dataset.CENTER_WEIGHT so both box sources agree: 0 = pure
# biggest-box, 1 = a corner box loses its whole area-score (mid-frame keeps half).
CENTER_WEIGHT = 1.0


def _focus_box_idx(xyxy: np.ndarray, frame_hw) -> int:
    """Index of the focus casualty among detected person boxes: biggest bbox
    DISCOUNTED by how far its centre sits from the frame centre. A cast shadow or a
    side bystander can out-size the subject; weighting centrality demotes those
    toward the centred casualty while keeping size dominant.
    score = area * (1 - CENTER_WEIGHT * dist_norm),  dist_norm 0 (centre)..1 (corner).
    """
    h, w = frame_hw[0], frame_hw[1]
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
    corner = ((w / 2.0) ** 2 + (h / 2.0) ** 2) ** 0.5 or 1.0
    dist = np.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) / corner
    return int(np.argmax(areas * (1.0 - CENTER_WEIGHT * dist)))


class YoloePerson:
    """YOLOE (open-vocabulary) person detector. NO POSE MODEL — the default.

    Why this replaced YOLO11-pose: pose needs a roughly complete, upright
    silhouette and returns nothing on a prone casualty, a partial body, or an
    amputee — exactly the cases this model exists for. YOLOE is prompted with
    text and finds `person` from any body cue. Measured on a training crop it
    returned person at conf 0.93.

    THE BOX SOURCE CHANGES; THE CROP MATH DOES NOT. Training crops came from a
    person box (yolo11x-pose's detection head) padded 12% and finished at
    min_side 384. person_box()/finish_crop() below are untouched and still
    parity-tested. A YOLOE person box is the same kind of object but is not
    bit-identical, so crops shift slightly against the training distribution.
    That is a real risk, and the reason --detector pose still exists.

    REGION BOXES ARE NOT TAKEN FROM HERE. Probed on this data, YOLOE fires only
    for `person` (0.93) and `head` (0.12, but spatially near-exact vs the human
    GT box); `human arm`, `human leg` and `human torso` do not clear threshold
    at all, and no open-vocabulary detector knows the CASUALTY's left from
    right. So the 7 region boxes stay the model's job, learned through RFT —
    now against a GIoU reward that can actually bootstrap.
    """

    def __init__(self, weights: str = YOLOE_WEIGHTS, device: str = "cpu",
                 conf: float = 0.25, classes: Optional[List[str]] = None):
        from ultralytics import YOLOE
        self._model = YOLOE(weights)
        self.names = classes or ["person"]
        self._model.set_classes(self.names, self._model.get_text_pe(self.names))
        self.device = device
        self.conf = conf
        self.n_hit = self.n_miss = 0

    def infer(self, frame_rgb: np.ndarray) -> Optional[PersonPose]:
        res = self._model.predict(frame_rgb[:, :, ::-1], conf=self.conf,
                                  device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            self.n_miss += 1
            return None
        xyxy = res.boxes.xyxy.cpu().numpy().astype(float)
        # biggest AND roughly centred == the casualty: a prone casualty fills more
        # frame than passing medics, but a cast shadow / side bystander can out-size
        # it, so discount area by distance-from-centre rather than pure argmax(area).
        self.n_hit += 1
        return PersonPose(np.zeros((17, 2)), np.zeros(17),
                          xyxy[_focus_box_idx(xyxy, frame_rgb.shape[:2])].tolist(),
                          has_pose=False)


class YoloPerson:
    """Legacy YOLO11-pose + detector fallback, behind --detector pose.

    This is what BUILT the training crops, so it is the reference when matching
    that distribution exactly matters. No longer the default: see YoloePerson.
    """

    def __init__(self, weights: str = YOLO_POSE_WEIGHTS, device: str = "cpu",
                 det_weights: str = YOLO_DET_WEIGHTS, det_conf: float = 0.25):
        from ultralytics import YOLO
        self._pose = YOLO(weights)
        self.device = device
        self.det_conf = det_conf
        self._det = None
        self._det_weights = det_weights
        self.n_hit = self.n_miss = 0

    def infer(self, frame_rgb: np.ndarray) -> Optional[PersonPose]:
        res = self._pose(frame_rgb[:, :, ::-1], verbose=False, device=self.device)[0]
        if res.keypoints is not None and res.keypoints.data.shape[0] > 0:
            data = res.keypoints.data.cpu().numpy()      # [N,17,3]
            # highest mean keypoint confidence == the casualty, same rule as training
            idx = int(np.argmax(data[:, :, 2].mean(axis=1)))
            kp = data[idx]
            bbox = None
            if res.boxes is not None and len(res.boxes) > idx:
                bbox = res.boxes.xyxy.cpu().numpy()[idx].tolist()
            if bbox is not None or (kp[:, 2] > _KP_THR).sum() >= 2:
                self.n_hit += 1
                return PersonPose(kp[:, :2], kp[:, 2], bbox, has_pose=True)
        return self._detect_only(frame_rgb)

    def _detect_only(self, frame_rgb: np.ndarray) -> Optional[PersonPose]:
        from ultralytics import YOLO
        if self._det is None:
            self._det = YOLO(self._det_weights)
        res = self._det(frame_rgb[:, :, ::-1], classes=[0], conf=self.det_conf,
                        verbose=False, device=self.device)[0]
        if res.boxes is None or len(res.boxes) == 0:
            self.n_miss += 1
            return None
        xyxy = res.boxes.xyxy.cpu().numpy().astype(float)
        self.n_hit += 1
        return PersonPose(np.zeros((17, 2)), np.zeros(17),
                          xyxy[_focus_box_idx(xyxy, frame_rgb.shape[:2])].tolist(),
                          has_pose=False)


def make_detector(args):
    if args.detector == "yoloe":
        return YoloePerson(args.yoloe_weights, device=args.yolo_device,
                           conf=args.person_conf)
    return YoloPerson(args.yolo_weights, device=args.yolo_device,
                      det_weights=args.yolo_det_weights, det_conf=args.person_conf)


def person_box(frame_rgb: np.ndarray, pose: PersonPose,
               pad_frac: float = PERSON_PAD_FRAC) -> Optional[tuple]:
    """extract_distill_frames._person_box, verbatim."""
    h, w = frame_rgb.shape[:2]
    if pose.bbox and len(pose.bbox) == 4:
        x1, y1, x2, y2 = pose.bbox
    else:
        vis = pose.kpts[pose.scores > _KP_THR]
        if len(vis) < 2:
            return None
        x1, y1 = vis[:, 0].min(), vis[:, 1].min()
        x2, y2 = vis[:, 0].max(), vis[:, 1].max()
    pw, ph = (x2 - x1), (y2 - y1)
    return (max(0.0, x1 - pw * pad_frac), max(0.0, y1 - ph * pad_frac),
            min(float(w), x2 + pw * pad_frac), min(float(h), y2 + ph * pad_frac))


def finish_crop(frame_rgb: np.ndarray, box, min_side: int = CROP_MIN_SIDE,
                max_upscale: float = CROP_MAX_UPSCALE):
    """zs_pose.PoseProvider._finish, verbatim."""
    from PIL import Image
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = Image.fromarray(frame_rgb).crop((x1, y1, x2, y2))
    if crop.width < 2 or crop.height < 2:
        return None
    m = min(crop.size)
    if 0 < m < min_side:
        s = min(min_side / float(m), max_upscale)
        if s > 1.01:
            crop = crop.resize((int(crop.width * s), int(crop.height * s)), Image.LANCZOS)
    return crop


# ---------------------------------------------------------------------------
# frame extraction (port of DUAL_VLM/video_to_cropped.VideoFrameExtractor,
# minus the InternVL tiling this model does not use)
# ---------------------------------------------------------------------------

@dataclass
class Frame:
    rgb: np.ndarray
    index: int
    timestamp_s: float


def _thumb(gray_src, is_rgb: bool):
    import cv2
    g = cv2.cvtColor(gray_src, cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (160, 90))


def _too_similar(prev, cur, threshold: float) -> bool:
    """True if `cur` is a near-duplicate of `prev`. See DEDUP_THRESHOLD."""
    import cv2
    if prev is None:
        return False
    return float(cv2.matchTemplate(prev, cur, cv2.TM_CCOEFF_NORMED)[0][0]) > threshold


def stream_frames(source: str, sample_fps: float, max_frames: Optional[int],
                  dedup: float = DEDUP_THRESHOLD) -> Iterator[Frame]:
    import cv2
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise IOError(f"cannot open video: {source}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n == 0:
        # cv2 opens the container but decodes nothing (seen on NTFS mounts)
        cap.release()
        print(f"  cv2 reports 0 frames — falling back to imageio for {source}")
        yield from _stream_imageio(source, sample_fps, max_frames, dedup)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / sample_fps)))
    idx = yielded = skipped = 0
    prev = None
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                small = _thumb(bgr, is_rgb=False)
                if _too_similar(prev, small, dedup):
                    skipped += 1
                    idx += 1
                    continue
                prev = small
                yield Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx, idx / fps)
                yielded += 1
                if max_frames and yielded >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()
        print(f"  frames: {yielded} kept, {skipped} near-duplicates skipped")


def _stream_imageio(source: str, sample_fps: float, max_frames: Optional[int],
                    dedup: float = DEDUP_THRESHOLD) -> Iterator[Frame]:
    import imageio
    reader = imageio.get_reader(source, format="ffmpeg")
    fps = float(reader.get_meta_data().get("fps", 30.0))
    stride = max(1, int(round(fps / sample_fps)))
    idx = yielded = 0
    prev = None
    try:
        for rgb in reader:
            if idx % stride == 0:
                small = _thumb(rgb, is_rgb=True)
                if _too_similar(prev, small, dedup):
                    idx += 1
                    continue
                prev = small
                yield Frame(rgb, idx, idx / fps)
                yielded += 1
                if max_frames and yielded >= max_frames:
                    break
            idx += 1
    finally:
        reader.close()


def sharpness(rgb: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def _orientation(regions) -> str:
    """Coarse view tag from which DensePose regions are visible — the same rule as
    select_coverage_frames.py, so 'angle' means the same thing at label- and
    inference-time. front/back from the torso face, -L/-R from the dominant limb side."""
    front = "Torso-Front" in regions
    back = "Torso-Back" in regions
    left = ("Arm-Left" in regions) + ("Leg-Left" in regions)
    right = ("Arm-Right" in regions) + ("Leg-Right" in regions)
    base = "front" if (front and not back) else "back" if (back and not front) else "mixed"
    if left - right >= 2:
        base += "-L"
    elif right - left >= 2:
        base += "-R"
    return base


def _region_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _azimuth(boxes):
    """Continuous camera azimuth (radians, -pi..pi) from DensePose region areas.

    A FINER angle than the front/back/mixed tag. Two axes:
      fb = (front - back)/(front + back)   +1 = torso-front to camera, -1 = back
      lr = (right - left)/(right + left)   which body side dominates the view
    az = atan2(lr, fb): ~0 front, ~±pi/2 a profile, ~±pi back. Distance between two
    azimuths is a real 'how different are these viewpoints' measure, so novelty can
    reward genuinely new angles even when the coarse tag says 'mixed' for both.
    """
    import math
    a = lambda k: _region_area(boxes[k]) if k in boxes else 0.0
    front, back = a("Torso-Front"), a("Torso-Back")
    L = a("Arm-Left") + a("Leg-Left")
    R = a("Arm-Right") + a("Leg-Right")
    fb = (front - back) / (front + back + 1e-6)
    lr = (R - L) / (R + L + 1e-6)
    return math.atan2(lr, fb)


def _angdiff(a, b):
    import math
    d = abs(a - b) % (2 * math.pi)
    return d if d <= math.pi else 2 * math.pi - d


def _az_sector(az, n=8):
    import math
    return int(((az + math.pi) / (2 * math.pi)) * n) % n


def _gallery_thumb(crop):
    """Small grayscale thumbnail for near-duplicate comparison (aspect-normalized)."""
    import cv2
    g = cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)


def _sim(a, b):
    import cv2
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])


def coverage_gallery(cands, target, cap, dp, model, args):
    """Pick a diverse GALLERY of up to `target` frames — ANGLE-FIRST, DEDUPED, SHARP.

    The camera orbits the (static) casualty, so we spread picks across the clip and
    across viewpoints, while refusing blurry or near-duplicate frames:

      1. DensePose every person-frame -> visible-region SET, coarse orientation tag,
         finer region 'signature', and a CONTINUOUS azimuth (_azimuth).
      2. LAPLACIAN BLUR GATE: drop frames whose crop sharpness is below
         max(--min-sharpness, --blur-rel * median) so blurry frames never enter.
      3. Temporal stratification: split the timeline into `target` buckets, take one
         frame per bucket -> spread THROUGHOUT the video.
      4. NOVELTY within a bucket: a new orientation bin / region-signature is worth
         `--angle-weight`, and being far in AZIMUTH from every chosen frame adds up
         to `--angle-weight` more; region coverage (up to `cap`) is a 0.25 nudge.
      5. NEAR-DUPLICATE REJECT: a candidate whose crop correlates > --gallery-dedup
         with any already-chosen crop is skipped. If only duplicates remain, the
         gallery is returned SHORT rather than padded with repeats.

    Falls back to sharpest-N if DensePose sees no regions. cands: [(fr, box, crop)].
    Returns a time-ordered subset of the same tuples.
    """
    import collections
    predictor, extractor = model

    # --- CONSENSUS FOCUS LOCK (ported from select_coverage_frames.py) ------------
    # Per-frame _focus_box_idx anchors to the FRAME centre, so an off-centre casualty
    # can lose a frame to a centred medic/bystander. The clip-wide MEDIAN person-box
    # centre is a far stronger anchor (the static casualty dominates the camera orbit):
    # drop candidate frames whose focus box sits > --focus-tol * frame-diagonal from
    # that consensus, before any DensePose runs. --focus-tol 0 disables; --focus cx,cy
    # (normalised) overrides the consensus with an explicit point.
    ft = getattr(args, "focus_tol", 0.0)
    if ft and len(cands) > 2:
        cens = [((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
                for (_fr, box, _crop) in cands]
        H, W = cands[0][0].rgb.shape[:2]
        diag = (W * W + H * H) ** 0.5 or 1.0
        if getattr(args, "focus", None):
            fx, fy = (float(v) for v in args.focus.split(","))
            cx, cy = fx * W, fy * H
        else:                                     # consensus = median centre
            cx = float(np.median([c[0] for c in cens]))
            cy = float(np.median([c[1] for c in cens]))
        keep = [i for i, (px, py) in enumerate(cens)
                if ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5 <= ft * diag]
        n_focus = len(cands) - len(keep)
        if keep and n_focus:                      # never drop EVERY frame
            cands = [cands[i] for i in keep]
            print(f"  focus-lock: dropped {n_focus}/{len(cens)} off-centre frames "
                  f"(consensus {cx / W:.2f},{cy / H:.2f}, tol {ft})")

    info, sharp, thumb, area = {}, {}, {}, {}
    n_shadow = 0
    for i, (fr, box, crop) in enumerate(cands):
        sharp[i] = sharpness(np.asarray(crop.convert("RGB")))      # blur of the CROP the model sees
        boxes, pbox = dp.region_boxes(predictor, extractor, fr.rgb[:, :, ::-1],  # RGB->BGR for detectron2
                                      args.cov_min_area, args.cov_min_ratio, args.cov_pad, args.cov_conf)
        rs = set(boxes.keys())
        # SHADOW / off-body GATE: `pbox` is the body DensePose actually confirmed in
        # this frame (real skin surface). The YOLOE crop box picks the LARGEST person
        # detection, which on low-sun clips can be a medic's cast shadow — a human
        # silhouette DensePose cannot fire on. If the crop box does not overlap the
        # confirmed body, the crop is on a shadow / the wrong subject: drop the frame.
        if rs and getattr(args, "shadow_gate", True) and pbox is not None:
            if _sq_iou(box, pbox) < args.shadow_iou and not _bbox_contains(box, pbox, args.shadow_contain):
                n_shadow += 1
                continue
        if rs:
            # how much of the person box each region occupies in THIS frame -> a
            # per-(frame,region) 'representation' score for confidence weighting later
            parea = _region_area(pbox) if pbox else 0.0
            area[i] = {r: round(_region_area(b) / parea, 4) if parea > 0 else 0.0
                       for r, b in boxes.items()}
            info[i] = (rs, _orientation(rs), frozenset(rs), _azimuth(boxes))

    if not info:                                  # DensePose blind on this clip -> sharpest-N
        order = sorted(range(len(cands)), key=lambda i: -sharp[i])[:target]
        return [(cands[i][0], cands[i][1], cands[i][2], {})
                for i in sorted(order, key=lambda i: cands[i][0].index)]

    # --- Laplacian blur gate (keep only if it leaves something) ---
    eligible = list(info.keys())
    vals = sorted(sharp[i] for i in eligible)
    med = vals[len(vals) // 2]
    floor = max(args.min_sharpness, args.blur_rel * med)
    gated = [i for i in eligible if sharp[i] >= floor]
    if gated:
        eligible = gated
    for i in eligible:
        thumb[i] = _gallery_thumb(cands[i][2])

    aw = args.angle_weight
    count = collections.Counter()
    seen_ori, seen_sig = set(), set()
    chosen = []

    def novelty(i):
        rs, ori, sig, az = info[i]
        g = 0.0
        if ori not in seen_ori:
            g += aw
        if sig not in seen_sig:
            g += aw * 0.5
        if chosen:                                # far from EVERY chosen azimuth = new angle
            import math
            g += aw * (min(_angdiff(az, info[c][3]) for c in chosen) / math.pi)
        else:
            g += aw
        for r in rs:
            if count[r] < cap:
                g += 0.25
        return g

    def is_dup(i):
        return any(_sim(thumb[i], thumb[c]) > args.gallery_dedup for c in chosen)

    def take(i):
        rs, ori, sig, az = info[i]
        for r in rs:
            count[r] += 1
        seen_ori.add(ori)
        seen_sig.add(sig)
        chosen.append(i)

    idxs = sorted(eligible, key=lambda i: cands[i][0].index)
    # 1) one frame per equal-width time bucket (skip if only duplicates in a bucket)
    if target and len(idxs) > target:
        n = len(idxs)
        for b in range(target):
            bucket = [i for i in idxs[round(b * n / target):round((b + 1) * n / target)]
                      if not is_dup(i)]
            if bucket:
                take(max(bucket, key=lambda i: (novelty(i), sharp[i])))
    else:
        for i in idxs:
            if not is_dup(i):
                take(i)

    # 2) top up shortfall by novelty then spread — but STOP if only duplicates remain
    pool = [i for i in idxs if i not in set(chosen)]
    while len(chosen) < target:
        cand = [i for i in pool if not is_dup(i)]
        if not cand:
            break
        best = max(cand, key=lambda i: (
            novelty(i),
            min((abs(cands[i][0].index - cands[c][0].index) for c in chosen), default=10**9),
            sharp[i]))
        take(best)
        pool.remove(best)

    # 3) GUARANTEED PER-REGION COVERAGE (stage-1 fix): the angle-first objective
    #    above optimises viewpoint diversity, so a region that IS visible somewhere
    #    in the clip can end up in no selected frame — arms and the back are the
    #    usual casualties — which silently drops any injury on that region. For
    #    each region DensePose saw but that no chosen frame covers, pull in the one
    #    best frame for it: where the region occupies the most of the body, tie-
    #    broken by sharpness. This can grow the gallery past `target`. A region
    #    never visible anywhere in the clip has no candidate and stays (correctly)
    #    uncovered. --no-guarantee-regions restores the pure angle-first behaviour.
    if getattr(args, "guarantee_regions", True):
        chosen_set = set(chosen)
        n_forced = 0
        for r in P.REGIONS:
            if count[r] > 0:
                continue
            cand = [i for i in eligible
                    if i not in chosen_set and r in info[i][0]]
            if not cand:
                continue
            best = max(cand, key=lambda i: (area.get(i, {}).get(r, 0.0), sharp[i]))
            take(best)
            chosen_set.add(best)
            n_forced += 1
        if n_forced:
            print(f"  region-coverage: forced {n_forced} extra frame(s) to cover "
                  f"otherwise-missed regions")

    n_az = len({_az_sector(info[c][3]) for c in chosen})
    missing = [r for r in P.REGIONS if count[r] == 0]
    print(f"  gallery: {len(chosen)}/{target} frames, {n_az} azimuth-sectors, "
          f"{len(seen_sig)} distinct views, angle-bins {sorted(seen_ori)}"
          + (f", shadow/off-body frames dropped={n_shadow}" if n_shadow else "")
          + (f", regions never covered={missing}" if missing else ", all regions covered"))
    return [(cands[i][0], cands[i][1], cands[i][2], area.get(i, {}))
            for i in sorted(chosen, key=lambda i: cands[i][0].index)]


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------

_COLORS = {
    "None": (80, 200, 120), "Open": (230, 60, 60), "Closed": (240, 170, 40),
    "Burn": (240, 100, 30), "Amputation": (200, 40, 200), "not_assessable": (130, 130, 130),
}


def draw(image, pred: dict, save_path: str, label: str = "full"):
    """Render predicted region boxes. label='full' -> 'Region Injury/vis' (the
    --draw overlay); label='name' -> region name only (the pred_bbox export)."""
    from PIL import ImageDraw, ImageFont
    img = image.convert("RGB").copy()
    W, H = img.size
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for name, rg in (pred or {}).items():
        b = rg.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        x1, y1, x2, y2 = b[0] * W, b[1] * H, b[2] * W, b[3] * H
        col = _COLORS.get(rg.get("injury", "None"), (255, 255, 255))
        d.rectangle([x1, y1, x2, y2], outline=col, width=3)
        text = name if label == "name" else \
            f"{name} {rg.get('injury','?')}/{rg.get('visibility','?')[:3]}"
        d.text((x1 + 2, max(0, y1 - 11)), text, fill=col, font=font)
    img.save(save_path)


# ---------------------------------------------------------------------------
# prediction plumbing
# ---------------------------------------------------------------------------

def to_frame_px(bbox, crop_box, crop_size) -> Optional[list]:
    """Crop-normalized [0,1] box -> pixel box in the ORIGINAL frame.

    The crop may have been upscaled by _finish, so go through the crop's own
    pixel size and then back out via the un-upscaled crop_box, or the offsets
    land in the wrong place for any frame where min_side kicked in.
    """
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return None
    cx1, cy1, cx2, cy2 = crop_box
    cw, ch = (cx2 - cx1), (cy2 - cy1)
    return [round(cx1 + bbox[0] * cw, 1), round(cy1 + bbox[1] * ch, 1),
            round(cx1 + bbox[2] * cw, 1), round(cy1 + bbox[3] * ch, 1)]


# A frame only votes on a region it could actually see. Straight from the
# prompt's own definitions (prompts.VISIBILITY_DEFS): `occluded` is "hidden ...
# and CANNOT BE ASSESSED", so it gets no vote; `visible` and `partial` are both
# assessable and count EQUALLY.
#
# Partial deliberately carries FULL weight. "Partial" means part of the region
# is in view — and if the model reported an injury, it saw that injury in the
# part that WAS in view. A wound you can see is a wound you can see; the hidden
# remainder does not make the observation weaker. Down-weighting partial would
# discount exactly the frames where a limb is half out of shot but the injury
# on it is perfectly clear.
ASSESSABLE_VIS = {"visible", "partial"}

# THE ONE ASYMMETRY. On a `partial` view the two directions are not equally
# informative:
#   * a POSITIVE finding (Open/Closed/Burn/Amputation) is proof — the model saw
#     that wound in the part that was in view. Full weight.
#   * `None` is only "no injury in the part I could see". The wound may be in
#     the hidden remainder, so it is weaker evidence of absence. Discounted.
# Absence of evidence is not evidence of absence — but it is not nothing
# either, so partial-None still votes rather than being thrown away: a region
# seen only in partial views, all reporting None, still returns None.
PARTIAL_NONE_WEIGHT = 0.5

# DensePose presence gate (SOFT). When DensePose RAN for a frame but did not detect
# region X there, the model's claim about X is unreliable — measured, ~25% of positive
# calls are on regions DensePose never saw (bbox bleed / side-view limb collapse: the
# model boxes both limbs onto the one visible limb). Such a reading keeps only this
# fraction of its confidence weight, so it can no longer carry the verdict, without a
# hard drop that a DensePose false-negative would turn into a missed injury. Only
# applies on the gallery/DensePose path; the live path (no region_area) is unaffected.
DP_ABSENT_WEIGHT = 0.15


def vote_weight(injury: str, visibility: str) -> float:
    """How much one frame's reading counts toward a region's verdict."""
    if visibility not in ASSESSABLE_VIS:
        return 0.0                       # "cannot be assessed" — no vote
    if visibility == "partial" and injury == "None":
        return PARTIAL_NONE_WEIGHT
    return 1.0


def _bbox_area_frac(bbox) -> float:
    """Area of a crop-normalized [x1,y1,x2,y2] box, in [0,1]. Fallback 'representation'
    signal when DensePose area isn't available (live path / old manifests)."""
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return 0.0
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def fmt_injury_conf(injury_conf, top=2, eps=0.02) -> str:
    """Compact one-line per-frame per-class confidence, region by region.

    e.g.  'LegR=Amp.88,None.11  TorsoF=Burn.62,None.30'  — top classes per region,
    dropping classes below `eps` so the line stays readable."""
    parts = []
    for region in P.REGIONS:
        dist = injury_conf.get(region)
        if not dist:
            continue
        ranked = [(c, p) for c, p in sorted(dist.items(), key=lambda kv: -kv[1]) if p >= eps][:top]
        if not ranked:
            continue
        abbr = REGION_ABBR.get(region, region)
        parts.append(abbr + "=" + ",".join(f"{c[:3]}{p:.2f}" for c, p in ranked))
    return "  ".join(parts)


def confidence_tally(readings):
    """Confidence-weighted vote for one region across frames.

    readings: [(injury, visibility, prominence, class_dist)] for the frames that
    COULD assess this region. Each frame contributes a per-class weight:

        frame_weight = vis_w * (0.5 + 0.5 * prominence_norm)

    - vis_w: a fully-visible reading counts more than a partial one (1.0 vs 0.6).
    - prominence: how large the region is IN THAT FRAME (DensePose area fraction, or
      the model's bbox area as fallback), normalized so the frame that sees the
      region best scores 1.0 and poorly-framed views scale down toward 0.5.

    SOFT VOTE when the model's per-class distribution (`class_dist`, from
    HFClient.predict_region_conf) is available: the frame adds
    frame_weight * P(class) to EVERY class, so a frame that is 100% sure of Burn
    outvotes one that is split 60/40 — the model's own confidence, not just a hard
    label, drives the verdict. Without a distribution (GGUF / old runs) it falls
    back to the hard vote (all weight on the single predicted label). A `None` from
    a partial view stays discounted (absence of evidence).

    Highest SUMMED confidence wins. Returns (winner, {label: summed_confidence})."""
    maxprom = max((p for _, _, p, _, _ in readings), default=0.0)
    tally: dict = collections.defaultdict(float)
    for injury, vis, prom, dist, dp_absent in readings:
        vis_w = 1.0 if vis == "visible" else 0.6
        promn = (prom / maxprom) if maxprom > 0 else 1.0
        fw = vis_w * (0.5 + 0.5 * promn)
        if dp_absent:              # DensePose ran but didn't see this region -> unreliable
            fw *= DP_ABSENT_WEIGHT
        if dist:                                   # SOFT vote over the 5 classes
            for c, p in dist.items():
                w = fw * PARTIAL_NONE_WEIGHT if (c == "None" and vis == "partial") else fw
                tally[c] += w * p
        else:                                      # HARD vote (no model distribution)
            w = fw * PARTIAL_NONE_WEIGHT if (injury == "None" and vis == "partial") else fw
            tally[injury] += w
    if not tally:
        return None, {}
    top = max(tally.values())
    winner = max((lab for lab, v in tally.items() if abs(v - top) < 1e-9),
                 key=lambda lab: SEVERITY.index(lab))          # tie -> more severe
    return winner, dict(tally)


def aggregate(per_frame: List[dict], mode: str = "plurality",
              none_weight: float = 1.0, min_injury_frames: int = 1) -> dict:
    """Collapse a video's frames to one per-region verdict.

    none_weight / min_injury_frames (plurality only; defaults = unchanged behaviour):
    a "None" reading counts none_weight of an injury reading (<1 = an injury seen from
    only some angles is not outvoted by the frames that did not see it), and an injury
    needs >= min_injury_frames frames to be eligible to win (one stray frame can't flag).

    THE MOST-DEDUCED LABEL WINS, COUNTING ONLY FRAMES THAT COULD SEE THE REGION.

    A frame votes on a region only if it reported that region as `visible` or
    `partial`; `occluded` means "cannot be assessed" and casts no vote. Visible
    and partial count EQUALLY (see ASSESSABLE_VIS). A leg out of shot in 6 of 8
    frames is decided by the 2 frames that saw it, not diluted by 6 that could
    not. If NO frame could see the region, the verdict is not_assessable — which
    is what that label is for: absence of evidence, not evidence of absence.

    SEVERITY IS ONLY A TIE-BREAK, as DUAL_VLM/zs_common.py defines it ("used
    only for tie-breaks during aggregation ... so we never silently downgrade").
    Worst-injury-wins is available via --severity-wins, but it is off by default
    because it lets ONE frame overrule every other: a single hallucinated Burn
    among seven Opens would take the verdict. Reading a region across 8 frames
    is evidence; the point of 8 frames is to use it.

    A frame that reports an INJURY on a region it called `occluded` is
    self-contradictory — it claims to have seen what it just said was hidden.
    Those are excluded from the vote and counted in `n_contradictory`, because
    the count is a direct hallucination signal worth watching.
    """
    out = {}
    for name in P.REGIONS:
        # keep each reading paired with THIS frame's DensePose representation of the
        # region (fraction of the person box it fills) for confidence weighting
        pairs = [(f["regions"][name], (f.get("region_area") or {}).get(name),
                  (f.get("injury_conf") or {}).get(name), bool(f.get("region_area")))
                 for f in per_frame if f.get("regions") and name in f["regions"]]
        seen = [r for r, _, _, _ in pairs]
        has_model_conf = any(mc for _, _, mc, _ in pairs)

        votes: collections.Counter = collections.Counter()   # label -> frames
        tally: dict = collections.defaultdict(float)         # label -> weight
        readings = []                        # (injury, vis, prominence, class_dist, dp_absent)
        n_occluded = n_contradictory = n_dp_absent = 0
        for r, darea, mconf, dp_ran in pairs:
            scored = r.get("injury") in SEVERITY
            if r.get("visibility") not in ASSESSABLE_VIS:
                n_occluded += 1
                if scored:
                    n_contradictory += 1
                continue
            if not scored:            # saw it but declined to judge
                continue
            # DensePose ran this frame but did not see this region -> phantom/bleed
            dp_absent = dp_ran and darea is None
            if dp_absent:
                n_dp_absent += 1
            votes[r["injury"]] += 1
            tally[r["injury"]] += vote_weight(r["injury"], r.get("visibility")) * (
                none_weight if r["injury"] == "None" else 1.0)
            # prominence: DensePose area if seen; on a DP frame that didn't see it, 0
            # (the soft gate de-weights it); only the no-DP live path uses model bbox area
            prom = (darea if darea is not None
                    else (0.0 if dp_ran else _bbox_area_frac(r.get("bbox"))))
            readings.append((r["injury"], r.get("visibility"), prom, mconf, dp_absent))

        if not votes:
            out[name] = {"injury": P.NOT_ASSESSABLE, "visibility": "occluded",
                         "n_frames": len(seen), "n_assessable": 0,
                         "n_occluded": n_occluded,
                         "n_contradictory": n_contradictory,
                         "votes": {}, "basis": "no frame could assess this region"}
            continue

        conf = None
        if mode == "confidence":
            winner, conf = confidence_tally(readings)
            basis = ("highest summed confidence (model prob x representation x visibility)"
                     if has_model_conf else
                     "highest summed confidence (representation x visibility)")
        elif mode == "severity":
            winner = max(votes, key=lambda lab: SEVERITY.index(lab))
            basis = "most severe (--severity-wins)"
        else:
            # an injury seen in fewer than min_injury_frames frames can't win
            elig = {lab: v for lab, v in tally.items()
                    if lab == "None" or votes[lab] >= min_injury_frames}
            if not elig:
                elig = {"None": 0.0}
            top = max(elig.values())
            tied = [lab for lab, v in elig.items() if v == top]
            # tie -> the more severe label, so a split never silently downgrades
            winner = max(tied, key=lambda lab: SEVERITY.index(lab))
            basis = "plurality over frames that could see it" + (
                " (tie broken by severity)" if len(tied) > 1 else "") + (
                f" (None x{none_weight:g})" if none_weight != 1.0 else "") + (
                f" (injury needs >={min_injury_frames} frames)" if min_injury_frames > 1 else "")
        # prefer a fully-visible frame's visibility label for the winner, but
        # fall back to a partial one — partial still counted toward the verdict
        vis = next((r.get("visibility") for r in seen
                    if r.get("injury") == winner and r.get("visibility") == "visible"),
                   next((r.get("visibility") for r in seen
                         if r.get("injury") == winner
                         and r.get("visibility") in ASSESSABLE_VIS), None))
        rec = {"injury": winner, "visibility": vis,
               "n_frames": len(seen), "n_assessable": sum(votes.values()),
               "n_occluded": n_occluded, "n_contradictory": n_contradictory,
               "n_dp_absent": n_dp_absent,   # votes DensePose didn't corroborate (soft-gated)
               "votes": dict(votes.most_common()), "basis": basis}
        if conf:
            rec["confidence"] = {k: round(v, 2) for k, v in
                                 sorted(conf.items(), key=lambda kv: -kv[1])}
        # only carry the weighted tally when discounting actually changed it,
        # so the common case stays one number per label instead of two
        if any(abs(tally[k] - votes[k]) > 1e-9 for k in votes):
            rec["weighted"] = {k: round(v, 2) for k, v in
                               sorted(tally.items(), key=lambda kv: -kv[1])}
        out[name] = rec
    return out


# ---------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------

class Tee:
    """Mirror everything printed into a report file.

    The run log IS the evaluation artifact — per-frame verdicts, the per-video
    aggregate, the pred-vs-gt lines and the final scoring table only exist in
    stdout otherwise, and a terminal scrollback is not something you can diff
    two weeks later. Wrapping stdout catches all of it without threading a
    logger through every call site.
    """

    def __init__(self, stream, path: str):
        self.stream = stream
        self.file = open(path, "w")
        self.path = path

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def reported_injury(injury: str, strict_na: bool = False) -> str:
    """The label as it appears in the FINAL OUTPUT (console, CSV, scoring).

    not_assessable is reported as None by default: the GT vocabulary has no code
    for "could not assess", so downstream tooling needs the 5-class answer.
    The raw not_assessable survives untouched in video_predictions.jsonl, and
    the aggregate still carries n_assessable/n_frames, so the substitution is
    always recoverable — but be clear about what it costs: a region the model
    never assessed is now indistinguishable from one it assessed as uninjured,
    which turns misses into apparent correct answers wherever GT says none.
    --strict-na keeps them separate.
    """
    if injury == P.NOT_ASSESSABLE and not strict_na:
        return "None"
    return injury


def _norm_id(raw: str) -> str:
    s = (raw or "").strip().strip('"').strip()
    return s.replace(",mp4", ".mp4").replace(",MP4", ".MP4")


# The id column and the region columns come in two flavours we have seen:
#   phase-3 CSV   : video_id,    trauma_head, trauma_torso_front, ...
#   workshop gate : casualty_id, head,        torso_front,        ...
# Same value encoding (0=amp 1=open 2=closed 3=burn 4=none), only the column
# NAMES differ. load_gt/gt_code accept both so a workshop CSV needs no editing.
_ID_FIELDS = ("video_id", "casualty_id", "id")


def load_gt(csv_path: str) -> dict:
    """Keyed by normalized id AND its stem, so filename-style and stem-style
    ground truths both match a video. The id column is video_id, else
    casualty_id/id, else the first column."""
    gt: dict = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        id_field = next((c for c in _ID_FIELDS if c in fields),
                        fields[0] if fields else None)
        if id_field is None:
            print(f"!! {csv_path} has no header/columns — no GT loaded")
            return gt
        if id_field != "video_id":
            print(f"   GT id column: '{id_field}' (not 'video_id')")
        for row in reader:
            vid = _norm_id(row.get(id_field, ""))
            if not vid:
                continue
            gt[vid] = row
            gt[Path(vid).stem] = row
    print(f"loaded GT for {len({id(v) for v in gt.values()})} videos from {csv_path}")
    return gt


def gt_code(gt_row: Optional[dict], region: str) -> Optional[int]:
    """Injury code for a region, tolerant of the trauma_<x> vs bare <x> column
    naming. Tries the canonical 'trauma_<x>' column first, then bare '<x>'."""
    if not gt_row:
        return None
    col = REGION_TO_GT_COL[region]                       # e.g. "trauma_head"
    bare = col[len("trauma_"):] if col.startswith("trauma_") else col
    for c in (col, bare):
        if c in gt_row:
            try:
                return int(gt_row[c])
            except (TypeError, ValueError):
                return None
    return None


def fmt_pred_vs_gt(agg: dict, gt_row: Optional[dict], strict_na: bool = False) -> str:
    """Compact per-region 'prediction vs ground truth', shown live.
    Codes 0=amp 1=open 2=closed 3=burn 4=none ('na' only under --strict-na).
    Regions that are none in BOTH are omitted to keep the line readable."""
    parts = []
    for r in P.REGIONS:
        p = INJURY_TO_CODE.get(reported_injury(agg[r]["injury"], strict_na))
        g = gt_code(gt_row, r)
        if p == 4 and (g is None or g == 4):
            continue
        short = REGION_TO_GT_COL[r].replace("trauma_", "")
        ps = "na" if p is None else str(p)
        if g is None:
            parts.append(f"{short}=P{ps}")
        else:
            mark = "OK" if (p is not None and p == g) else "XX"
            parts.append(f"{short} P{ps}/G{g}{mark}")
    if not parts:
        return "all none (pred==gt)" if gt_row is not None else "no injuries"
    return "  ".join(parts)


def write_predictions_csv(results: List[dict], path: str, strict_na: bool = False) -> None:
    """GT-shaped CSV so predictions drop straight into the same tooling.

    not_assessable has no GT code and is written as 4 (none). The count is
    reported so the substitution never happens silently.
    """
    cols = ["video_id"] + [REGION_TO_GT_COL[r] for r in P.REGIONS]
    n_na = 0
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for res in results:
            row = {"video_id": res["video_id"]}
            for r in P.REGIONS:
                inj = (res["aggregate"] or {}).get(r, {}).get("injury", P.NOT_ASSESSABLE)
                if inj == P.NOT_ASSESSABLE:
                    n_na += 1
                row[REGION_TO_GT_COL[r]] = INJURY_TO_CODE.get(
                    reported_injury(inj, strict_na), 4)
            w.writerow(row)
    print(f"wrote {path}" + (f"  ({n_na} not_assessable cells written as 4/none)" if n_na else ""))


LATERAL_PAIRS = [("Arm-Right", "Arm-Left"), ("Leg-Right", "Leg-Left")]
NON_LATERAL = ["Head", "Torso-Front", "Torso-Back"]


def _cells(results: List[dict], gt: dict, strict_na: bool):
    """Yield (video_id, region, true_code, pred_code_or_None) for scorable cells."""
    for res in results:
        g = gt.get(res["video_id"]) or gt.get(Path(res["video_id"]).stem)
        if not g or not res["aggregate"]:
            continue
        for r in P.REGIONS:
            true = gt_code(g, r)
            if true is None:
                continue
            pred = INJURY_TO_CODE.get(
                reported_injury(res["aggregate"][r]["injury"], strict_na))
            yield res["video_id"], r, true, pred


def per_region_report(results: List[dict], gt: dict, strict_na: bool = False) -> None:
    stats = collections.defaultdict(lambda: [0, 0])       # region -> [correct, total]
    for _, r, true, pred in _cells(results, gt, strict_na):
        stats[r][1] += 1
        stats[r][0] += int(pred is not None and pred == true)
    if not stats:
        return
    print("\n  per-region accuracy")
    for r in P.REGIONS:
        c, n = stats[r]
        if n:
            print(f"    {r:12s} {c}/{n} = {c/n:.3f}")


def laterality_report(results: List[dict], gt: dict, strict_na: bool = False) -> None:
    """Is the injury score EARNED, or is the model laterality-blind?

    Region-name accuracy alone cannot tell those apart: on this dataset 73% of
    arm/leg pairs carry the SAME label, so a model that never distinguishes the
    casualty's left from right still scores well on most of them. Only pairs
    whose GT labels DIFFER can expose a swap, so they are counted separately:

      side-correct  both regions right as assigned
      SIDE-SWAPPED  both would be right if you exchanged left and right
                    -> the model saw the injuries but not which side they are on
      other         wrong regardless of side

    A high side-swapped count means the injury reward is being satisfied without
    spatial grounding, which is exactly what a broken localization reward would
    let happen.
    """
    by_video: dict = collections.defaultdict(dict)
    for vid, r, true, pred in _cells(results, gt, strict_na):
        by_video[vid][r] = (true, pred)

    informative = same_label = 0
    side_correct = side_swapped = other = 0
    lat = [0, 0]
    for regions in by_video.values():
        for right, left in LATERAL_PAIRS:
            if right not in regions or left not in regions:
                continue
            (tr, pr), (tl, pl) = regions[right], regions[left]
            for t, p in ((tr, pr), (tl, pl)):
                lat[1] += 1
                lat[0] += int(p is not None and p == t)
            if tr == tl:
                same_label += 1               # a swap here is undetectable
                continue
            informative += 1
            as_given = (pr == tr) + (pl == tl)
            swapped = (pr == tl) + (pl == tr)
            if as_given == 2:
                side_correct += 1
            elif swapped == 2:
                side_swapped += 1
            else:
                other += 1

    nl = [0, 0]
    for regions in by_video.values():
        for r in NON_LATERAL:
            if r in regions:
                t, p = regions[r]
                nl[1] += 1
                nl[0] += int(p is not None and p == t)

    print("\n  laterality")
    if lat[1]:
        print(f"    lateral-region cells      : {lat[0]}/{lat[1]} = {lat[0]/lat[1]:.3f}")
    if nl[1]:
        print(f"    non-lateral cells         : {nl[0]}/{nl[1]} = {nl[0]/nl[1]:.3f}")
    print(f"    pairs with same GT label  : {same_label}  (a swap here is invisible)")
    if not informative:
        print("    pairs with DIFFERING GT   : 0  — this set cannot test laterality")
        return
    print(f"    pairs with DIFFERING GT   : {informative}  (only these can expose a swap)")
    print(f"      side-correct            : {side_correct} ({100*side_correct/informative:.0f}%)")
    print(f"      SIDE-SWAPPED            : {side_swapped} ({100*side_swapped/informative:.0f}%)")
    print(f"      wrong either way        : {other} ({100*other/informative:.0f}%)")


def score(results: List[dict], gt: dict, strict_na: bool = False) -> None:
    """Per-class precision/recall/F1 + macro-F1 over the injury classes.

    By default not_assessable is scored AS `none` (see reported_injury), so
    there is one accuracy and the confusion matrix has no `na` column. The
    coverage line still prints how many cells that covered — read the accuracy
    with it, since those cells are being credited as correct wherever GT says
    none. --strict-na scores not_assessable as a miss instead, which is the
    conservative reading.
    """
    confusion = collections.defaultdict(lambda: collections.defaultdict(int))   # confusion[true][pred]
    n_cells = n_correct = n_unassessed = 0
    fn_unassessed = collections.defaultdict(int)

    for res in results:
        g = gt.get(res["video_id"]) or gt.get(Path(res["video_id"]).stem)
        if not g or not res["aggregate"]:
            continue
        for r in P.REGIONS:
            true = gt_code(g, r)
            if true is None:
                continue
            n_cells += 1
            raw = res["aggregate"][r]["injury"]
            if raw == P.NOT_ASSESSABLE:
                n_unassessed += 1
            pred = INJURY_TO_CODE.get(reported_injury(raw, strict_na))
            if pred is None:                 # --strict-na only
                fn_unassessed[true] += 1
                continue
            confusion[true][pred] += 1
            n_correct += int(true == pred)

    if n_cells == 0:
        print("\nno overlapping (video, region) cells to score — check --gt keys")
        return

    n_scored = n_cells - sum(fn_unassessed.values())
    print("\n==== scored against ground truth ====")
    print(f"  cells                 : {n_cells}")
    if strict_na:
        print(f"  assessed by the model : {n_scored} "
              f"({100*n_scored/n_cells:.0f}% coverage, {n_unassessed} not_assessable "
              f"scored as misses)")
        if n_scored:
            print(f"  accuracy (assessed)   : {n_correct}/{n_scored} = {n_correct/n_scored:.3f}")
        print(f"  accuracy (all cells)  : {n_correct}/{n_cells} = {n_correct/n_cells:.3f}")
    else:
        print(f"  accuracy              : {n_correct}/{n_cells} = {n_correct/n_cells:.3f}")
        if n_unassessed:
            print(f"  NOTE: {n_unassessed}/{n_cells} cells were not_assessable and are "
                  f"counted as `none` (--strict-na to score them as misses)")

    print("\n  per-class precision / recall / F1")
    f1s = []
    for c in INJURY_ORDER:
        tp = confusion[c][c]
        fp = sum(confusion[t][c] for t in INJURY_ORDER if t != c)
        fn = sum(confusion[c][p] for p in INJURY_ORDER if p != c) + fn_unassessed[c]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"    {CODE_TO_INJURY[c]:11s} P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}  "
              f"(support={tp + fn})")
        if c != 4:                      # macro excludes `none`, as upstream does
            f1s.append(f1)
    print(f"\n  macro-F1 over injury classes (excl. none): "
          f"{sum(f1s)/len(f1s) if f1s else 0.0:.3f}")

    per_region_report(results, gt, strict_na)
    laterality_report(results, gt, strict_na)

    print("\n  confusion (rows=true, cols=pred)")
    header = "".join(f"{CODE_TO_INJURY[c][:4]:>7s}" for c in INJURY_ORDER)
    print(f"    {'':11s}{header}" + (f"{'na':>7s}" if strict_na else ""))
    for t in INJURY_ORDER:
        cells = "".join(f"{confusion[t][p]:>7d}" for p in INJURY_ORDER)
        print(f"    {CODE_TO_INJURY[t]:11s}{cells}"
              + (f"{fn_unassessed[t]:>7d}" if strict_na else ""))


class _GFrame:
    """Minimal stand-in for a streamed Frame when replaying a saved gallery."""
    __slots__ = ("index", "timestamp_s")

    def __init__(self, index, timestamp_s):
        self.index, self.timestamp_s = index, timestamp_s


def _extract_cands(vp, yolo, args):
    """Stream a video, keep frames with a detected person, return [(fr, box, crop)]."""
    cands = []
    for fr in stream_frames(vp, args.sample_fps, args.max_frames, args.dedup):
        pose = yolo.infer(fr.rgb)
        if pose is None:
            continue
        box = person_box(fr.rgb, pose)
        if box is None:
            continue
        crop = finish_crop(fr.rgb, box)
        if crop is None:
            continue
        cands.append((fr, box, crop))
    return cands


def _extract_cands_even(vp, yolo, args):
    """Candidate frames sampled EVENLY across the WHOLE clip (for coverage).

    stream_frames() samples at --sample-fps and stops after --max-frames, i.e. only
    the FIRST ~N seconds — on an 85s orbit that throws away most of the angles. Here
    we seek --cov-scan evenly-spaced frame indices spanning the entire video (like
    select_coverage_frames.py), so every part of the camera's path is a candidate.
    No stream-level dedup: the gallery's own --gallery-dedup handles near-duplicates
    after DensePose picks the diverse ones. Returns [(Frame, box, crop)]."""
    import cv2
    cap = cv2.VideoCapture(vp)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 0:
        cap.release()
        return _extract_cands(vp, yolo, args)          # container reports 0 -> fall back
    stride = max(1, total // max(1, args.cov_scan))
    if getattr(args, "cov_stride", 0) > 0:        # fixed step (every Nth frame) instead
        stride = args.cov_stride
        cap = getattr(args, "cov_scan_max", 0)
        if cap and total // stride > cap:          # optional ceiling for very long clips
            stride = -(-total // cap)
    cands = []
    for idx in range(0, total, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pose = yolo.infer(rgb)
        if pose is None:
            continue
        box = person_box(rgb, pose)
        if box is None:
            continue
        crop = finish_crop(rgb, box)
        if crop is None:
            continue
        cands.append((Frame(rgb=rgb, index=idx, timestamp_s=idx / fps), box, crop))
    cap.release()
    print(f"  scanned {len(range(0, total, stride))} frames across the whole clip "
          f"({total} total, ~{total/fps:.0f}s), person in {len(cands)}")
    return cands


def build_coverage_gallery(args, videos, yolo, dp_ctx):
    """PHASE 1: for EVERY casualty, DensePose-select an angle/region-diverse gallery
    and SAVE the chosen crops to <gallery-dir>/<video_id>/ plus a manifest — so the
    VLM stage (phase 2) runs on those images with no detector/DensePose in memory.
    Returns {video_id: {"video": path, "entries": [ {image, frame_index, ...} ]}}."""
    dp, model = dp_ctx
    os.makedirs(args.gallery_dir, exist_ok=True)
    manifest_path = os.path.join(args.gallery_dir, "gallery_manifest.jsonl")
    galleries, total = {}, 0
    with open(manifest_path, "w") as mf:
        for vi, vp in enumerate(videos, 1):
            vid = os.path.splitext(os.path.basename(vp))[0]
            print(f"\n[gallery {vi}/{len(videos)}] {vid}")
            try:
                cands = _extract_cands_even(vp, yolo, args)   # whole-clip scan, not first-N
            except Exception as e:
                print(f"  !! extraction failed: {e}")
                galleries[vid] = {"video": vp, "entries": []}
                continue
            if not cands:
                galleries[vid] = {"video": vp, "entries": []}
                continue
            chosen = coverage_gallery(cands, args.frames_per_video or 8,
                                      args.cov_cap, dp, model, args)
            vdir = os.path.join(args.gallery_dir, vid)
            os.makedirs(vdir, exist_ok=True)
            entries = []
            for fr, box, crop, region_area in chosen:
                img_path = os.path.join(vdir, f"{vid}_f{fr.index:06d}.jpg")
                crop.save(img_path, quality=95)
                e = {"video": vp, "video_id": vid, "frame_index": fr.index,
                     "timestamp_s": round(fr.timestamp_s, 2),
                     "person_box_px": [round(v, 1) for v in box],
                     "crop_size": list(crop.size), "image": img_path,
                     # per-region DensePose area (fraction of person box) in THIS
                     # frame -> how well each region is represented, for confidence
                     "region_area": region_area}
                mf.write(json.dumps(e) + "\n")
                entries.append(e)
            galleries[vid] = {"video": vp, "entries": entries}
            total += len(entries)
    print(f"\ngallery saved -> {args.gallery_dir}/  "
          f"({total} frames across {len(videos)} casualties; manifest {manifest_path})")
    return galleries


def load_gallery(manifest_path):
    """Reload a gallery written by build_coverage_gallery (--reuse-gallery).

    Image paths in the manifest were stored relative to the BUILD-time cwd, so they
    only resolve if you rerun from that same dir. Crops always live at
    <gallery_dir>/<video_id>/<basename>, and the manifest sits in <gallery_dir>, so
    we re-anchor each image to the manifest's own directory -> reuse works from any
    cwd and with an absolute --gallery-dir."""
    base = os.path.dirname(os.path.abspath(manifest_path))
    galleries = {}
    for l in open(manifest_path):
        e = json.loads(l)
        img = e.get("image", "")
        if not os.path.exists(img):                       # re-anchor if cwd-relative path is stale
            cand = os.path.join(base, e["video_id"], os.path.basename(img))
            if os.path.exists(cand):
                e["image"] = cand
        g = galleries.setdefault(e["video_id"], {"video": e.get("video"), "entries": []})
        g["entries"].append(e)
    return galleries


def run_videos(args, client: TriageClient):
    from PIL import Image                 # used when replaying a saved gallery (phase 2)
    videos = find_videos(args.videos)
    if not videos:
        print("no videos matched", args.videos)
        return

    gt = load_gt(args.gt) if args.gt else {}
    if gt and not args.all:
        # default to the scorable subset; --all runs everything regardless
        keep = [v for v in videos
                if Path(v).stem in gt or _norm_id(os.path.basename(v)) in gt]
        print(f"{len(keep)}/{len(videos)} videos have ground truth "
              f"(--all to run the rest too)")
        videos = keep
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        print("nothing left to run")
        return

    yolo = None      # made lazily below — not needed at all when reusing a saved gallery

    # ---- PHASE 1 (coverage only): DensePose builds + saves a gallery for ALL
    # casualties FIRST, then frees the GPU, so the VLM never shares memory with it.
    galleries = None
    if args.frame_select == "coverage":
        manifest_path = os.path.join(args.gallery_dir, "gallery_manifest.jsonl")
        have = os.path.exists(manifest_path) and os.path.getsize(manifest_path) > 0
        if args.reuse_gallery and have:
            galleries = load_gallery(manifest_path)
            print(f"frame-select: coverage — REUSING saved gallery {manifest_path} "
                  f"({sum(len(g['entries']) for g in galleries.values())} frames, "
                  f"{len(galleries)} casualties)")
        else:
            if args.reuse_gallery and not have:      # asked to reuse, but nothing there
                print(f"  !! --reuse-gallery but {manifest_path} is missing/empty "
                      f"— building the gallery instead")
            try:
                import densepose_dataset as dp
                dp_ctx = (dp, dp.load_model(args.cov_conf))
            except Exception as e:
                # HARD FAIL: silently degrading to sharpest-N produces a plausible-
                # but-wrong gallery (stream dedup collapses static orbits to ~1 frame,
                # no DensePose region/angle coverage). A misconfigured env must never
                # quietly ruin the gallery — abort so it gets fixed. Usual cause: wrong
                # interpreter (needs detectron2 + omegaconf + densepose).
                raise RuntimeError(
                    f"--frame-select coverage requires DensePose but it failed to load: "
                    f"{type(e).__name__}: {e}. Run with a Python environment "
                    f"that has detectron2 + "
                    f"omegaconf + densepose. To intentionally skip DensePose, pass "
                    f"--frame-select sharpest explicitly."
                ) from e
            if dp_ctx is not None:
                print("frame-select: coverage gallery (DensePose region + angle set-cover)")
                print(f"PHASE 1/2 — building galleries for {len(videos)} casualties "
                      f"(DensePose) -> {args.gallery_dir}/")
                yolo = make_detector(args)          # needed to find the person box per frame
                galleries = build_coverage_gallery(args, videos, yolo, dp_ctx)
                dp_ctx = None                       # drop DensePose before the VLM loads
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        if args.build_gallery_only:
            print("\n--build-gallery-only: gallery written, skipping the VLM stage.")
            return

    # phase 1 (DensePose) is done and freed — NOW bring up the server if deferred
    own_client = False
    if client is None:
        client = make_client(args)
        own_client = True
    if galleries is not None:
        print("\nPHASE 2/2 — running the VLM on the saved gallery")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "video_predictions.jsonl")
    results: List[dict] = []

    with open(out_path, "w") as fout:
        for vi, vp in enumerate(videos, 1):
            vid = os.path.splitext(os.path.basename(vp))[0]
            print(f"\n[{vi}/{len(videos)}] {vid}")

            if galleries is not None:
                # replay the crops DensePose already chose + saved in phase 1
                cands = []
                for e in galleries.get(vid, {}).get("entries", []):
                    try:
                        crop = Image.open(e["image"]).convert("RGB")
                    except Exception as ex:
                        print(f"  !! cannot read gallery frame {e['image']}: {ex}")
                        continue
                    cands.append((_GFrame(e["frame_index"], e["timestamp_s"]),
                                  e["person_box_px"], crop, e.get("region_area") or {}))
                print(f"  gallery: {len(cands)} frames")
            else:
                # live extraction + sharpest/best selection (no gallery)
                if yolo is None:
                    yolo = make_detector(args)
                try:
                    cands = _extract_cands(vp, yolo, args)
                except Exception as e:
                    print(f"  !! extraction failed: {e}")
                    continue
                print(f"  person found in {len(cands)} frames "
                      f"({args.detector}: {yolo.n_hit} hit / {yolo.n_miss} miss cumulative)")
                if cands:
                    if args.best_frame_only:
                        cands = [max(cands, key=lambda c: sharpness(c[0].rgb))]
                    elif args.frames_per_video and len(cands) > args.frames_per_video:
                        cands = sorted(cands, key=lambda c: -sharpness(c[0].rgb))[:args.frames_per_video]
                        cands.sort(key=lambda c: c[0].index)

            if not cands:
                print("  no usable frames for this video — skipping")
                rec = {"video": vp, "video_id": vid, "frames": [],
                       "aggregate": None, "note": "no person detected"}
                results.append(rec)
                fout.write(json.dumps(rec) + "\n")
                continue

            per_frame = []
            for item in cands:
                fr, box, crop = item[0], item[1], item[2]
                region_area = item[3] if len(item) > 3 else {}   # DensePose representation (gallery only)
                raw, injury_conf = assess(client, crop, args, region_area=region_area)
                pred = R.parse_prediction(raw)
                rec = {
                    "frame_index": fr.index, "timestamp_s": round(fr.timestamp_s, 2),
                    "person_box_px": [round(v, 1) for v in box],
                    "crop_size": list(crop.size),
                    "parsed": bool(pred),
                    "regions": pred or None,
                    "region_area": region_area or None,
                    "injury_conf": injury_conf,   # {region: {class: prob}} per frame (HF per-region)
                    "regions_frame_px": ({k: to_frame_px(v.get("bbox"), box, crop.size)
                                          for k, v in pred.items()} if pred else None),
                    "raw": raw if args.keep_raw else None,
                }
                per_frame.append(rec)
                flag = "ok " if pred else "BAD"
                print(f"  f{fr.index:<6d} t={fr.timestamp_s:6.2f}s  {flag} "
                      + (summarize(pred, args.frame_detail) if pred
                         else raw[:60].replace("\n", " ")))
                if injury_conf:                       # per-class confidence, this frame
                    print("           conf " + fmt_injury_conf(injury_conf))
                if pred and getattr(args, "export_pred_bbox", False):
                    # drop the MODEL's predicted region boxes (labeled) back into the
                    # gallery, one subfolder per casualty: gallery/<vid>/pred_bbox/
                    sub = os.path.join(args.gallery_dir, vid, "pred_bbox")
                    os.makedirs(sub, exist_ok=True)
                    draw(crop, pred, os.path.join(sub, f"{vid}_f{fr.index:06d}.jpg"),
                         label="name")
                if pred and args.draw:
                    draw(crop, pred, os.path.join(args.out, f"{vid}_f{fr.index:06d}.jpg"))

            agg = aggregate(per_frame, args.aggregate)
            rec = {"video": vp, "video_id": vid, "frames": per_frame,
                   "aggregate": agg}
            results.append(rec)
            fout.write(json.dumps(rec) + "\n")

            gt_row = gt.get(vid) or gt.get(_norm_id(os.path.basename(vp)))
            _agg_desc = {"confidence": " — highest summed confidence",
                         "severity": " — most severe",
                         "plurality": " — most-deduced among frames that could see it"}
            print(f"  AGGREGATE (per region, over {len(per_frame)} frames"
                  + _agg_desc.get(args.aggregate, "") + "):")
            for name in P.REGIONS:
                a = agg[name]
                g = gt_code(gt_row, name)
                gs = "" if g is None else f"  gt={CODE_TO_INJURY[g]}"
                shown = reported_injury(a["injury"], args.strict_na)
                # mark substituted cells so "None" from a real assessment and
                # "None" from nothing-to-assess stay tellable apart at a glance
                tag = "*" if shown != a["injury"] else " "
                # show the split whenever the frames disagreed — a 7-1 verdict
                # and a unanimous one must not look the same
                v = a.get("votes") or {}
                vs = "  votes " + ",".join(f"{k}:{n}" for k, n in v.items()) if len(v) > 1 else ""
                # in confidence mode, show the summed-confidence split that decided it
                c = a.get("confidence") or {}
                if len(c) > 1:
                    vs += "  conf " + ",".join(f"{k}:{val}" for k, val in c.items())
                # a region the model claimed to assess while calling it occluded
                # is contradicting itself — surface it, don't bury it
                cx = f"  !{a['n_contradictory']} on occluded" if a.get("n_contradictory") else ""
                print(f"    {name:12s} {shown:15s}{tag}"
                      f"({a['n_assessable']}/{a['n_frames']} frames could see it){gs}{vs}{cx}")
            if gt:
                print("  " + fmt_pred_vs_gt(agg, gt_row, args.strict_na))

    print(f"\nwrote {out_path}" + (f"  (overlays in {args.out}/)" if args.draw else ""))
    if args.csv:
        write_predictions_csv(results, args.csv, args.strict_na)
    if gt:
        score(results, gt, args.strict_na)

    if own_client and args.spawn:      # we deferred + spawned the server ourselves
        client.close()


def summarize(pred: dict, show_all: bool = False) -> str:
    """One-line per-frame reading.

    SIDE IS ALWAYS SHOWN. This used to print n.split("-")[0], which keeps only
    the text BEFORE the hyphen — so Arm-Right and Arm-Left both rendered as
    "Arm" and Leg-Right/Leg-Left both as "Leg". Laterality is the crux of this
    task (it is 4 of the 7 regions, and the whole point of the side-swap
    diagnostic), and the per-frame line was silently throwing it away.

    A trailing ~ marks a finding seen on a PARTIAL view rather than a fully
    visible one — which is what PARTIAL_NONE_WEIGHT keys off during aggregation.
    """
    parts = []
    for name in P.REGIONS:                       # fixed order, so lines align
        r = pred.get(name)
        if not isinstance(r, dict):
            continue
        inj = r.get("injury")
        vis = r.get("visibility")
        if not show_all and (inj not in SEVERITY or inj == "None"):
            continue
        mark = "~" if vis == "partial" else ("?" if vis not in ASSESSABLE_VIS else "")
        parts.append(f"{REGION_ABBR[name]}:{inj}{mark}")
    if parts:
        return " ".join(parts)
    return "no injuries"


# ---------------------------------------------------------------------------
# still-image and eval modes (unchanged behaviour, now via the server)
# ---------------------------------------------------------------------------

def find_videos(patterns: List[str]) -> List[str]:
    """Videos from dirs (RECURSIVELY, skipping hidden dirs like .cache), plain
    files, or globs. Recursive because the GT sets are nested per-session."""
    out, seen = [], set()

    def add(p: str):
        key = os.path.realpath(p)
        if key not in seen and os.path.isfile(p):
            seen.add(key)
            out.append(p)

    for pat in patterns:
        if os.path.isdir(pat):
            root = Path(pat)
            for p in root.rglob("*"):
                if p.suffix.lower() not in VIDEO_EXTS:
                    continue
                if any(part.startswith(".") for part in p.relative_to(root).parts):
                    continue
                add(str(p))
        else:
            for p in glob.glob(pat):
                add(p)
    return sorted(out)


def expand(patterns: List[str], exts: tuple) -> List[str]:
    files: List[str] = []
    for pat in patterns:
        if os.path.isdir(pat):
            for e in exts:
                files += glob.glob(os.path.join(pat, "*" + e))
                files += glob.glob(os.path.join(pat, "*" + e.upper()))
        else:
            files += glob.glob(pat)
    return sorted(set(files))


def run_images(args, client: TriageClient):
    from PIL import Image
    files = expand(args.images, (".jpg", ".jpeg", ".png"))
    if not files:
        print("no images matched", args.images)
        return
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "predictions.jsonl")
    n_ok = 0
    with open(out_path, "w") as fout:
        for i, path in enumerate(files, 1):
            img = Image.open(path).convert("RGB")
            raw, injury_conf = assess(client, img, args)
            pred = R.parse_prediction(raw)
            n_ok += bool(pred)
            fout.write(json.dumps({"image": path, "parsed": bool(pred),
                                   "regions": pred or None,
                                   "injury_conf": injury_conf, "raw": raw}) + "\n")
            if pred and args.draw:
                draw(img, pred, os.path.join(args.out, os.path.basename(path)))
            print(f"[{i}/{len(files)}] {os.path.basename(path)}  "
                  f"{'ok ' if pred else 'UNPARSEABLE'} "
                  + (summarize(pred, args.frame_detail) if pred else ""))
    print(f"\nparsed {n_ok}/{len(files)} -> {out_path}")


def run_eval(args, client: TriageClient):
    from PIL import Image
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    train = [r for r in rows if r.get("fold") != args.eval]
    val = [r for r in rows if r.get("fold") == args.eval]
    if not val:
        print(f"no rows with fold=={args.eval} in {args.data}")
        return
    # weights MUST come from the same TRAIN split training used
    funcs, meta = R.make_reward_funcs(train, verbose=True)
    print(f"\neval fold {args.eval}: {len(val)} val frames "
          f"(weights fit on {len(train)} train frames)\n")

    totals = {f.__name__: 0.0 for f in funcs}
    n_parsed = 0
    for i, r in enumerate(val, 1):
        img = Image.open(r["image_local"]).convert("RGB")
        raw, _ = assess(client, img, args)
        n_parsed += bool(R.parse_prediction(raw))
        regions_json = json.dumps(r["regions"])
        line = []
        for f in funcs:
            try:
                s = f([raw], regions=[regions_json])[0]
            except TypeError:
                s = f([raw])[0]
            totals[f.__name__] += s
            line.append(f"{f.__name__[:4]}={s:.2f}")
        print(f"[{i}/{len(val)}] {r['session_id']}/{r['image_id']}  " + " ".join(line))

    n = len(val)
    print(f"\n==== fold {args.eval} validation means ====")
    print(f"  parseable        : {n_parsed}/{n} ({100*n_parsed/n:.0f}%)")
    for name, tot in totals.items():
        print(f"  {name:15s}: {tot/n:.3f}")
    os.makedirs(args.out, exist_ok=True)
    outp = os.path.join(args.out, f"eval_fold{args.eval}.json")
    with open(outp, "w") as f:
        json.dump({"fold": args.eval, "n_val": n, "parseable": n_parsed,
                   "means": {k: v / n for k, v in totals.items()},
                   "weights": meta}, f, indent=1)
    print(f"\nwrote {outp}")


# ---------------------------------------------------------------------------

def make_client(args):
    """Build the inference backend and print the model/task banner. Split out of
    main() so run_videos can defer creation until after the DensePose gallery is
    built (so a GPU HF model / llama-server doesn't fight DensePose for memory).

    Default backend is HF (transformers): the GGUF/llama.cpp path degrades the
    vision tower in conversion and loses Burn/Amp. --backend gguf keeps the old
    llama-server path."""
    if args.backend == "hf":
        adapter = None if args.hf_adapter in (None, "none", "None") else args.hf_adapter
        client = HFClient(args.hf_base_model, adapter, args.hf_skip_grpo_merge)
        print(f"backend: HF (transformers)")
        print(f"model : {client.model_info()}")
        print(f"task  : {args.task}"
              + ("  (7 calls/image, single-region prompts)" if args.task == "per-region" else ""))
        return client
    if args.backend == "internvl":
        adapter = None if args.internvl_adapter in (None, "none", "None") else args.internvl_adapter
        client = InternVLClient(args.internvl_model, adapter, args.internvl_max_tiles)
        print(f"backend: InternVL3.5 (transformers, dynamic tiling)")
        print(f"model : {client.model_info()}")
        if args.task != "per-region":
            print("  !! WARNING: InternVL was SFT'd PER-REGION — run with --task per-region "
                  "or it is off-distribution.")
        print(f"task  : {args.task}"
              + ("  (7 calls/image, single-region prompts)" if args.task == "per-region" else ""))
        return client
    if args.spawn:
        client = TriageClient.spawn(args.gguf, args.mmproj,
                                    image_max_tokens=args.image_max_tokens)
    else:
        client = TriageClient(args.base_url)
        if not client.healthy():
            sys.exit(f"!! no llama-server at {args.base_url}. Start one:\n"
                     f"   {LLAMA_SERVER} --model {args.gguf} \\\n"
                     f"       --mmproj {args.mmproj} --host 127.0.0.1 --port 8081 \\\n"
                     f"       -c 16384 -ngl 99 --parallel 1 "
                     f"--image-max-tokens {args.image_max_tokens}\n"
                     f"   ...or pass --spawn.")
    print(f"server: {client.base_url}")
    print(f"model : {client.model_info()}")
    print(f"task  : {args.task}"
          + ("  (7 calls/image, single-region prompts)" if args.task == "per-region" else ""))
    return client


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--videos", nargs="+", help="video files, dirs, or globs")
    src.add_argument("--images", nargs="+", help="pre-made body crops (no YOLO)")
    src.add_argument("--eval", type=int, metavar="FOLD", help="score a fold's val split")

    ap.add_argument("--backend", default="hf", choices=["hf", "gguf", "internvl"],
                    help="hf (default): run the Qwen3-VL HF weights directly "
                         "(transformers) — the CORRECT path; the gguf/llama.cpp "
                         "conversion silently drops Burn/Amp recognition. gguf: legacy "
                         "llama-server path (uses --gguf/--mmproj/--spawn), kept for "
                         "speed on the common classes but NOT trustworthy on the scarce "
                         "ones. internvl: InternVL3.5 tiling model (--internvl-model/"
                         "--internvl-adapter/--internvl-max-tiles) — high-res tiling "
                         "path that lifts Burn recall; use with --task per-region.")
    ap.add_argument("--internvl-model", default=DEFAULT_INTERNVL_MODEL,
                    help="internvl backend: base InternVL3.5 checkpoint dir.")
    ap.add_argument("--internvl-adapter", default=None,
                    help="internvl backend: per-region LoRA adapter to apply "
                         "(e.g. .../internvl35/fold0/tiles12/epoch3). Omit/'none' = base.")
    ap.add_argument("--internvl-max-tiles", type=int, default=12,
                    help="internvl backend: max dynamic tiles — MUST match the adapter's "
                         "training tiles (12 for tiles12 ckpts; 1 = low-res control).")
    ap.add_argument("--hf-adapter", default=DEFAULT_HF_ADAPTER,
                    help="HF backend: vision LoRA adapter to apply (default = the "
                         "validated gold-SFT adapter). 'none' to run the bare base.")
    ap.add_argument("--hf-base-model", default=DEFAULT_HF_BASE,
                    help="HF backend: override the base checkpoint (e.g. a merged "
                         "gold-SFT model). Default: stock Qwen3-VL-2B + fold0-GRPO.")
    ap.add_argument("--hf-skip-grpo-merge", action="store_true",
                    help="HF backend: the --hf-base-model already has fold0-GRPO "
                         "baked in (e.g. qwen2b_gold_sft_merged), so don't merge it "
                         "again. Needed when pairing a merged base with a decproj adapter.")

    ap.add_argument("--base-url", default="http://127.0.0.1:8081")
    ap.add_argument("--spawn", action="store_true", help="start llama-server here (gguf backend)")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--task", default="whole-body", choices=["whole-body", "per-region"],
                    help="whole-body (default): one call per image returns all 7 "
                         "regions. per-region: 7 calls per image, one region each, "
                         "reassembled — MUST match how the served model was trained "
                         "(train_rft.py --task per-region). Wrong task = the model "
                         "sees a prompt it was never SFT'd on and degrades.")
    ap.add_argument("--region-max-tokens", type=int, default=128,
                    help="--task per-region: token cap per single-region call "
                         "(one region's JSON is ~40 tokens; the model stops at EOS)")
    ap.add_argument("--image-max-tokens", type=int, default=980,
                    help="vision-token cap for the spawned server, matched to the "
                         "training resolution (max_pixels=1003520 -> 980 tokens). "
                         "Only applies with --spawn; if you attach to an existing "
                         "server, pass --image-max-tokens 980 when you launch it.")

    ap.add_argument("--out", default="infer_out")
    ap.add_argument("--draw", action="store_true", help="save box overlays")
    ap.add_argument("--data", default="export/region_reward_dataset.folds.jsonl")

    ap.add_argument("--gt", default=None,
                    help="ground-truth CSV (video_id + trauma_<region> columns, "
                         "codes 0=amp 1=open 2=closed 3=burn 4=none). Triggers "
                         "live pred-vs-gt lines and a final scoring report.")
    ap.add_argument("--all", action="store_true",
                    help="with --gt, also run videos that have no GT row")
    ap.add_argument("--limit", type=int, default=0, help="stop after N videos")
    ap.add_argument("--csv", default=None,
                    help="also write GT-shaped predictions here (e.g. ft_pred.csv)")
    ap.add_argument("--strict-na", action="store_true",
                    help="keep not_assessable distinct in the final output "
                         "instead of reporting it as None, and score it as a "
                         "miss rather than a `none` prediction")
    ap.add_argument("--report", default=None,
                    help="write the full run log (verdicts + scoring) to this "
                         "txt file. Default: <out>/report.txt. 'none' disables.")

    ap.add_argument("--sample-fps", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=24,
                    help="cap on frames SAMPLED per video (before person filtering)")
    ap.add_argument("--frames-per-video", type=int, default=8,
                    help="how many frames to keep per video (0 = all). In "
                         "--frame-select sharpest these are the N sharpest; in "
                         "coverage they are the gallery size (target).")
    ap.add_argument("--best-frame-only", action="store_true",
                    help="single sharpest frame per video, like the DUAL_VLM runner")
    ap.add_argument("--frame-select", default="sharpest", choices=["sharpest", "coverage"],
                    help="sharpest (default): keep the N sharpest person-frames — "
                         "these can all be ONE angle, so a finding only visible from "
                         "another view is missed. coverage: build a gallery spanning "
                         "all angles + all DensePose-visible regions (set-cover). "
                         "Needs detectron2/DensePose; falls back to sharpest.")
    ap.add_argument("--gallery-dir", default="gallery",
                    help="coverage: where phase-1 saves the chosen crops "
                         "(<dir>/<video_id>/*.jpg) + gallery_manifest.jsonl")
    ap.add_argument("--build-gallery-only", action="store_true",
                    help="coverage: run ONLY phase 1 (DensePose gallery) and stop, "
                         "without touching the VLM — no llama-server needed. Then "
                         "rerun with --reuse-gallery --spawn to do inference.")
    ap.add_argument("--reuse-gallery", action="store_true",
                    help="coverage: skip DensePose and load the gallery already saved "
                         "in --gallery-dir (phase 2 only).")
    ap.add_argument("--cov-scan", type=int, default=60,
                    help="coverage: how many evenly-spaced frames to scan across the "
                         "WHOLE clip for candidates (spans the entire camera orbit, "
                         "unlike --max-frames which only reads the first N seconds). "
                         "Higher = finer angle sampling at more DensePose cost.")
    ap.add_argument("--guarantee-regions", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="coverage: force the single best frame for any region "
                         "DensePose saw but the angle-first pick left uncovered "
                         "(stage-1 fix for missed arms/back -> missed injuries). "
                         "--no-guarantee-regions restores pure angle-first.")
    ap.add_argument("--cov-cap", type=int, default=3,
                    help="coverage: desired frames covering each region (now only a "
                         "tie-break — angle diversity is the primary objective)")
    ap.add_argument("--angle-weight", type=float, default=3.0,
                    help="coverage: how strongly to prioritize a NEW camera angle "
                         "(orientation bin, region signature, AND continuous azimuth "
                         "distance) over region coverage. Higher = more distinct views.")
    ap.add_argument("--gallery-dedup", type=float, default=0.85,
                    help="coverage: reject a candidate whose crop correlates "
                         "(TM_CCOEFF_NORMED) above this with any frame already in the "
                         "gallery — kills near-duplicate views. 1.0 disables; lower = "
                         "stricter (fewer, more distinct frames).")
    ap.add_argument("--min-sharpness", type=float, default=0.0,
                    help="coverage: absolute Laplacian-variance floor; crops blurrier "
                         "than this are dropped before selection (0 = rely on --blur-rel).")
    ap.add_argument("--blur-rel", type=float, default=0.35,
                    help="coverage: relative blur gate — drop crops below this fraction "
                         "of the clip's MEDIAN sharpness (0 disables). Adapts to each "
                         "clip's resolution/content so it isn't a fixed magic number.")
    ap.add_argument("--cov-conf", type=float, default=0.75,
                    help="coverage: DensePose person-detection confidence")
    ap.add_argument("--cov-min-area", type=int, default=800)
    ap.add_argument("--cov-min-ratio", type=float, default=0.025)
    ap.add_argument("--cov-pad", type=float, default=0.10)
    ap.add_argument("--focus-tol", type=float, default=0.15,
                    help="coverage: consensus FOCUS LOCK (ported from "
                         "select_coverage_frames.py). Drop candidate frames whose "
                         "focus person-box centre is > this * frame-diagonal from the "
                         "clip-wide MEDIAN centre (rejects medic/other-casualty jumps "
                         "the per-frame frame-centre heuristic lets through). 0 = off. "
                         "Only affects FRESH gallery builds.")
    ap.add_argument("--focus", default=None,
                    help="coverage: override the focus-lock consensus with an explicit "
                         "normalised 'cx,cy' (0..1) point instead of the median centre.")
    ap.add_argument("--no-shadow-gate", dest="shadow_gate", action="store_false",
                    help="coverage: DISABLE the shadow/off-body gate. By default a "
                         "candidate crop is dropped when its YOLOE person box does not "
                         "overlap the body DensePose actually confirmed in the frame "
                         "(catches medic-shadow silhouettes YOLOE mistakes for the "
                         "casualty). Only affects FRESH gallery builds.")
    ap.set_defaults(shadow_gate=True)
    ap.add_argument("--shadow-iou", type=float, default=0.2,
                    help="shadow gate: min IoU between the crop box and the DensePose "
                         "body box to accept a frame (below this AND below "
                         "--shadow-contain = shadow/wrong-subject, dropped).")
    ap.add_argument("--shadow-contain", type=float, default=0.5,
                    help="shadow gate: accept if at least this fraction of the DensePose "
                         "body box lies inside the crop box (rescues tight/partial crops "
                         "that fail the IoU test but are still on the real body).")
    ap.add_argument("--frame-detail", action="store_true",
                    help="per frame, print ALL 7 regions (incl. None and "
                         "not_assessable) instead of only the findings")
    ap.add_argument("--aggregate", default="plurality",
                    choices=["plurality", "severity", "confidence"],
                    help="how per-frame region verdicts collapse to one per casualty. "
                         "plurality (default): equal votes, most-deduced wins. "
                         "severity: worst-injury-wins (any frame's more-severe call "
                         "takes it). confidence: each frame's vote is weighted by how "
                         "well it SAW the region (DensePose area x visibility) and the "
                         "class with the highest SUMMED confidence wins — a region "
                         "read clearly in a few frames beats many frames that barely "
                         "caught it. Best on the coverage gallery (has DensePose area).")
    ap.add_argument("--severity-wins", action="store_true",
                    help="alias for --aggregate severity (kept for compatibility).")
    ap.add_argument("--export-pred-bbox", action="store_true",
                    help="draw the MODEL's predicted region boxes (labeled with region "
                         "+ injury/visibility) onto each gallery crop and save them under "
                         "<gallery-dir>/<casualty>/pred_bbox/. One subfolder per casualty; "
                         "boxes are the VLM's own predictions, not DensePose.")
    ap.add_argument("--class-conf", dest="class_conf", action="store_true", default=True,
                    help="HF per-region: also read the model's per-class probability at "
                         "the injury step (5-class distribution per frame), store it in "
                         "each frame record, and SOFT-VOTE it in --aggregate confidence "
                         "(a 100%%-Burn frame outweighs a 60/40 one). On by default.")
    ap.add_argument("--no-class-conf", dest="class_conf", action="store_false",
                    help="disable per-class confidence (hard label per frame only).")
    ap.add_argument("--detector", default="yoloe", choices=["yoloe", "pose"],
                    help="yoloe (default): open-vocab person detection, no pose "
                         "model. pose: the legacy YOLO11-pose that built the "
                         "training crops — use it to match that distribution.")
    ap.add_argument("--yoloe-weights", default=YOLOE_WEIGHTS)
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--yolo-weights", default=YOLO_POSE_WEIGHTS,
                    help="--detector pose only")
    ap.add_argument("--yolo-det-weights", default=YOLO_DET_WEIGHTS,
                    help="--detector pose only: fallback when pose finds nothing")
    ap.add_argument("--yolo-device", default="cpu",
                    help="cpu keeps both GPUs free for llama-server; cuda:1 is faster")
    ap.add_argument("--dedup", type=float, default=DEDUP_THRESHOLD,
                    help="skip a frame if TM_CCOEFF_NORMED vs the last kept frame "
                         "exceeds this (1.0 disables dedup)")

    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-force-json", action="store_true",
                    help="drop the json_object grammar (needed for a <think> variant)")
    ap.add_argument("--keep-raw", action="store_true",
                    help="store each raw completion in the JSONL (large)")
    args = ap.parse_args()
    if args.severity_wins:                 # legacy alias
        args.aggregate = "severity"

    tee = None
    if args.report != "none":
        os.makedirs(args.out, exist_ok=True)
        tee = Tee(sys.stdout, args.report or os.path.join(args.out, "report.txt"))
        sys.stdout = tee
        print(f"# {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("# " + " ".join(sys.argv))

    # Decide whether to spawn the llama-server up front. For a coverage run that
    # still has to BUILD its gallery, we DEFER the spawn: DensePose (phase 1) must
    # not share GPU memory with the server, or it OOMs and writes an empty gallery.
    # run_videos spawns the server itself once phase 1 is done and DensePose freed.
    manifest = os.path.join(args.gallery_dir, "gallery_manifest.jsonl")
    have_gallery = os.path.exists(manifest) and os.path.getsize(manifest) > 0
    will_build = args.frame_select == "coverage" and not (args.reuse_gallery and have_gallery)
    defer_spawn = bool(args.videos) and will_build and not args.build_gallery_only

    if args.build_gallery_only:
        client = None
        print("build-gallery-only: skipping llama-server (DensePose gallery only)")
    elif defer_spawn:
        client = None
        print("coverage build: llama-server will start AFTER the DensePose gallery "
              "(phase 1), so they don't share GPU memory")
    else:
        client = make_client(args)

    try:
        if args.eval is not None:
            run_eval(args, client)
        elif args.images:
            run_images(args, client)
        else:
            run_videos(args, client)      # spawns its own server if client is None
    finally:
        if args.spawn and client is not None:
            client.close()
        if tee is not None:
            print(f"\nreport -> {tee.path}")
            sys.stdout = tee.stream
            tee.close()


if __name__ == "__main__":
    main()
