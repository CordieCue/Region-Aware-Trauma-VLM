"""Qwen through vLLM (OpenAI-compatible engines) and answer logprobs -> per-class
probabilities."""

import base64
import collections
import io
import math
from concurrent.futures import ThreadPoolExecutor

from prompts import injury_messages
from vocab import CLASSES, NOT_ASSESSABLE


class VLLMBackend:
    """OpenAI-compatible vLLM engines (one per served model; several = majority vote).
    Images go over the wire as lossless PNG; the server resizes with the merged model's
    saved processor (same pixel cap as training)."""

    def __init__(self, urls, max_new_tokens, workers, timeout, top_logprobs=0, prompt="v1"):
        import requests
        self.s = requests.Session()
        self.urls = [u.rstrip("/") for u in urls]
        self.models = []
        for u in self.urls:
            r = self.s.get(f"{u}/models", timeout=10)
            r.raise_for_status()
            self.models.append(r.json()["data"][0]["id"])
        self.max_new_tokens, self.timeout = max_new_tokens, timeout
        self.top_logprobs = top_logprobs      # >0: answers -> (text, logprobs)
        self.prompt = prompt
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.desc = [f"vllm:{m}@{u}" for m, u in zip(self.models, self.urls)]

    @staticmethod
    def _png(img):
        b = io.BytesIO()
        img.save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    def _one(self, url, model, region, full_b64, dark_b64):
        sys_txt, user_txt = injury_messages(region, self.prompt)
        body = {"model": model,
                "messages": [{"role": "system", "content": sys_txt},
                             {"role": "user", "content": [
                                 {"type": "image_url", "image_url": {"url": full_b64}},
                                 {"type": "image_url", "image_url": {"url": dark_b64}},
                                 {"type": "text", "text": user_txt}]}],
                "max_tokens": self.max_new_tokens, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False}}
        if self.top_logprobs:
            body.update(logprobs=True, top_logprobs=self.top_logprobs)
        r = self.s.post(f"{url}/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        ch = r.json()["choices"][0]
        if self.top_logprobs:
            return ch["message"]["content"] or "", (ch.get("logprobs") or {}).get("content") or []
        return ch["message"]["content"] or ""

    def ask(self, full, items):
        """items: [(region, dimmed view)] -> {region: [answer per model]}"""
        full_b64 = self._png(full)
        jobs = []
        for region, dark in items:
            dark_b64 = self._png(dark)
            for url, model in zip(self.urls, self.models):
                jobs.append((region, self.pool.submit(self._one, url, model, region,
                                                      full_b64, dark_b64)))
        votes = collections.defaultdict(list)
        for region, fut in jobs:                 # submission order == model order per region
            votes[region].append(fut.result())
        return votes


# ---- answer logprobs -> per-class probabilities --------------------------------
_NAMES = {c.lower(): c for c in CLASSES}
_NAMES["not_assessable"] = NOT_ASSESSABLE


def _token_class(tok: str):
    """A candidate value token -> class: it must be a prefix (>= 2 chars) of exactly ONE
    class name, else it is ambiguous ('no' -> None or not_assessable) and ignored."""
    t = tok.strip().strip('"').strip().lower()
    if len(t) < 2:
        return None
    hits = [v for k, v in _NAMES.items() if k.startswith(t)]
    return hits[0] if len(hits) == 1 else None


def value_logprobs(lp_content):
    """-> ({class: logp}, floor, value token) at the token that starts the injury value,
    i.e. the first token after the text `"injury": "`. None if not found."""
    text = ""
    for i, t in enumerate(lp_content):
        if text.rstrip().endswith('"injury":') and t["token"].strip() == '"':
            nxt = lp_content[i + 1] if i + 1 < len(lp_content) else None
            if nxt is None:
                return None
            out, floor = {}, min(a["logprob"] for a in nxt["top_logprobs"])
            for a in nxt["top_logprobs"]:
                c = _token_class(a["token"])
                if c is None:
                    continue
                # several spellings of one class ("None", " None", "none") -> sum
                out[c] = (math.log(math.exp(out[c]) + math.exp(a["logprob"]))
                          if c in out else a["logprob"])
            return out, floor, nxt["token"]
        text += t["token"]
    return None


def answer_probs(lp_content, T):
    """Answer logprobs -> calibrated 5-class distribution at the injury value token
    (softmax(logp / T), renormalized over CLASSES), or None if that token is not found."""
    vl = value_logprobs(lp_content) if lp_content else None
    if not vl or not vl[0]:
        return None
    lp, fl = vl[0], vl[1]
    z = {c: lp.get(c, fl) / T for c in CLASSES}
    m = max(z.values())
    e = {c: math.exp(v - m) for c, v in z.items()}
    s = sum(e.values())
    return {c: e[c] / s for c in CLASSES}
