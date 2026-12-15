"""Casualty-level score of Qwen LoRA adapters on PRE-SEGMENTED galleries (no Sapiens
needed on this machine): built for the cloud training VM, to compare training runs on the real
test sets without pulling weights.

items.jsonl rows (make with --make-items on the Spark, which runs Sapiens2 there):
    {"set", "video_id", "frame_index", "image" (relative to the items dir), "polygons"}
For every adapter: Qwen answers each region of each crop ([full, dimmed] -- exactly
deploy_qwen.py's HF path), frames -> verdict -> evidence_agg.score vs each set's ground truth.
Verdict (--decide, default conf since 2026-10-13): conf = the class with the highest mean
calibrated probability over the frames (deploy_qwen.py --decide conf, trauma_pipeline.py's
default); vote = infer.aggregate(plurality, --none-weight). Both are always computed: the
other rule is stored under "<set>|vote" or "<set>|conf".

  # Spark: segment galleries -> items dir
  python eval_casualty_qwen.py --make-items OUT_DIR \
      --gallery test=results_final_sapiens2ft/gallery --gallery fcb=sens/fcb_src
  # VM: score adapters
  python eval_casualty_qwen.py --items OUT_DIR --gt test=test_gt.csv --gt fcb=fcb_gt.csv \
      --adapters runs/qwen_aug/epoch0 runs/qwen_aug/epoch1 ... --out scores.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import time

import torch
from PIL import Image

import prompts as P
import region_views as RV
import infer
import evidence_agg as EA
from qwen_train import to_qwen_messages, parse_injury, parse_answer


def make_items(out, galleries, sapiens_model, min_conf, min_region):
    from sapiens_regions import SapiensRegions
    seg = SapiensRegions(sapiens_model, min_conf=min_conf, min_region_frac=min_region)
    os.makedirs(out, exist_ok=True)
    n = 0
    with open(os.path.join(out, "items.jsonl"), "w") as f:
        for name, gdir in galleries:
            man = os.path.join(gdir, "gallery_manifest.jsonl")
            base = os.path.dirname(os.path.abspath(man))
            for line in open(man):
                e = json.loads(line)
                src = e["image"] if os.path.exists(e["image"]) else \
                    os.path.join(base, e["video_id"], os.path.basename(e["image"]))
                rel = os.path.join(name, e["video_id"], os.path.basename(src))
                os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                shutil.copy(src, os.path.join(out, rel))
                polys = seg.predict(Image.open(src).convert("RGB"))
                f.write(json.dumps({"set": name, "video_id": e["video_id"],
                                    "frame_index": e.get("frame_index"), "image": rel,
                                    "polygons": polys}) + "\n")
                n += 1
    print(f"[items] {n} crops -> {out}/items.jsonl")


class Qwen:
    def __init__(self, base, max_pixels, dtype="bfloat16"):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(base)
        self.proc.image_processor.size = {"shortest_edge": 56 * 56, "longest_edge": max_pixels}
        self.proc.tokenizer.padding_side = "left"
        self.base = Qwen3_5ForConditionalGeneration.from_pretrained(
            base, dtype=getattr(torch, dtype), attn_implementation="sdpa").cuda().eval()
        self.model = None

    def load(self, adapter):
        from peft import PeftModel
        # load the new adapter under a fresh name BEFORE deleting the old one: PEFT
        # refuses to delete the only/active adapter ("specify at least one adapter")
        self.n = getattr(self, "n", 0) + 1
        name = f"a{self.n}"
        if self.model is None:
            self.model = PeftModel.from_pretrained(self.base, adapter, adapter_name=name)
        else:
            self.model.load_adapter(adapter, adapter_name=name)
            self.model.set_adapter(name)
            self.model.delete_adapter(f"a{self.n - 1}")
        self.model.set_adapter(name)
        self.model.eval()

    def _yes_no_ids(self):
        if not hasattr(self, "_yn"):
            tok = self.proc.tokenizer
            yes, no = [], []
            for i in range(len(tok)):
                c = EA._yes_no(tok.decode([i]))
                (yes if c == "yes" else no if c == "no" else []).append(i)
            self._yn = (torch.tensor(yes), torch.tensor(no))
        return self._yn

    @torch.no_grad()
    def p_yes(self, jobs, bs=16):
        """Frame checker. jobs: [(region, full, dark, claim)] -> [P(yes)] read at the
        generated yes/no token (renormalized over all yes/no spellings)."""
        yes_ids, no_ids = self._yes_no_ids()
        yn = set(yes_ids.tolist()) | set(no_ids.tolist())
        out = []
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            texts = [self.proc.apply_chat_template(to_qwen_messages(r, None, c), tokenize=False,
                                                   add_generation_prompt=True,
                                                   enable_thinking=False) for r, _, _, c in chunk]
            imgs = [im for _, f, d, _ in chunk for im in (f, d)]
            enc = self.proc(text=texts, images=imgs, return_tensors="pt",
                            padding=True).to("cuda")
            g = self.model.generate(**enc, max_new_tokens=12, do_sample=False,
                                    output_scores=True, return_dict_in_generate=True)
            seq = g.sequences[:, enc["input_ids"].shape[1]:]
            for b in range(len(chunk)):
                p = None
                for t, tid in enumerate(seq[b].tolist()):
                    if tid in yn:
                        pr = g.scores[t][b].float().softmax(-1)
                        py, pn = pr[yes_ids.to(pr.device)].sum(), pr[no_ids.to(pr.device)].sum()
                        p = float(py / (py + pn))
                        break
                if p is None:          # no yes/no token: fall back to the parsed text
                    a = parse_answer(self.proc.decode(seq[b], skip_special_tokens=True))
                    p = 1.0 if a == "yes" else 0.0 if a == "no" else 0.5
                out.append(p)
        return out

    def _logprobs(self, scores, gen, b, k=20):
        """generate() scores -> the vLLM `logprobs.content` list for sequence b
        (deploy_qwen.HFBackend._logprobs, top 20 like the vLLM path)."""
        tok, eos = self.proc.tokenizer, self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        out = []
        for t, sc in enumerate(scores):
            lsm = torch.log_softmax(sc[b].float(), -1)
            tid = int(gen[b, t])
            v, ix = lsm.topk(k)
            out.append({"token": tok.decode([tid]), "logprob": float(lsm[tid]),
                        "top_logprobs": [{"token": tok.decode([int(i)]), "logprob": float(x)}
                                         for x, i in zip(v.tolist(), ix.tolist())]})
            if tid in eos:
                break
        return out

    @torch.no_grad()
    def answer(self, jobs, bs=16, T=None):
        """jobs: [(region, full, dark)] -> [injury], or with T [(injury, probs)] where probs
        is the calibrated 5-class distribution at the injury value token (None if absent)"""
        out = []
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            texts = [self.proc.apply_chat_template(to_qwen_messages(r, None), tokenize=False,
                                                   add_generation_prompt=True,
                                                   enable_thinking=False) for r, _, _ in chunk]
            imgs = [im for _, f, d in chunk for im in (f, d)]
            enc = self.proc(text=texts, images=imgs, return_tensors="pt",
                            padding=True).to("cuda")
            g = self.model.generate(**enc, max_new_tokens=64, do_sample=False,
                                    output_scores=T is not None, return_dict_in_generate=True)
            gen = g.sequences[:, enc["input_ids"].shape[1]:]
            for b, d in enumerate(self.proc.batch_decode(gen, skip_special_tokens=True)):
                inj = parse_injury(d)
                inj = inj if inj in P.INJURY_SET else P.NOT_ASSESSABLE
                if T is None:
                    out.append(inj)
                else:
                    out.append((inj, EA.answer_probs(self._logprobs(g.scores, gen, b), T)))
        return out


class Ensemble:
    """--ensemble: several adapters on one base answer every region, like deploy with one
    vLLM engine per model: label = majority over models (tie -> first model, as
    trauma_pipeline._model_vote), probs = mean over models."""

    def __init__(self, q, adapters):
        self.q, self.adapters = q, adapters

    def answer(self, jobs, bs=16, T=None):
        per_model = []
        for ad in self.adapters:
            self.q.load(ad)
            print(f"[ensemble] {ad}", flush=True)
            per_model.append(self.q.answer(jobs, bs, T))
        out = []
        for answers in zip(*per_model):
            labs = [x[0] if T is not None else x for x in answers]
            c = collections.Counter(labs).most_common()
            lab = labs[0] if len(c) > 1 and c[0][1] == c[1][1] else c[0][0]
            if T is None:
                out.append(lab)
                continue
            ps = [x[1] for x in answers if x[1]]
            out.append((lab, {k: sum(p[k] for p in ps) / len(ps) for k in ps[0]} if ps else None))
        return out


def add_confidence(agg, per_frame):
    """agg[region]["conf"] = mean per-class probability over the frames that VOTED on the
    region (deploy_qwen.add_confidence)."""
    for region, a in agg.items():
        ps = [f["regions"][region]["probs"] for f in per_frame
              if f["regions"].get(region, {}).get("probs")
              and f["regions"][region].get("injury") in P.INJURY_SET]
        if ps:
            a["conf"] = {c: round(sum(p[c] for p in ps) / len(ps), 3) for c in EA.CLASSES}


def score_items(q, items, root, gts, bs=16, ver=None, thresholds=(), ver_prompt="v1",
                none_weight=1.0, decide="conf", conf_temp=3.0, frames_out=None):
    jobs, keys = [], []
    for k, it in enumerate(items):
        full = Image.open(os.path.join(root, it["image"])).convert("RGB")
        for r in P.REGIONS:
            poly = (it["polygons"] or {}).get(r)
            if poly and len(poly) >= 3:
                jobs.append((r, full, RV.darken_outside_polygon(full, poly)))
                keys.append((k, r))
    out = q.answer(jobs, bs, conf_temp)
    ans = [inj for inj, _ in out]
    per = collections.defaultdict(dict)
    for (k, r), (inj, pr) in zip(keys, out):
        per[k][r] = {"injury": inj, "visibility": "visible"}
        if pr:
            per[k][r]["probs"] = pr
    if frames_out:          # per-frame answers + probabilities, for offline re-scoring
        with open(frames_out, "w") as f:
            for k, it in enumerate(items):
                f.write(json.dumps({"set": it["set"], "video_id": it["video_id"],
                                    "image": it["image"], "regions": per.get(k, {})}) + "\n")
    variants = {"": per}
    if ver is not None:
        # frame checker: every injury claim gets P(yes); below a threshold the frame's
        # claim is vetoed to None before the vote (deploy_qwen.py --verify-urls)
        cl = [j for j, a in enumerate(ans) if a in P.VERIFY_CLAIMS]
        cur = P.PROMPT_VERSION
        P.set_prompt_version(ver_prompt)
        py = ver.p_yes([(*jobs[j], ans[j]) for j in cl], bs)
        P.set_prompt_version(cur)
        print(f"[verify] {len(cl)} injury claims checked; P(yes) < 0.5 for "
              f"{sum(p < 0.5 for p in py)}", flush=True)
        for t in thresholds:
            # deploy_qwen: conf mixed toward None by 1 - P(yes); below t the vote is vetoed
            pv = collections.defaultdict(dict, {k: {r: dict(x) for r, x in v.items()}
                                                for k, v in per.items()})
            for j, p in zip(cl, py):
                k, r = keys[j]
                if pv[k][r].get("probs"):
                    pv[k][r]["probs"] = {c: p * v + (1 - p) * (c == "None")
                                         for c, v in pv[k][r]["probs"].items()}
                if p < t:
                    pv[k][r]["injury"] = "None"
            variants[f"|verify@{t:g}"] = pv
    res = {}
    for (name, gt), (suffix, per) in ((g, v) for g in gts.items() for v in variants.items()):
        frames = collections.defaultdict(list)
        sets = set(name.split("+"))            # "cas+new15" = both sets scored together
        for k, it in enumerate(items):
            if it["set"] in sets:
                frames[it["video_id"]].append({"regions": per.get(k, {})})
        for rule in (decide, "vote" if decide == "conf" else "conf"):
            aggs = {v: infer.aggregate(f, "plurality", none_weight) for v, f in frames.items()}
            if rule == "conf":
                for v, a in aggs.items():
                    add_confidence(a, frames[v])
                    EA.decide_by_conf(a)
            s = EA.score(aggs, gt)
            acc, _ = EA.acceptable_total(aggs, gt)
            key = name + suffix + ("" if rule == decide else f"|{rule}")
            res[key] = {"macro_f1": round(s["macro_f1"], 4), "f1": s["f1"],
                        "recall": s["recall"], "missed": s["injuries_missed"],
                        "healthy_flagged": s["healthy_flagged"], "casualties": len(aggs),
                        "acceptable": acc, "decide": rule}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-items", default=None, metavar="OUT_DIR")
    ap.add_argument("--gallery", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--sapiens-model",
                    default=os.path.expanduser("../weights/sapiens2_regions_all/best"))
    ap.add_argument("--sapiens-min-conf", type=float, default=0.85)
    ap.add_argument("--sapiens-min-region", type=float, default=0.005)
    ap.add_argument("--items", default=None)
    ap.add_argument("--gt", action="append", default=[], metavar="NAME=CSV")
    ap.add_argument("--adapters", nargs="+", default=[])
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B",
                    help="base model the adapters were trained on (staged SFT stage B / GRPO: "
                         "the merged model dir they started from)")
    ap.add_argument("--verifier", default=None,
                    help="frame-checker adapter (qwen_train.py --task verify): also score every "
                         "adapter with unsupported injury claims vetoed, at --verify-thresholds")
    ap.add_argument("--verifier-base", default=None, help="default: --base")
    ap.add_argument("--verify-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--max-pixels", type=int, default=12 * 448 * 448)
    ap.add_argument("--none-weight", type=float, default=1.0,
                    help="frame vote: a None frame counts this much of an injury frame "
                         "(deploy_qwen.py default is 0.6; 1.0 = plain plurality, the old evals)")
    ap.add_argument("--decide", choices=["conf", "vote"], default="conf",
                    help="verdict rule of the main scores: conf (default since 2026-10-13) = class "
                         "with the highest mean probability over the frames; vote = frame vote "
                         "with --none-weight (all evals before 2026-10-13). The other rule is "
                         "also stored, under '<set>|vote' / '<set>|conf'")
    ap.add_argument("--conf-temp", type=float, default=3.0,
                    help="calibration temperature of the per-frame probabilities")
    ap.add_argument("--ensemble", action="store_true",
                    help="score all --adapters together as ONE ensemble (majority label, mean "
                         "probabilities), like serving each on its own vLLM engine")
    ap.add_argument("--frames-out", default=None, metavar="DIR",
                    help="also write every adapter's per-frame answers + probabilities to "
                         "DIR/<adapter path>.frames.jsonl (offline re-scoring)")
    ap.add_argument("--out", default=None, help="json file; results are appended per adapter")
    ap.add_argument("--bs", type=int, default=16, help="regions per generate() batch")
    a = ap.parse_args()
    if os.environ.get("GPU_MEM_FRACTION"):          # parallel lanes on one GPU (run_sft_grpo.sh)
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRACTION"]))

    if a.make_items:
        make_items(a.make_items, [g.split("=", 1) for g in a.gallery], a.sapiens_model,
                   a.sapiens_min_conf, a.sapiens_min_region)
        return
    items = [json.loads(l) for l in open(os.path.join(a.items, "items.jsonl"))]
    gts = {n: infer.load_gt(p) for n, p in (g.split("=", 1) for g in a.gt)}
    # extra test sets dropped into the items dir later (no relaunch needed):
    # extra_gt.json = {"new15": "path.csv", "cas+new15": "path.csv"}
    ej = os.path.join(a.items, "extra_gt.json")
    if os.path.isfile(ej):
        for n, p in json.load(open(ej)).items():
            gts.setdefault(n, infer.load_gt(p))
        print(f"[eval] extra test sets from {ej}: {list(json.load(open(ej)))}", flush=True)
    q = Qwen(a.base, a.max_pixels)
    ver, ver_prompt = None, "v1"
    if a.verifier:
        ver = Qwen(a.verifier_base or a.base, a.max_pixels)
        ver.load(a.verifier)
        vj = os.path.join(os.path.dirname(os.path.abspath(a.verifier)), "args.json")
        ver_prompt = json.load(open(vj)).get("prompt", "v1") if os.path.isfile(vj) else "v1"
        print(f"[eval] frame checker {a.verifier} (prompt {ver_prompt}), thresholds "
              f"{a.verify_thresholds}", flush=True)
    if a.frames_out:
        os.makedirs(a.frames_out, exist_ok=True)
    allres = json.load(open(a.out)) if a.out and os.path.exists(a.out) else {}
    runs = [("ens:" + "+".join(a.adapters), a.adapters)] if a.ensemble else \
        [(ad, [ad]) for ad in a.adapters]
    for ad, members in runs:
        t0 = time.time()
        q.load(members[0])
        # each adapter is scored with the prompt version it was trained with
        aj = os.path.join(os.path.dirname(os.path.abspath(members[0])), "args.json")
        targs = json.load(open(aj)) if os.path.isfile(aj) else {}
        if a.ensemble:          # members must share base, task and prompt
            for m in members[1:]:
                mj = os.path.join(os.path.dirname(os.path.abspath(m)), "args.json")
                mt = json.load(open(mj)) if os.path.isfile(mj) else {}
                if any(mt.get(k) != targs.get(k) for k in ("model", "task", "prompt")):
                    raise SystemExit(f"--ensemble: {m} differs from {members[0]} in base/task/prompt")
        trained_on = targs.get("model", "Qwen/Qwen3.5-2B")
        if os.path.abspath(os.path.expanduser(trained_on)) != os.path.abspath(
                os.path.expanduser(a.base)) and trained_on != a.base:
            raise SystemExit(f"{ad} was trained on base {trained_on}, not --base {a.base}")
        if targs.get("task", "injury") != "injury":
            raise SystemExit(f"{ad} is a --task {targs['task']} adapter; pass it as --verifier")
        P.set_prompt_version(targs.get("prompt", "v1"))
        print(f"[eval] {ad}: prompt {P.PROMPT_VERSION}", flush=True)
        res = score_items(Ensemble(q, members) if a.ensemble else q, items, a.items, gts, a.bs, ver, a.verify_thresholds, ver_prompt,
                          a.none_weight, a.decide, a.conf_temp,
                          os.path.join(a.frames_out, ad.replace("ens:", "ens__").strip("/")
                                       .replace("/", "__").replace("+", "__AND__")
                                       + ".frames.jsonl") if a.frames_out else None)
        allres[ad] = res
        print(f"[eval] {ad} ({time.time() - t0:.0f}s, decide {a.decide}): " + " | ".join(
            f"{n} macro-F1 {r['macro_f1']:.3f} missed {r['missed']} healthy-flagged "
            f"{r['healthy_flagged']} acceptable {r['acceptable']['T']}/"
            f"{r['acceptable']['T'] + r['acceptable']['F'] + r['acceptable']['M']}="
            f"{r['acceptable']['score']}" for n, r in res.items()), flush=True)
        if a.out:
            json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
