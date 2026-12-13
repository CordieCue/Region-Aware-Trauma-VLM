# Trauma inference component

This directory contains the DGX-side inference code. Run commands from this directory because the scripts use local imports. The full architecture, setup, model requirements, and output schema are in the [repository README](../README.md).

## Inputs

- `run_trauma.py --videos <mp4-or-folder>`: detect a person and build a crop gallery.
- `run_trauma.py --gallery-dir <manifest-folder>`: assess a saved `gallery_manifest.jsonl`.
- `images_manifest.py <image-folder> <manifest-folder>`: create a manifest from images.
- `run_trauma.py --obc <http-url>`: pull mini-galleries from the frame extractor.

All modes require a fine-tuned Sapiens2 checkpoint and a running Qwen vLLM endpoint. Video mode also requires YOLOE weights. Use `--sapiens-model`, `--vllm-urls`, `--yoloe-weights`, `--gt none`, and `--out` to provide paths and disable scoring when no labels are present. `run_trauma.py --help` lists the remaining options.

## Modules

| File | Role |
| --- | --- |
| `config.py` | Configuration defaults and local data/weight paths |
| `person_detector.py`, `gallery.py`, `images_manifest.py` | Person crops and gallery manifests |
| `segmenter.py`, `region_view.py` | Sapiens2 polygons and focused region views |
| `prompts.py`, `qwen_backend.py`, `frame_assess.py` | Qwen requests and per-frame readings |
| `verdict.py`, `scoring.py`, `annotate.py` | Aggregation, evaluation, and overlay images |
| `trauma_pipeline.py`, `run_trauma.py` | Python API and command-line runner |
| `obc_receiver.py` | Live extractor client |
| `live_triage.sh` | Upstream DGX launcher; requires paths and `serve_qwen35_triage.sh` outside this repo |

The default verdict rule is mean class probability (`--decide conf`); `--decide vote` uses weighted frame votes. Output goes to `--out` and includes predictions, run arguments, timings, and optional annotated images. A ground-truth CSV adds an acceptable-score file.
