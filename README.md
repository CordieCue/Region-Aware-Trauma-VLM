# Region-Aware Trauma VLM

A two-part visual trauma pipeline for casualty images. The frame extractor chooses person crops from camera or video frames; the inference pipeline segments seven body regions with a fine-tuned Sapiens2 model, asks a Qwen3.5 vision-language model about each visible region, and combines the frame readings into one injury verdict per region.

This public repository combines DGX inference adapted from an upstream vision repository with the rover frame extractor aligned to the upstream Gate-3 repository `time-optimised` commit `b8d37f5`. It excludes recorded casualty images, generated results, cached Python files, and model weights from the private source. **It is research software, not a validated medical device or a substitute for clinical assessment.**

## Architecture

```mermaid
flowchart LR
    A[Video, images, or rover camera] --> B[YOLOE person crop]
    B --> C[Small gallery across views]
    C --> D[Sapiens2 body-region polygons]
    D --> E[Full crop + darkened region view]
    E --> F[Qwen3.5 via vLLM]
    F --> G[Per-frame class probabilities]
    G --> H[Per-region verdict]
    H --> I[JSONL, score, annotated images]
```

The [frame extractor](frame_extraction_final/) can run on an Orin and publish a mini-gallery over HTTP. The [inference pipeline](finalised_pipeline/) can read a video, a saved gallery, a folder of images converted to a manifest, or the extractor's live feed. These are separate processes; the injury model is served by an OpenAI-compatible vLLM endpoint.

### Main stages

| Stage | Code | Purpose |
| --- | --- | --- |
| Person detection and gallery | [`person_detector.py`](finalised_pipeline/person_detector.py), [`gallery.py`](finalised_pipeline/gallery.py) | Select a casualty crop and retain varied views, up to eight crops by default. |
| Body regions | [`segmenter.py`](finalised_pipeline/segmenter.py) | Fine-tuned Sapiens2, eight labels: background and seven anatomical regions. Produces polygons and torso orientation. |
| Region views | [`region_view.py`](finalised_pipeline/region_view.py) | Darken everything outside the region while keeping the full crop for context. |
| Injury inference | [`prompts.py`](finalised_pipeline/prompts.py), [`qwen_backend.py`](finalised_pipeline/qwen_backend.py) | Send both images to Qwen3.5 through vLLM and read response log probabilities. The default `v1` prompt must match the served checkpoint. |
| Aggregation and scoring | [`verdict.py`](finalised_pipeline/verdict.py), [`scoring.py`](finalised_pipeline/scoring.py) | Produce one label per region and optionally compare against ground truth. |
| Rover link | [`frame_extractor.py`](frame_extraction_final/frame_extractor.py), [`obc_receiver.py`](finalised_pipeline/obc_receiver.py) | Publish and pull crop manifests and images over HTTP. |

The seven regions are Head, Torso-Front, Torso-Back, Arm-Right, Arm-Left, Leg-Right, and Leg-Left. The injury classes are None, Open, Closed, Burn, and Amputation. A region that cannot be assessed may be represented internally as `not_assessable`; by default the final reported label maps that to None. Use `--strict-na` to retain it.

## Key features

- Batch inference from video, saved crop galleries, or image folders.
- Live mini-gallery transfer from a rover-side frame extractor, with direct FCB, ROS compressed-image, V4L2, or file input.
- Optional FP4 Sapiens2 region weights and camera rotation controls on the rover side.
- Region-focused Qwen prompts with configurable confidence or vote aggregation.
- Optional labeled-case scoring and annotated output images.

## Repository layout

```text
Region-Aware-Trauma-VLM/
├── finalised_pipeline/       # DGX-side inference, scoring, live receiver
│   ├── run_trauma.py         # main CLI
│   ├── images_manifest.py    # image folder to gallery manifest
│   └── README.md             # upstream deployment notes
├── frame_extraction_final/   # Orin-side capture, crop selection, HTTP server
│   ├── frame_extractor.py
│   ├── rover_trigger.py
│   └── README.md             # upstream deployment notes
├── training/                 # Qwen3.5 SFT + GRPO and Sapiens2 segmenter training
│   ├── train_control.sh      # recipe behind the shipped weights
│   └── README.md             # recipe, files and limits
├── tests/                    # model-free smoke tests
├── MODELS.md                 # upstream model links
└── requirements.txt          # base Python dependencies
```

The component READMEs preserve upstream operational detail. Their original machine paths, IP addresses, and references to scripts outside this repository may not apply to a new setup. Use this README for the portable paths.

## Technology stack

The pipeline uses Python, PyTorch and Transformers for Sapiens2, Ultralytics YOLOE for person detection, OpenCV and Pillow for image processing, Requests for the vLLM API, and NumPy for array calculations. The optional live camera path uses ROS 2; the Qwen model runs in a separate vLLM service. Exact environment versions beyond the pinned Transformers version are not recorded in the source snapshot.

## Getting started

- Python 3.11 or newer, a PyTorch build compatible with the target GPU, and enough memory for the Sapiens2 and Qwen checkpoints.
- The packages in [`requirements.txt`](requirements.txt): NumPy, Pillow, OpenCV, Requests, safetensors, PyTorch, Transformers, and Ultralytics. The Orin's ROS 2 camera mode additionally needs `rclpy`, `sensor_msgs`, the camera driver, and a sourced ROS environment.
- A **fine-tuned eight-class Sapiens2 checkpoint**, a compatible **Qwen3.5 trauma checkpoint**, and YOLOE person weights for video or camera inputs. The checkpoints are not in this repository. [`MODELS.md`](MODELS.md) records upstream weight links; access and compatibility must be checked separately.
- An OpenAI-compatible vLLM server exposing `/v1/models` and `/v1/chat/completions` for the Qwen checkpoint. The upstream `serve_qwen35_triage.sh` launcher is not included here, so bring up your own server and pass its URL with `--vllm-urls`.

Install the base Python dependencies in an environment suited to your GPU:

```bash
git clone https://github.com/CordieCue/Region-Aware-Trauma-VLM.git
cd Region-Aware-Trauma-VLM
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The copied configs now look for local `weights/` and `data/` directories rather than an upstream developer's home directory. Both directories are ignored by Git. For inference, use `--sapiens-model` and `--yoloe-weights` to point at your actual checkpoints; `--gt none` disables ground-truth scoring.

## Run inference

Use the inference directory as the working directory because its modules use local imports:

```bash
cd finalised_pipeline
python run_trauma.py --videos /path/to/casualty.mp4 \
  --gt none --out results_example \
  --sapiens-model ../weights/sapiens2_regions_all/best \
  --yoloe-weights ../weights/yoloe-11l-seg.pt \
  --vllm-urls http://127.0.0.1:8100/v1
```

For an existing crop gallery, pass `--gallery-dir <directory-with-gallery_manifest.jsonl>` instead of `--videos`. To make a gallery manifest from images:

```bash
python images_manifest.py /path/to/images /path/to/manifest
python run_trauma.py --gallery-dir /path/to/manifest --gt none \
  --sapiens-model ../weights/sapiens2_regions_all/best \
  --vllm-urls http://127.0.0.1:8100/v1 --out results_images
```

Images directly in the input folder count as one casualty; each subfolder counts as a separate casualty. The manifest points to the image files rather than copying them. For a quick batch smoke run, add `--limit 1`. `run_trauma.py --help` lists the gallery, confidence, prompt, and output controls. The default verdict uses mean class probability across assessable frames (`--decide conf`); `--decide vote` uses weighted frame votes.

### Live frame extraction

The Orin-side extractor supports direct FCB capture, a ROS camera topic, a V4L2 device, or a video file. A file input avoids ROS camera dependencies but still needs YOLOE weights. In `frame_extraction_final/`:

```bash
python frame_extractor.py --source file --device /path/to/clip.mp4 \
  --trigger timer --no-sapiens \
  --yoloe-weights ../weights/yoloe-11l-seg-person.pt --port 8090
```

To include Sapiens2 during crop selection, omit `--no-sapiens` and supply `--sapiens-model`. For ROS camera operation on the target machine, see the component's [`README.md`](frame_extraction_final/README.md) and `launch.sh`. The trigger and image format are described in [`frame_extractor.py`](frame_extraction_final/frame_extractor.py). With a running extractor, the inference side can pull from it:

```bash
cd ../finalised_pipeline
python run_trauma.py --obc http://<extractor-host>:8090 --gt none \
  --sapiens-model ../weights/sapiens2_regions_all/best \
  --vllm-urls http://127.0.0.1:8100/v1 --out results_live
```

Always pass the explicit extractor URL; the upstream bare `--obc` default is a site-specific address. The included `live_triage.sh` assumes the upstream DGX paths and a separate server launcher, so it needs adaptation before use on another machine.

## Outputs

`--out` contains `video_predictions.jsonl` with frame readings and per-region aggregates, `run_args.json`, `timings.json`, and annotated crops when enabled. A video run also saves a reusable gallery. When a ground-truth CSV is supplied, scoring writes `acceptable_score.json`. Live runs add per-run results and `verdict.json`. See the [inference notes](finalised_pipeline/README.md) for the detailed schema and live flow.

## Development workflow

The two components use script-local imports, so run each CLI from its own directory. Keep generated galleries, recordings, results, and model files out of Git. The source has no documented branching policy; make focused changes and add a model-free check for logic that can be verified without weights.

## Coding standards

The source has no separate coding-standard document. Keep the component boundaries, region names, and JSON output schema consistent across the extractor and inference scripts; the prompt version must match the served checkpoint.

## Testing

```bash
python -m unittest discover -s tests -v
python -m compileall -q finalised_pipeline frame_extraction_final
python finalised_pipeline/run_trauma.py --help
python frame_extraction_final/frame_extractor.py --help
```

The included smoke tests check entry-point help, prompt parsing, and a weighted verdict. They do not measure injury classification accuracy or exercise the GPU, model server, ROS camera, or rover link. Those require the omitted checkpoints, data, and hardware. Any deployment should be evaluated on labeled cases from the intended setting.

## Contributing

Open a focused pull request describing the input used, the expected stage behavior, and the test or inspection performed. Keep model weights and casualty recordings out of commits.

## License

No license file was present in the source snapshot. Public availability does not itself grant reuse rights; confirm licensing with the owners before redistributing or incorporating the code elsewhere.
