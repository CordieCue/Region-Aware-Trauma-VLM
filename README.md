# Region-Aware Trauma VLM

**Region-by-region injury assessment of a casualty from camera frames, using a body-part segmenter and a fine-tuned vision-language model.**

For each casualty, the pipeline reports one injury per body region (Head, Torso-Front, Torso-Back, Arm-Right, Arm-Left, Leg-Right and Leg-Left). Each region is given one of five classes: **None, Open, Closed, Burn or Amputation**. The pipeline works in four steps:

1. A fine-tuned **Sapiens2** model outlines the body regions.
2. A fine-tuned **Qwen3.5-2B** model judges one region at a time from two images: the full crop and a copy where everything outside that region is dimmed.
3. The model's answer probabilities are averaged over several views of the casualty.
4. That average gives one verdict per region.

The repository includes:
- **Inference:** the DGX-side code that runs the models.
- **Rover-side frame extraction:** chooses and serves the person crops.
- **Training:** the scripts that produced both models.
- **Results:** measured results on held-out casualties.
- **Worked examples:** frames from our own field testing, shown at every stage.

> [!IMPORTANT]
> This is research software built for a simulated casualty-triage challenge with mannequins and actors wearing injury makeup (moulage). It is **not** a medical device and must not be used for real clinical decisions.

![The input frame, the Sapiens2 body regions and the Qwen3.5 injury labels for a teammate lying on grass with an open wound on the right leg](examples/testing/06_lying_open_leg_wound/overview.jpg)

*Above: one of our own field tests. The input frame, the Sapiens2 body regions, and the Qwen3.5 label for each region: the open wound on the raised right leg is found, and every other visible region stays None. More in [`examples/`](examples/).*

## Contents

- [How it works](#how-it-works)
- [Examples](#examples)
- [Results](#results)
- [Known failure modes](#known-failure-modes)
- [Training](#training)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Run inference](#run-inference)
- [Outputs](#outputs)
- [Testing](#testing)
- [Provenance, privacy and licence](#provenance-privacy-and-licence)

## How it works

```mermaid
flowchart LR
    A[Video, images<br/>or rover camera] --> B[YOLOE<br/>person crop]
    B --> C[Gallery: up to 8 views,<br/>2 per side]
    C --> D[Sapiens2<br/>7 body regions]
    D --> E[Per region:<br/>full crop + dimmed copy]
    E --> F[Qwen3.5-2B<br/>via vLLM]
    F --> G[Answer log-probabilities<br/>→ 5-class probabilities]
    G --> H[Mean over views<br/>→ one verdict per region]
    H --> I[JSON, annotated images,<br/>optional score]
```

The pipeline runs as two separate processes. The [frame extractor](frame_extraction_final/) runs on the rover's Jetson Orin: it picks person crops from the camera and serves them over HTTP. The [inference pipeline](finalised_pipeline/) runs on a GPU machine (a DGX Spark upstream): it pulls crops from the rover, or reads a video, a saved gallery or a folder of images, and sends each region to Qwen3.5 through an OpenAI-compatible vLLM server.

### 1. Person crops and gallery

For video input, YOLOE finds the casualty in every 30th frame (`cov_stride`) and cuts a person crop. The gallery keeps up to **8 crops, 2 per side** of the casualty (head left, up, right and down), and drops near-duplicates and blurred frames. Several views matter because a region hidden in one view is often visible in another.

### 2. Body regions (Sapiens2)

[`segmenter.py`](finalised_pipeline/segmenter.py) runs `facebook/sapiens2-seg-0.8b`, fine-tuned to output 8 labels: background plus the 7 regions. Out of the box, Sapiens2 labels a clothed body as *clothing*; the fine-tune teaches it to label the **region under the clothing**, which is what injury assessment needs.
- **Settings:** pixels below a top-class probability of 0.85 become background, and regions smaller than 0.5% of the crop are dropped.
- **Missing regions:** a region the segmenter cannot find is *not assessable* and is reported as None.
- **Torso orientation:** the segmenter also gives the torso's direction and whether the casualty is facing front or back, so Torso-Front and Torso-Back can be told apart.

### 3. Two-view region prompt (Qwen3.5-2B)

For every region it finds, [`region_view.py`](finalised_pipeline/region_view.py) makes a second copy of the crop with everything **outside** that region's polygon dimmed. Qwen3.5 gets both images:
- **The full crop:** shows the injury in context.
- **The dimmed copy:** shows which region is being asked about.

The prompt ([`prompts.py`](finalised_pipeline/prompts.py), version `v1`) defines each class:

| Class | Definition in the prompt |
| --- | --- |
| None | No visible injury on this region |
| Open | Broken skin, laceration, penetrating trauma, active bleeding |
| Closed | Bruising, swelling or deformity with intact skin |
| Burn | Thermal, chemical or electrical burn |
| Amputation | Partial or complete loss of a limb or extremity |
| not_assessable | The region is not visible enough to judge |

Left and right always mean the **casualty's own** left and right. The model answers in JSON: `{"region", "injury", "visibility"}`. The prompt version must match the one the served checkpoint was trained with.

### 4. From answers to a verdict

[`qwen_backend.py`](finalised_pipeline/qwen_backend.py) asks vLLM for the log-probabilities of the answer tokens, not just the text. At the token where the injury class is written, it turns them into a 5-class probability distribution, calibrated with temperature 3.0. [`verdict.py`](finalised_pipeline/verdict.py) then decides each region in one of two ways:

- **`--decide conf` (default):** picks the class with the highest **mean probability** over every view in which the region was assessable.
- **`--decide vote`:** takes a frame vote, in which a None frame counts as 0.6 of an injury frame (`--none-weight`).

Averaging probabilities keeps the uncertain views from deciding the verdict on their own. For example, a region read as `Open 0.32 / None 0.62` in one view and confidently Open in two others still comes out Open.

## Examples

Every frame below comes from our own testing: team members wearing injury makeup, recorded by the rover's camera in a tent, indoors, in a garden at night and on a playing field. Each example folder has the raw frame (`input.jpg`), the Sapiens2 output (`sapiens.jpg`), the Qwen3.5 output (`qwen.jpg`), a side-by-side overview and the prediction JSON. Faces are blurred.

### Field-testing gallery

| | Example | Pipeline output |
| --- | --- | --- |
| T1 | [Sitting on the floor, tent](examples/testing/01_tent_sitting_on_floor/) | No injury; every visible region None |
| T2 | [Side view on a chair, tent](examples/testing/02_tent_side_view_on_chair/) | No injury; hidden arm and leg marked not assessable |
| T3 | [Standing, arms crossed, at night](examples/testing/03_standing_outdoors_at_night/) | No injury; regions found in low light |
| T4 | [Sitting cross-legged, eyes closed](examples/testing/04_sitting_indoors_eyes_closed/) | No injury |
| T5 | [Lying down, arm wound](examples/testing/05_lying_open_arm_wound/) | Arm-Right **Open** |
| T6 | [Lying down, leg raised](examples/testing/06_lying_open_leg_wound/) | Leg-Right **Open** |

![Tent test: input, Sapiens2 regions and Qwen3.5 labels for a team member sitting on the floor](examples/testing/01_tent_sitting_on_floor/overview.jpg)

![Night test: input, Sapiens2 regions and Qwen3.5 labels for a team member standing in a garden](examples/testing/03_standing_outdoors_at_night/overview.jpg)

![Field test: input, Sapiens2 regions and Qwen3.5 labels for a team member lying with an arm wound](examples/testing/05_lying_open_arm_wound/overview.jpg)

### Injury examples

Frames where both stages are correct, out of 845 re-run frames.

| | Example | Pipeline output |
| --- | --- | --- |
| 02 | [Three open wounds, at night](examples/02_three_open_wounds_sitting/) | Arm-Right, Arm-Left and Leg-Left **Open** |
| 03 | [Shin bruise, sitting](examples/03_closed_shin_injury_sitting/) | Leg-Right **Closed** |
| 04 | [Same casualty, arm raised](examples/04_closed_shin_injury_arm_raised/) | Leg-Right **Closed**, limbs separated correctly |
| 05 | [Bandaged arm, standing](examples/05_open_arm_wound_standing/) | Arm-Right **Open**; the red shirt stays None |

![Shin bruise example: input, Sapiens2 regions and Qwen3.5 labels](examples/03_closed_shin_injury_sitting/overview.jpg)

The injury examples are the best case, not typical output: only a handful of 199 candidate frames passed both stages; [Known failure modes](#known-failure-modes) covers the rest.

## Results

### How the score works

[`scoring.py`](finalised_pipeline/scoring.py) compares each casualty's verdict with ground truth, one body area at a time:
- **True (T):** the right injury type, on either side.
- **False (F):** the wrong type, or an injury reported where there is none.
- **Missed (M):** an injury that was not reported.

The **acceptable score** is `T / (T + F + M)`, summed over all casualties. Regions that are correctly None add nothing, so the score cannot be raised by always answering None.

### Held-out casualties

These are 34 casualties never seen in training, scored with `--decide conf`:

| Model | Score | T / F / M |
| --- | ---: | --- |
| **Shipped:** SFT, then 20 GRPO steps | **0.575** | 27 / 15 / 5 |
| Backup: SFT, then 80 GRPO steps | 0.543 | 25 / 14 / 7 |
| Box-view variant (both images cropped to the region), 60 GRPO steps | 0.533 | 24 / 10 / 11 |
| Hard negatives and a doubled false-alarm penalty | 0.512 | 22 / 13 / 8 |
| Hard negatives, false-alarm penalty and zoomed view | 0.471 | 24 / 18 / 9 |

The box-view variant gave the fewest false alarms (10, against 15), but missed more than twice as many injuries (11, against 5). None of the attempted fixes beat the shipped model.

### Effect of each training stage

These are the same 34 casualties, scored after each stage:

| Checkpoint | Score |
| --- | ---: |
| SFT, epoch 1 | 0.509 |
| SFT, epoch 2 | 0.548 |
| SFT, epoch 3 | 0.524 |
| GRPO from SFT epoch 1, step 20 (**shipped**) | **0.574** * |
| GRPO, step 40 | 0.500 |
| GRPO, step 60 | 0.477 |
| GRPO, step 80 (backup) | 0.543 |

\* 0.575 in the later comparison above; the small difference comes from separate evaluation runs.

All checkpoints fall between 0.48 and 0.57, a spread of only a few regions across 34 casualties. GRPO's best step is the best checkpoint, but the gain over SFT is small and not monotonic. The shipped model was picked for its held-out score; on the rover recordings below, the backup scores as well or better.

### Rover recordings

These are short labelled test recordings captured by the rover's camera, scored the same way:

| Recording | Shipped (step 20) | Backup (step 80) |
| --- | ---: | ---: |
| Lying casualty | 0.50 | 0.67 |
| Amputation | 0.67 | 0.67 |
| Burn | 0.25 | 0.33 |
| Amputation and burn | 0.25 | 0.33 |

Burns are the weakest class on rover footage.

## Known failure modes

The 199 candidate frames from the re-run were reviewed one by one. The most common errors were:

1. **False head alarms:** Head labelled Open, Burn or Closed on uninjured faces, in roughly 80 frames. Faces are small, often in shadow, and sometimes have glasses or stubble.
2. **Red clothing and tattoos:** read as open wounds, giving false Torso-Front or Arm Open labels.
3. **Bruise makeup labelled with the wrong class:** purple bruise moulage (Closed) is often called Open or Burn. The upstream `v2` prompt describes each class by colour and texture to address this; it is included in `prompts.py` but needs a checkpoint trained with it.
4. **Overlapping legs:** when the legs cross or bend together, Sapiens2 can miss the far leg or draw one outline over both.
5. **Blood that has spread to a nearby region:** blood running from a wound onto a healthy region can be labelled as a second wound, or a real second wound can be dismissed as spread blood.

The multi-view verdict in step 4 corrects some of these, because one view's mistake is outvoted by the others. It cannot help when the mistake is the same in every view, as with a red shirt.

## Training

[`training/`](training/) has the scripts that produced both shipped models. [`train_control.sh`](training/train_control.sh) runs the whole recipe:

| Step | What it does |
| --- | --- |
| 1. SFT | LoRA on the Qwen3.5 vision encoder and language model, plus the fully trained vision–language merger. Batch 2 × gradient accumulation 4, 3 epochs, photometric augmentation, gold region polygons |
| 2. Frame checker | A second SFT: a yes/no model that checks one claimed injury against the image. GRPO uses it as a perception reward |
| 3. Merge | The first SFT epoch (`sft/epoch0`) is merged into the base model. Later epochs answer too consistently for GRPO to learn from |
| 4. GRPO | Language-model-only LoRA, 80 steps. Rewards are class-weighted; false alarms, misses and wrong types are penalised; the advantage is computed per token; and the frame checker adds a perception term |
| 5. Ship | GRPO step 20 is merged into a standalone model that vLLM can serve |
| Segmenter | Sapiens2 fine-tuned for 20 epochs on the annotated crops, with cross-entropy plus 0.5 × Dice loss. When an image is flipped, left and right labels are swapped |

Some details:
- **Hybrid layers:** Qwen3.5-2B is a hybrid model in which 18 of its 24 layers use linear attention (Gated DeltaNet). The LoRA targets both layer types, so they are not left frozen.
- **Merged for serving:** adapters are merged before serving because vLLM cannot load LoRA on the vision encoder.
- **Upstream hardware:** training ran on one 80 GB A100, and SFT at batch 2 needs about 47 GB.

The training data is not included. See [`training/README.md`](training/README.md) for the data format, the file list and the parts of the recipe that were reconstructed.

**Earlier approach:** the team first tried a two-pass InternVL3.5 model that drew its own region polygons before judging injuries. The polygons were not reliable enough, so the design moved to a dedicated segmenter (Sapiens2) and a classifier that never predicts geometry (Qwen3.5). The InternVL code is still in `training/`, because the evaluation scripts import it.

## Repository layout

```text
Region-Aware-Trauma-VLM/
├── finalised_pipeline/       # GPU-side inference, scoring, live receiver
│   ├── run_trauma.py         # main CLI
│   ├── segmenter.py          # Sapiens2 regions and torso orientation
│   ├── region_view.py        # the dimmed second view
│   ├── prompts.py            # v1 and v2 prompts (must match the checkpoint)
│   ├── qwen_backend.py       # vLLM client, answer logprobs → class probabilities
│   ├── verdict.py            # per-region decision (conf or vote)
│   ├── scoring.py            # T / F / M acceptable score
│   ├── images_manifest.py    # image folder → gallery manifest
│   └── README.md             # upstream deployment notes
├── frame_extraction_final/   # rover-side capture, crop selection, HTTP server
│   ├── frame_extractor.py
│   ├── rover_trigger.py
│   └── README.md             # upstream deployment notes
├── training/                 # Qwen3.5 SFT + GRPO and Sapiens2 training
│   ├── train_control.sh      # recipe behind the shipped weights
│   └── README.md
├── examples/                 # worked examples and testing/ gallery (input, Sapiens2, Qwen3.5)
├── tests/                    # model-free smoke tests
├── MODELS.md                 # upstream model links
└── requirements.txt
```

The component READMEs keep upstream deployment details, such as machine paths, addresses and launchers that are not included here. Use this README for portable paths.

## Getting started

You need:
- **Python and PyTorch:** Python 3.11 or newer, and a PyTorch build for your GPU.
- **Packages:** those in [`requirements.txt`](requirements.txt), which pins `transformers==5.13.0`. For the rover's ROS 2 camera mode you also need `rclpy`, `sensor_msgs`, the camera driver and a sourced ROS environment.
- **Checkpoints:** a fine-tuned 8-class Sapiens2 model, a Qwen3.5 trauma checkpoint, and YOLOE person weights for video or camera input. None are included here; [`MODELS.md`](MODELS.md) lists the upstream links, so check access and compatibility first.
- **A vLLM server:** an OpenAI-compatible server for the Qwen checkpoint, exposing `/v1/models` and `/v1/chat/completions`. Start your own and pass its URL with `--vllm-urls`.

```bash
git clone https://github.com/CordieCue/Region-Aware-Trauma-VLM.git
cd Region-Aware-Trauma-VLM
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The configs look for checkpoints in a local `weights/` folder and data in `data/`. Git ignores both.

## Run inference

Run from inside `finalised_pipeline/`, because its modules use local imports.

**From a video:**

```bash
cd finalised_pipeline
python run_trauma.py --videos /path/to/casualty.mp4 \
  --gt none --out results_example \
  --sapiens-model ../weights/sapiens2_regions_all/best \
  --yoloe-weights ../weights/yoloe-11l-seg.pt \
  --vllm-urls http://127.0.0.1:8100/v1
```

**From a folder of images.** Images directly in the folder count as one casualty, and each subfolder is a separate casualty:

```bash
python images_manifest.py /path/to/images /path/to/manifest
python run_trauma.py --gallery-dir /path/to/manifest --gt none \
  --sapiens-model ../weights/sapiens2_regions_all/best \
  --vllm-urls http://127.0.0.1:8100/v1 --out results_images
```

**Useful options:**
- `--gallery-dir <dir with gallery_manifest.jsonl>` reuses a saved gallery.
- `--limit 1` runs a quick smoke test on one casualty.
- `--decide vote` uses the frame vote instead of the mean probability.
- `--strict-na` keeps `not_assessable` in the report instead of mapping it to None.
- `--gt <csv>` scores the run against ground truth.
- `run_trauma.py --help` lists every option.

**Segmenter only**, with no Qwen needed; it prints the regions and torso orientation:

```bash
python segmenter.py <crop.jpg | folder | gallery dir> [--out dir] [--json]
```

### Live from the rover

The rover-side extractor can read the camera directly (FCB), a ROS image topic, a V4L2 device or a video file. To test without a rover, give it a file:

```bash
cd frame_extraction_final
python frame_extractor.py --source file --device /path/to/clip.mp4 \
  --trigger timer --no-sapiens \
  --yoloe-weights ../weights/yoloe-11l-seg-person.pt --port 8090
```

Then pull its crops from the GPU side. Always pass the extractor's URL explicitly:

```bash
cd ../finalised_pipeline
python run_trauma.py --obc http://<extractor-host>:8090 --gt none \
  --sapiens-model ../weights/sapiens2_regions_all/best \
  --vllm-urls http://127.0.0.1:8100/v1 --out results_live
```

To have the rover also run Sapiens2 when choosing crops, drop `--no-sapiens` and pass `--sapiens-model`. `live_triage.sh` assumes the upstream machine layout and needs adapting before use.

## Outputs

| File | Contents |
| --- | --- |
| `video_predictions.jsonl` | Per casualty: each frame's reading, and per region the verdict, the votes, the mean class probabilities and how the verdict was reached |
| `verdict.json` | Live runs only: the final injury for each region, torso facing, frame count and latency |
| `acceptable_score.json` | With `--gt`: T / F / M per casualty and in total |
| `annotated/` | Frames with region outlines and labels, as in [`examples/`](examples/) |
| `gallery/` | Video runs only: the chosen crops, reusable with `--gallery-dir` |
| `run_args.json`, `timings.json` | The settings used, and the time taken by each stage |

## Testing

```bash
python -m unittest discover -s tests -v
python -m compileall -q finalised_pipeline frame_extraction_final training
python finalised_pipeline/run_trauma.py --help
python frame_extraction_final/frame_extractor.py --help
```

These are model-free smoke tests. They check that the entry points start and that prompt parsing works, and they test the weighted verdict. They do not test accuracy, the GPU, the model server, the ROS camera or the rover link; those need the checkpoints, data and hardware. Any deployment should be evaluated on labelled cases from its own setting.

## Provenance, privacy and licence

**Provenance.** This repository has its own Git history and is not a branch of the original organisation's repository. Its parts come from different upstream sources:
- **Inference code:** adapted from the team's upstream vision repository.
- **Frame extractor:** matches the upstream Gate-3 repository, branch `time-optimised`, commit `b8d37f5`.
- **Training scripts:** the newest upstream copies, as described in [`training/README.md`](training/README.md).
- **Results:** taken from the upstream evaluation reports.

Private machine paths and addresses have been replaced with portable paths and command-line options.

**Privacy.** The only images included are the worked examples in `examples/`. Their faces are blurred, and they show mannequins or team members wearing injury makeup. Recordings, training data, galleries and model weights are not included.

**Licence.** No licence file was present in the upstream source, so no licence is granted here. Public availability does not by itself grant reuse rights: ask the rights holders before redistributing the code or using it elsewhere.

## Contributing

Open a focused pull request that says what input you used, what you expected each stage to do, and how you tested it. Keep model weights, recordings and unblurred images out of commits.
