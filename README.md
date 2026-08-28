# codef

Code for **PARSE: Bitstream Motion Cues for a Frozen Vision–Language Anomaly
Detector**.

The method takes motion evidence for a frozen VLM out of the HEVC bitstream
rather than out of pixels, and fuses it with the model's own confidence at
score level. This repository holds everything needed to reproduce the reported
numbers. Datasets and result files are not included.

## What is here

```
00_setup/        instrumented HM decoder patch and environment template
01_extract/      encode, decode and reduce a clip to per-frame codec statistics
02_vlm/          prompting, log-probability read-out, prompt sweeps
03_protocol/     DeLong test, paired clip-bootstrap, final number assembly
04_controls/     optical-flow baseline, overlay and random-seed controls
05_diagnostics/  reference-distance normalisation, coverage rule, ablations
```

## Requirements

* Python 3.8+ with `numpy`, `pillow`; `opencv-python-headless` for the optical
  flow control only
* `ffmpeg` built with `libx265`
* HM reference decoder, patched with `00_setup/hm_cu_dump_patch.c` so that it
  writes per-coding-unit data to `cu_decode_info.csv`
* An OpenAI-compatible endpoint serving a vision–language model with
  `logprobs` enabled

## Configuration

Copy `00_setup/env.example` to `.env` and fill it in. `.env` is gitignored and
must never be committed.

```
VLM_URL=https://your-endpoint/v1/chat/completions
VLM_API_KEY=...
VLM_MODEL=Qwen3-VL-30B-A3B-Instruct
```

Every script reads the key from this file or from the environment. No key is
hard-coded anywhere in the repository.

## Reproducing the main result

```bash
# 1. encode a dataset and dump coding-unit data per clip
bash 01_extract/prep_dataset.sh  <frames_root> <out_dir> 27

# 2. reduce each clip to per-frame codec statistics
python 01_extract/clip_feats.py  <cu_decode_info.csv> <out.npz>

# 3. score frames with the frozen VLM, reading p(anomaly) from token logprobs
python 02_vlm/run_cue_conditions.py \
    --segments <segments.json> --gt <ground_truth.csv> \
    --frames-root <frames> --image-scale 2.0 --prompt ped2 \
    --conditions image --out vlm.json

# 4. fuse, gate on coverage, and report AUC / AP with confidence intervals
python 05_diagnostics/misc/eval_dataset.py \
    --work <work_dir> --segments <segments.json> \
    --gt <ground_truth.csv> --vlm vlm.json
```


## License

MIT, see `LICENSE`.
