# CoDEF

Code for **CoDEF: Compressed-Domain Evidence Fusion for Video Anomaly Detection
with a Frozen VLM**.

A frozen vision–language model scores each frame for anomaly. CoDEF adds
evidence that is already in the HEVC bitstream, a reference-distance-normalised
motion-vector statistic `s_t` and a coefficient-density statistic `r_t`, and
fuses it with the VLM score at score level:

```
S_t = (0.75 p_t + g_t (0.62 c_s s_t + 0.5 r_t)) / (0.75 + g_t (0.62 c_s + 0.5))
g_t = max{ 1 - |2 p_t - 1| ,  rho (1 - p_t) },   rho = c_s * max(0, 2 kappa - 1)
```

`p_t`, `s_t`, `r_t` are 7-frame causal means; `s_t` and `r_t` are mapped through
an ECDF fitted on normal training video; `c_s` is the motion coverage; `kappa`
is the AUC with which the codec term separates the frames the VLM is confident
are anomalous (`p_t > 0.9`) from those it is confident are normal (`p_t < 0.1`),
computed on the unlabelled test stream. No labels and no training are used.

This version replaces the earlier PARSE code. Datasets, VLM scores and result
files are not included.

## Layout

The scripts were run from `/home/user/vad` and keep that layout; several of
them use absolute paths under it. `$HOME` is pointed at a helper folder
(`/home/user/vad/h`) holding symlinks to `codes/03_protocol/v4eval.py`,
`codes/03_protocol/v4final.py` and the score/feature files.

```
codes/00_setup/    HM decoder CU-dump patch (apply_hm_patch.py, hm_cu_dump_patch.c),
                   env.example
hm_parse_patch.py  builds the parse-only decoder copy (HM_PARSE_ONLY=1)
hm_parse_only.diff full source diff of that decoder, including the in-decoder
                   per-frame statistics (HM_STATS=1)
codes/01_extract/  x265 encoding (hierarchical-B, keyint 32, QP 27) and reduction
                   of the CU dump to per-frame statistics (prep_v4.py, clip_grids3.py)
codes/02_vlm/      frozen-VLM scoring, P(yes) from token log-probabilities
codes/03_protocol/ metrics, causal filtering, ECDF calibration, coverage (v4eval.py, v4final.py)
ub_run.py, ub_remote.py, ub_eval.py      UBnormal: codec features, Qwen scores, loader
av_run.py, av/av_eval.py                 CUHK Avenue: codec features, Qwen scores, loader
gemma_score.py, ub_run_gemma.py,         Gemma-4-31B scoring (Ped2/ShanghaiTech,
av_run_gemma.py, gemma/mk_gemma_variants.py   UBnormal, Avenue)
gemma/gemma_eval.py   frozen evaluator: VLM, fixed weights, CoDEF and gate variants
gemma/PREREG_T.txt    sha256 + time stamp of gemma_eval.py, recorded before the
                      Gemma ShanghaiTech/UBnormal/Avenue scores existed
codefc_all.py         ablation, QP sweep, GOP, weight/window/threshold sensitivity,
                      permutation test, all under the final gate
scene_c.py, adaptive_gate.py   per-scene vs per-deployment reliability
parse_timing2.py, parse_timing_av.py     decoder cost: full vs parse-only
```

## Requirements

* Python 3.8+ with `numpy` and `pillow`
* `ffmpeg` built with `libx265`
* HM reference decoder, patched with `codes/00_setup/apply_hm_patch.py`; the
  parse-only copy is made with `hm_parse_patch.py` (see `hm_parse_only.diff`)
* An OpenAI-compatible endpoint serving the VLM with `logprobs` enabled

## Configuration

Credentials are read at run time from local files that are never committed;
see `codes/00_setup/env.example`. No key or endpoint is hard-coded.

## Reproducing the paper

| Paper item | Command |
|---|---|
| Codec features | `python3 codes/01_extract/prep_v4.py` (Ped2, ShanghaiTech); `python3 ub_run.py codec`; `python3 av_run.py codec` |
| Qwen3-VL scores | `codes/02_vlm/run_cue_conditions.py` (Ped2, ShanghaiTech); `python3 ub_run.py vlm`; `python3 av_run.py vlm` |
| Gemma-4 scores | `bash gemma/gemma_all.sh` |
| Table I/II, Qwen3-VL | `HOME=/home/user/vad/h bash gemma/qwen_c.sh` |
| Table I, Gemma-4 | `HOME=/home/user/vad/gemma/h2 python3 gemma/gemma_eval.py ped2\|sh\|ub\|av` |
| Single cues, QP sweep (Table IV), GOP, sensitivity, permutation | `bash codefc_all.sh` |
| Per-scene reliability | `python3 scene_c.py` |
| Decoder cost (Table V) | `python3 parse_timing2.py`; `python3 parse_timing_av.py` |

Confidence intervals are paired clip-level bootstraps with 2000 resamples
(1000 for the ablation and QP runs).

In `gemma/gemma_eval.py` the rows map to the paper as follows: `ungated` is
fixed weights (`g = 1`), `CoDEF` is the uncertainty term alone, `CoDEF-R` is the
gate without `c_s`, `CoDEF-T` is a thresholded variant not used in the paper,
and `CoDEF-C` is
CoDEF.

## License

See `LICENSE`.
