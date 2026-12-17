# CoDEF: Compressed-Domain Evidence Fusion for Video Anomaly Detection with a Frozen VLM

Code for the IEEE Signal Processing Letters submission *CoDEF*. A frozen vision–language
model (VLM) is called only on the I-frames and on frames whose coded residual has changed
by more than a threshold since the last call; its probability is held in between and fused,
through a label-free gate, with frame- and region-level motion and coefficient evidence read
from the HEVC bitstream of every frame.

## Pipeline

| Step | Folder | Scripts |
|---|---|---|
| Environment template | `00_setup` | `env.example` |
| Coding-unit metadata from the HM-16.25 decoder (`cu_decode_info.csv`: POC, position, size, mode, MVs and reference indices, CBF and sum of parsed luma coefficient levels per leaf CU), the input of `clip_grids3.py` | — | decoder instrumentation not included |
| Encoding (`libx265`, medium, `keyint=min-keyint=32`, `qp=27`, `scenecut=0`), decoding and 8-px grids | `01_codec` | `clip_grids3.py` |
| Frame-level evidence `s_t`, `r_t`, reference-distance normalisation, ECDF calibration, trailing mean | `01_codec` | `v4eval.py`, `v4final.py`, `codeft_all.py` |
| Region-level evidence `m_t`, `e_t` (32×32 blocks ranked against each scene's normal training frames) | `01_codec` | `cd_feats.py` |
| Per-dataset evidence files (`cdf/nl_<ds>.npz`) | `01_codec` | `mk_nl.py` → `s1x_eval.py` |
| Frozen-VLM scoring (P(YES) from answer-token log-probabilities), 1× and 2× | `02_vlm` | `run_cue_conditions.py`, `s1x.py`, `fill1x.py` (Qwen3-VL), `gem1x.py` (Gemma-4) |
| Latency measurement (median of 8 single requests, 1× and 2×) | `02_vlm` | `tm1x.py` (Qwen3-VL), `tm1g.py` (Gemma-4) |
| Dataset loaders and runners | `03_datasets` | UBnormal `ub_*`, Avenue `av_*`, NWPU Campus `nwpu_*` (`nwpu_vlm1x.py`: 1× scoring) |
| NWPU-42: long 1080p test videos coded in 512-frame GOP-aligned segments; evidence files for the 42 scenes with a training video (one training video per scene, cross-fitted on its two temporal halves) | `03_datasets` | `nw_seg.py`, `nw_build.py`, `mk_nw.py`, `run_nw.sh` |
| Trigger, hold, gated fusion, tables and intervals | `04_paper` | see below |

## Paper tables

| Script | Produces |
|---|---|
| `04_paper/paper31.py` | shared helpers: loading, call schedule (I-frames + trigger), hold, gate, κ, clip bootstrap |
| `04_paper/paper19.py` | Table I (Qwen3-VL), Table II, paired intervals against the 1× reference |
| `04_paper/paper19g.py` | Table I (Gemma-4) against Gemma-4 at 1× |
| `04_paper/p19fast.py` | UBnormal and ShanghaiTech θ rows |
| `04_paper/sens19.py` | weight sensitivity, motion-only / coefficient-only rows |
| `04_paper/shwhy19.py` | ShanghaiTech event-boundary analysis |
| `04_paper/adapt_eval.py`, `adapt_eval_reg.py`, `adapt_diag.py`, `nl_eval.py` | schedule, hold and evaluation helpers loaded by `paper31.py` |
| `04_paper/rev1.py` | CoDEF against the held VLM on identical calls; κ variants (uncertainty only, online, whole stream, per resample) |
| `04_paper/c1x.py` | the same calls at 1× and 2× input |
| `04_paper/gnw.py`, `gap.py` | Gemma-4 on NWPU-42; AUC and AP intervals of the Gemma-4 rows |
| `04_paper/rev3.py` | κ threshold sweep, continuous ρ, two-fold κ; event-level trigger vs evenly spaced calls |
| `04_paper/gdiag.py`, `resdiag.py` | diagnostics: Gemma-4 on UBnormal; evidence saturation against frame size |
| `05_controls/eta2.py` | η with paired clip-bootstrap intervals, both VLMs, five sets |
| `05_controls/delay2.py` | triggered vs evenly spaced calls at equal budget: event recall, delay on jointly detected events (bootstrap), short events, 1% and 5% false alarms |
| `05_controls/onlinek.py` | fully online agreement κ_t (frames before t only; 0.5 until both groups hold 20 frames) |
| `05_controls/pixdiff.py`, `pixdiff2.py`, `pixtrig.py` | pixel-domain trigger control (mean absolute frame difference) at equal budget; `pixdiff2.py` streams ShanghaiTech from object storage (`S3_ENDPOINT`, `S3_BUCKET` from the environment) and UBnormal from its archive |
| `05_controls/qpgop.py` | Ped2 quantiser (22–42) and GOP (intra period 8/32, low-delay P) sensitivity |
| `05_controls/e2e.py`, `e2e_av.py` | measured end-to-end wall-clock, sequential requests, Ped2 and Avenue |
| `05_controls/rev4.py`, `gnwn.py`, `sens19nw.py`, `tmnw.py`, `tmnwg.py` | codec-only AUC and κ diagnostics; Gemma-4 and weight sensitivity on NWPU-42; NWPU latency |

Intervals are percentile intervals of a paired cluster bootstrap over whole clips
(2,000 resamples, seed 0).

## Configuration

Scripts were run on one Linux host with the layout `/home/user/vad/...`; adjust the paths at the
top of each script. Credentials are never stored in code: copy `00_setup/env.example`, fill it
in, and export the variables. Data are not redistributed; obtain UCSD Ped2, ShanghaiTech,
UBnormal, CUHK Avenue and NWPU Campus from their authors.

## License

See `LICENSE`.
