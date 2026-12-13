# CoDEF: Compressed-Domain Evidence Fusion for Video Anomaly Detection with a Frozen VLM

Code for the IEEE Signal Processing Letters submission *CoDEF*. A frozen vision–language
model (VLM) is called only on the I-frames and on frames whose coded residual has changed
by more than a threshold since the last call; its probability is held in between and fused,
through a label-free gate, with frame- and region-level motion and coefficient evidence read
from the HEVC bitstream of every frame.

## Pipeline

| Step | Folder | Scripts |
|---|---|---|
| HM decoder patch that exports coding-unit metadata (position, size, mode, MVs, luma coefficient levels) | `00_setup` | `hm_cu_dump_patch.c`, `apply_hm_patch.py` |
| Encoding (`libx265`, medium, `keyint=min-keyint=32`, `qp=27`, `scenecut=0`), decoding and 8-px grids | `01_codec` | `clip_grids3.py` |
| Frame-level evidence `s_t`, `r_t`, reference-distance normalisation, ECDF calibration, trailing mean | `01_codec` | `v4eval.py`, `v4final.py`, `codeft_all.py` |
| Region-level evidence `m_t`, `e_t` (32×32 blocks ranked against each scene's normal training frames) | `01_codec` | `cd_feats.py` |
| Per-dataset evidence files (`cdf/nl_<ds>.npz`) | `01_codec` | `mk_nl.py` → `s1x_eval.py` |
| Frozen-VLM scoring (P(YES) from answer-token log-probabilities), 1× and 2× | `02_vlm` | `run_cue_conditions.py`, `s1x.py`, `fill1x.py` (Qwen3-VL), `gem1x.py` (Gemma-4) |
| Latency measurement (median of 8 single requests, 1× and 2×) | `02_vlm` | `tm1x.py` (Qwen3-VL), `tm1g.py` (Gemma-4) |
| Dataset loaders and runners | `03_datasets` | UBnormal `ub_*`, Avenue `av_*`, NWPU Campus `nwpu_*` |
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

Intervals are percentile intervals of a paired cluster bootstrap over whole clips
(2,000 resamples, seed 0).

## Configuration

Scripts were run on one Linux host with the layout `/home/user/vad/...`; adjust the paths at the
top of each script. Credentials are never stored in code: copy `00_setup/env.example`, fill it
in, and export the variables. Data are not redistributed; obtain UCSD Ped2, ShanghaiTech,
UBnormal, CUHK Avenue and NWPU Campus from their authors.

## License

See `LICENSE`.
