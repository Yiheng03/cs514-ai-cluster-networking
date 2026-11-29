# CS514: AI Cluster Networking

**Designing AI Training Clusters with Simulation: From GPT-3 to Mixture-of-Experts Workloads**

Fall 2026 course project by **Yiheng Fan** and **Ying Xiong**.

**Final report:** [`report/CS514_Final_Report.pdf`](report/CS514_Final_Report.pdf)
(LaTeX source in `report/`).

We reproduce the SimAI paper's GPT-3 175B bandwidth and tensor-parallelism case
studies (Figures 10 and 11(b)) with the public SimAI-Analytical simulator and
AICB workload generator, then study a DeepSeek-V2-Lite MoE training workload.

## Main results

| | Paper | Ours |
|---|---|---|
| H100 iteration time, 100/200/400 Gbit/s (s) | 2.350 / 1.703 / 1.380 | 2.349 / 1.708 / 1.388 |
| H20 iteration time, 100/200/400 Gbit/s (s) | 5.904 / 5.258 / 4.935 | 5.890 / 5.249 / 4.929 |
| H100 time saved 200→400 | 19% | 18.8% |
| H20 time saved 100→200 / 200→400 | 11% / 6% | 10.9% / 6.1% |

Only the 100 Gbit/s computation segment is calibrated; every other point is a
prediction. Figure 11(b) reproduces only in direction (see the report, Section 5.1).
For DeepSeek, the H20 200→400 Gbit/s gain is 9–10% at 4K tokens/GPU (vs. 6% for
GPT-3) and 3–7% at 16K tokens/GPU, rising as EP groups leave the host.
At the same GPU and bandwidth, growing the host from 8 to 32 GPUs helps MoE
about as much as GPT-3 (best configuration: H100 200 Gbit/s −32% vs. −29%,
H100 400 Gbit/s −16% vs. −18%, H20 200 Gbit/s −11% vs. −14%;
`results/hostsize_compare.csv`).
With the same DP overlap on both models (50% or 80% of DP and all-to-all
traffic hidden behind computation), MoE at 4K tokens/GPU still gains more from
200→400 Gbit/s than GPT-3 (H20 both-50%: 5.0–5.5% vs. 3.2%; both-80%: 2.1–2.4%
vs. 1.4%); the EP-placement trend at 16K tokens/GPU mostly disappears once the
all-to-all is hidden (`results/overlap_gain.csv`).

## Repository layout

```
proposal/              project proposal (LaTeX)
report/                final report: PDF, LaTeX source, bibliography
simtools/              shared code
  config.py            every parameter and assumption, in one place
  workloads.py         AICB generation, workload fixes, compute filling, skew
  flops.py             per-row FLOP counts (GPT-3, DeepSeek-V2-Lite)
  calibrate.py         single-point computation calibration against Fig. 10
  sim.py               run SimAI-Analytical and parse its summary
experiments/           one script per study
  fig10_bandwidth.py   calibration + Figure 10 + batch / compute / overlap sensitivity
  fig11b_tp_hostsize.py Figure 11(b) + bandwidth / compute / TP-efficiency sensitivity
  deepseek_moe.py      MoE: bandwidth x EP, host size x EP, TP control, skew, +-25% compute
  overlap_sensitivity.py MoE vs. GPT-3 bandwidth gain under DP / EP overlap
analysis/
  digitize_fig10.py    read Figure 10 bar values from the paper PDF
  digitize_fig11b.py   read Figure 11(b) bar values from the paper PDF
  memory_check.py      per-GPU model-state memory estimate
  hostsize_compare.py  MoE vs. GPT-3 host-size benefit at the same bandwidth
  make_figures.py      all report figures
data/                  digitized paper values (CSV)
results/               tidy result tables (CSV) + calibration.json
results/raw/           every SimAI-Analytical output CSV, one per run (690 runs)
figures/               report figures (PDF)
slides/                presentation (Beamer source, PDF, speaker script)
demo/                  Docker-based quick demo (see demo/README.md)
patches/               small AICB patch (DeepSeek workloads without a GPU)
third_party/SimAI/     SimAI + AICB source (git submodule)
requirements.txt       Python packages
run_all.sh             rerun every experiment and redraw every figure
```

## Where each result comes from

Figures and tables are numbered as in the final report. Figures 1 and 2 (pipeline
and network diagrams) and Tables 1, 2 and 5 are drawn in the report itself.

| Report item | Script | Output |
|---|---|---|
| Fig. 3 left, Table 3 (Figure 10 replication) | `experiments/fig10_bandwidth.py` | `results/fig10_ours.csv`, `results/calibration.json`; paper values in `data/fig10_digitized.csv` |
| Fig. 3 right, Table 7 (Figure 11(b)) | `experiments/fig11b_tp_hostsize.py` | `results/fig11b_ours.csv`, `results/fig11b_compare.csv`; paper values in `data/fig11b_digitized.csv` |
| Fig. 4 (MoE bandwidth gain, breakdown) | `experiments/deepseek_moe.py` | `results/moe_bandwidth_ep.csv`; GPT-3 reference from `results/fig10_ours.csv` |
| Fig. 5 (host size, MoE vs. GPT-3) | `analysis/hostsize_compare.py` | `results/hostsize_compare.csv`, built from `results/moe_hostsize_ep.csv`, `results/fig11b_ours.csv`, `results/fig11b_bw200_sensitivity.csv` |
| Fig. 6 (expert-load skew) | `experiments/deepseek_moe.py` | `results/moe_bandwidth_ep.csv` (`skew` > 1) |
| TP control (Section 5.4) | `experiments/deepseek_moe.py` | `results/moe_tp_control.csv` |
| Fig. 7, Table 4 (overlap) | `experiments/overlap_sensitivity.py` | `results/overlap_gain.csv`, `results/overlap_sensitivity.csv` |
| Table 6 (Figure 10 sensitivity) | `experiments/fig10_bandwidth.py` | `results/fig10_{batch,compute,overlap}_sensitivity.csv` |
| Figure 11(b) sensitivity (bandwidth, compute, TP efficiency) | `experiments/fig11b_tp_hostsize.py` | `results/fig11b_{bw100,bw200,compute,tp_efficiency}_sensitivity.csv` |
| Memory check (Section 4) | `analysis/memory_check.py` | `results/memory_check.csv` |

All figure PDFs are drawn by `analysis/make_figures.py` from these tables.

## Rerun everything

Requirements: Linux (or WSL2/Docker), `gcc`, `cmake`, Python 3 with the packages
in `requirements.txt`; `poppler-utils` only for re-digitizing.
No GPU and no PyTorch are needed.

SimAI is pinned as a submodule at `third_party/SimAI` (commit `a57d765`, AICB
submodule `23eec3c`).

```sh
git clone --recurse-submodules https://github.com/Yiheng03/cs514-ai-cluster-networking.git
cd cs514-ai-cluster-networking
git -C third_party/SimAI/aicb apply ../../../patches/aicb_no_aiob.patch
(cd third_party/SimAI && ./scripts/build.sh -c analytical)
pip install -r requirements.txt
sh run_all.sh                     # ~70 min; optional arg: paper PDF to re-digitize
```

`SIMAI_ROOT` can point to a SimAI checkout elsewhere. Run time per step: Figure 10
about 5 min, Figure 11(b) about 20 min, MoE about 15 min, overlap about 25 min (laptop CPU).

For a short check that everything builds and runs (about 5 minutes, Docker
only), see [demo/README.md](demo/README.md).

## Assumptions we made (details in `simtools/config.py` and the report)

* One NIC per GPU; 100/200/400 Gbit/s per GPU = `-nic` 12.5/25/50 GB/s; NVLink `-nv 360`.
* GPT-3: TP 8, PP 8, seq 2048, micro-batch 1, **global batch 64** (not in the paper;
  chosen to match the paper's TP time; 32–256 tested).
* Figure 11(b) bandwidth: 400 Gbit/s (H100) / 200 Gbit/s (H20), production designs.
* The distributed-optimizer parameter all-gather is placed in the DP group.
* DeepSeek-V2-Lite with its published hidden size 2048 (AICB's preset uses 10944).
* Computation = FLOPs / calibrated throughput (H100 164, H20 35 TFLOP/s).

## Presentation

`slides/slides.pdf` is the version presented on November 17, 2026, with the
speaker script in `slides/`. Two things changed after the presentation:
the host-size comparison on the takeaway slide compared MoE at 200 Gbit/s with
GPT-3 at 400 Gbit/s; at the same bandwidth the benefit is about equal
(`results/hostsize_compare.csv`), and `figures/moe_hostsize.pdf` was redrawn
for that comparison. The overlap study (`experiments/overlap_sensitivity.py`)
was added afterwards. Rebuilding `slides.tex` uses the current figures.

## References

- [SimAI paper (NSDI 2025)](https://www.usenix.org/conference/nsdi25/presentation/wang-xizheng-simai)
- [SimAI](https://github.com/aliyun/SimAI)
- [AICB](https://github.com/aliyun/aicb)
