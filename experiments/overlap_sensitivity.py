"""Does the MoE bandwidth result survive computation-communication overlap?

All other experiments use SimAI's default overlap ratios of 0. SimAI-Analytical
hides a fixed fraction r of a group's communication behind computation
(exposed = (1 - r) x communication time); -ep_o applies to the EP all-to-all
and -dp_o to both the DP and the expert-DP gradient sync.

Runs, all on 8-GPU hosts with balanced expert load and calibrated compute:
  MoE    DeepSeek-V2-Lite, 1024 and 256 GPUs, EP 8-64, 200/400 Gbit/s,
         (dp_o, ep_o) in OVERLAPS
  GPT-3  175B, 1024 GPUs, 100/200/400 Gbit/s, dp_o in {0, 0.5, 0.8}
         (the dense baseline at the same DP overlap)

Outputs: results/overlap_sensitivity.csv (one row per run)
         results/overlap_gain.csv (200 -> 400 Gbit/s time saved per case)
"""

import sys
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from simtools import calibrate, config as C  # noqa: E402
import deepseek_moe as moe  # noqa: E402
import fig10_bandwidth as f10  # noqa: E402

# (dp_overlap, ep_overlap): none, EP only, DP only, both.
OVERLAPS = [(0.0, 0.0), (0.0, 0.5), (0.0, 0.8), (0.5, 0.0), (0.8, 0.0),
            (0.5, 0.5), (0.8, 0.8)]
WORLDS = (1024, 256)
BWS = (200, 400)


def run_moe(cal):
    grid = product(WORLDS, moe.EPS, C.GPU_TYPES, BWS, OVERLAPS)
    rows = [
        dict(moe.run_point(cal, world=w, ep=ep, tp=1, gps=8, bw=bw, gpu=gpu,
                           tag=f"ovl_{gpu}_ws{w}_ep{ep}_{bw}G_dp{dpo}_ep{epo}",
                           dp_overlap=dpo, ep_overlap=epo),
             dp_overlap=dpo, ep_overlap=epo)
        for w, ep, gpu, bw, (dpo, epo) in grid]
    return pd.DataFrame(rows).assign(model="DeepSeek-V2-Lite")


def run_gpt3(cal):
    header, df = f10.build(f10.GBS_MAIN)
    runs = [f10.sweep(header, df, cal, f"ovl_gpt3_dp{dpo}", dp_overlap=dpo)
               .assign(dp_overlap=dpo)
            for dpo in sorted({o[0] for o in OVERLAPS})]
    d = pd.concat(runs, ignore_index=True)
    # Same column names as the MoE rows.
    d = d.rename(columns={k: f"t_{k}" for k in
                          ["dp", "dp_ep", "tp", "ep", "pp", "bubble", "comp",
                           "exposed_comm", "total"]})
    return d.assign(model="GPT-3 175B", world=f10.GPUS, ep=0, ep_overlap=0.0,
                    tokens_per_gpu=f10.GBS_MAIN * C.GPT3_175B["seq_length"] // f10.GPUS)


def gains(runs):
    """Fraction of iteration time saved by 200 -> 400 Gbit/s, per case."""
    keys = ["model", "gpu", "world", "ep", "dp_overlap", "ep_overlap"]
    p = (runs[runs.bw_gbit.isin(BWS)]
         .pivot_table(index=keys, columns="bw_gbit", values="t_total"))
    out = p.rename(columns={200: "t_200", 400: "t_400"})
    out["saved_200_400_pct"] = (1 - out.t_400 / out.t_200) * 100
    return out.reset_index()


def main():
    cal = calibrate.load()
    runs = pd.concat([run_moe(cal), run_gpt3(cal)], ignore_index=True)
    runs.to_csv(C.SUMMARY_DIR / "overlap_sensitivity.csv", index=False)
    g = gains(runs)
    g.to_csv(C.SUMMARY_DIR / "overlap_gain.csv", index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
