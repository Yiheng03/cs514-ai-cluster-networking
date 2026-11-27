"""Host-size benefit of MoE vs. GPT-3 at the same GPU type and bandwidth.

For each (GPU, per-GPU bandwidth) simulated for both models, report the
iteration-time change when the host grows from 8 to 16 and 32 GPUs:
  - per fixed configuration (DeepSeek: each EP size; GPT-3: each TP size);
  - "best": fastest configuration at each host size vs. fastest on 8-GPU hosts.
GPT-3 64-GPU hosts are dropped because the MoE sweep stops at 32.

Output: results/hostsize_compare.csv
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
HOSTS = [8, 16, 32]


def load_moe():
    """DeepSeek-V2-Lite, 1024 GPUs, TP 1: one row per (gpu, bw, EP, host)."""
    d = pd.read_csv(RES / "moe_hostsize_ep.csv")
    return pd.DataFrame({
        "model": "DeepSeek-V2-Lite", "gpu": d.gpu, "bw_gbit": d.bw_gbit,
        "config": "EP " + d.ep.astype(str), "gpus_per_host": d.gpus_per_host,
        "t_total": d.t_total})


def load_gpt3():
    """GPT-3 175B, 1024 GPUs, PP 8: one row per (gpu, bw, TP, host).

    fig11b_ours.csv uses the production bandwidths (H100 400, H20 200) and
    fig11b_bw200_sensitivity.csv reruns both GPUs at 200 Gbit/s.
    """
    main = pd.read_csv(RES / "fig11b_ours.csv")
    main["bw_gbit"] = main.gpu.map({"H100": 400, "H20": 200})
    bw200 = pd.read_csv(RES / "fig11b_bw200_sensitivity.csv").assign(bw_gbit=200)
    # H20 at 200 Gbit/s appears in both files with identical values; keep one.
    d = pd.concat([main, bw200]).drop_duplicates(["gpu", "bw_gbit", "tp", "gpus_per_host"])
    return pd.DataFrame({
        "model": "GPT-3 175B", "gpu": d.gpu, "bw_gbit": d.bw_gbit,
        "config": "TP " + d.tp.astype(str), "gpus_per_host": d.gpus_per_host,
        "t_total": d.t_total})


def compare():
    long = pd.concat([load_moe(), load_gpt3()], ignore_index=True)
    long = long[long.gpus_per_host.isin(HOSTS)]

    # Keep only (gpu, bw) pairs that both models have.
    pairs = long.groupby(["gpu", "bw_gbit"]).model.nunique()
    shared = pairs[pairs == 2].index
    long = long.set_index(["gpu", "bw_gbit"]).loc[shared].reset_index()

    keys = ["model", "gpu", "bw_gbit", "config"]
    wide = long.pivot_table(index=keys, columns="gpus_per_host", values="t_total")

    # Fastest configuration at each host size (it may differ between sizes).
    best = long.groupby(["model", "gpu", "bw_gbit", "gpus_per_host"]).t_total.min()
    best = best.unstack("gpus_per_host").assign(config="best")
    best = best.set_index("config", append=True)

    out = pd.concat([wide, best]).sort_index()
    out.columns = [f"t_host{h}" for h in out.columns]
    # Percent change vs. the 8-GPU host; NaN where a configuration does not
    # exist on 8-GPU hosts (e.g., GPT-3 TP 16).
    larger = out[[f"t_host{h}" for h in HOSTS[1:]]]
    chg = (larger.div(out["t_host8"], axis=0) - 1) * 100
    chg.columns = [f"chg_8to{h}_pct" for h in HOSTS[1:]]
    out = pd.concat([out, chg], axis=1).reset_index()
    # Order configs numerically (EP 8 before EP 16), with "best" last.
    size = pd.to_numeric(out.config.str.extract(r"(\d+)")[0]).fillna(1e9)
    return (out.assign(_size=size)
               .sort_values(["model", "gpu", "bw_gbit", "_size"])
               .drop(columns="_size"))


def main():
    out = compare()
    out.to_csv(RES / "hostsize_compare.csv", index=False)
    show = out[out.config.isin(["TP 8", "best"]) | out.model.str.startswith("Deep")]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
