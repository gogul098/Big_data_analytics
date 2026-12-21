"""Builds charts + summary.json for the report from the experiment JSON files.

  python make_figures.py <results_dir>      (results_dir = copy of ~/bd30_results)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
os.makedirs(OUT, exist_ok=True)

# validated categorical slots 1-3 (dataviz default palette) + neutral for the baseline
COL = {"PyTorch (no Spark)": "#8a8a8a", "TorchDistributor": "#257de0", "BigDL": "#f47230",
       "TorchDistributor + aware": "#00b894"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False})

ORDER = ["single", "tdist_w2", "bigdl_w2", "tdist_w4", "bigdl_w4", "tdist_w4_aware"]
runs = {}
for n in ORDER:
    p = os.path.join(RES, f"{n}.json")
    if os.path.exists(p):
        runs[n] = json.load(open(p))


def family(n):
    if n == "single": return "PyTorch (no Spark)"
    if n.endswith("aware"): return "TorchDistributor + aware"
    return "TorchDistributor" if n.startswith("tdist") else "BigDL"


def label(n):
    r = runs[n]
    return {"single": "Baseline (1 proc)"}.get(n, f"{family(n)}, {r['workers']} workers")


rows = []
base = runs.get("single")
base_tput = np.mean([e["img_per_s_cluster"] for e in base["epochs"]]) if base else None
target = 0.9 * base["epochs"][-1]["segm_mAP50"] if base else None
for n, r in runs.items():
    ep = r["epochs"]
    tput = float(np.mean([e["img_per_s_cluster"] for e in ep]))
    tta = next((e["cum_train_s"] for e in ep if target and e["segm_mAP50"] >= target), None)
    lo = [e.get("loopback_MB") if e.get("loopback_MB") is not None else
          (e["workers"][0].get("loopback_MB") if e.get("workers") else None) for e in ep]
    lo = [x for x in lo if x is not None]
    fwd_imb = None
    if ep[0].get("workers") and len(ep[0]["workers"]) > 1:
        fwd_imb = float(np.mean([max(w["forward_s"] for w in e["workers"]) /
                                 np.mean([w["forward_s"] for w in e["workers"]]) for e in ep]))
    data_frac = None
    if ep[0].get("workers"):
        data_frac = float(np.mean([np.mean([w["data_s"] / w["wall_s"] for w in e["workers"]]) for e in ep]))
    rows.append({
        "run": n, "label": label(n), "family": family(n), "framework": r["framework"],
        "workers": r["workers"], "partition": r["partition"], "spark": r["spark"] or "-", "torch": r["torch"],
        "epochs": len(ep), "img_per_s": tput, "speedup": tput / base_tput if base_tput else None,
        "epoch_s": float(np.mean([e["train_wall_s"] for e in ep])),
        "total_train_s": ep[-1]["cum_train_s"],
        "loopback_MB_per_epoch": float(np.mean(lo)) if lo else None,
        "loopback_MB_per_img": float(np.mean(lo)) / 1000 if lo else None,
        "final_loss": ep[-1]["mean_loss"],
        "bbox_mAP": ep[-1]["bbox_mAP"], "bbox_mAP50": ep[-1]["bbox_mAP50"],
        "segm_mAP": ep[-1]["segm_mAP"], "segm_mAP50": ep[-1]["segm_mAP50"],
        "best_segm_mAP50": max(e["segm_mAP50"] for e in ep),
        "time_to_target_s": tta, "infer_s_per_img": ep[-1]["infer_s_per_img"],
        "forward_imbalance": fwd_imb, "data_time_frac": data_frac,
        "per_epoch": [{k: e[k] for k in ("epoch", "train_wall_s", "cum_train_s", "img_per_s_cluster",
                                         "mean_loss", "bbox_mAP", "segm_mAP", "segm_mAP50")} for e in ep]})

pa_path = os.path.join(RES, "partition_analysis.json")
pa = json.load(open(pa_path)) if os.path.exists(pa_path) else None
json.dump({"target_segm_mAP50": target, "runs": rows, "partition_analysis": pa},
          open(os.path.join(OUT, "summary.json"), "w"), indent=2)

# ---- Figure 1: throughput by worker count, colour = framework
if rows:
    fig, ax = plt.subplots(figsize=(6.6, 3.2), dpi=200)
    groups = [("1", ["single"]), ("2", ["tdist_w2", "bigdl_w2"]), ("4", ["tdist_w4", "bigdl_w4", "tdist_w4_aware"])]
    x0, ticks, bw = 0, [], 0.26
    R = {r["run"]: r for r in rows}
    for g, names in groups:
        names = [n for n in names if n in R]
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * (bw + 0.02)
        for o, n in zip(offs, names):
            v = R[n]["img_per_s"]
            ax.bar(x0 + o, v, bw, color=COL[R[n]["family"]], edgecolor="white", linewidth=1)
            ax.text(x0 + o, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TXT)
        ticks.append((x0, f"{g} worker" + ("s" if g != "1" else "")))
        x0 += 1.15
    ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks])
    ax.set_ylabel("Training throughput (images / s)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fams = [f for f in COL if any(r["family"] == f for r in rows)]
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[f]) for f in fams], labels=fams,
              frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=len(fams))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_throughput.png"), facecolor="white"); plt.close()

# ---- Figure 2: accuracy vs cumulative training time (time-to-accuracy), 4-worker runs + baseline
if rows:
    fig, ax = plt.subplots(figsize=(6.6, 3.3), dpi=200)
    show = [n for n in ("single", "tdist_w4", "bigdl_w4", "tdist_w4_aware") if n in runs]
    for n in show:
        ep = runs[n]["epochs"]
        xs = [0] + [e["cum_train_s"] / 60 for e in ep]
        ys = [0] + [e["segm_mAP50"] for e in ep]
        ax.plot(xs, ys, color=COL[family(n)], lw=2, marker="o", ms=4.5, label=label(n))
        ax.text(xs[-1] + 0.6, ys[-1], label(n).replace("TorchDistributor", "TD"), fontsize=7.5,
                color=TXT, va="center")
    if target:
        ax.axhline(target, color="#999999", lw=1, ls="--")
        ax.text(0.5, target, " target (90% of baseline final)", fontsize=7.5, color=TXT2, va="bottom")
    ax.set_xlabel("Cumulative training time (min)"); ax.set_ylabel("Mask mAP@0.5 (val subset)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlim(0, max(runs[n]["epochs"][-1]["cum_train_s"] for n in show) / 60 * 1.35)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_time_to_accuracy.png"), facecolor="white"); plt.close()

# ---- Figure 3: partition imbalance default vs aware
if pa:
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), dpi=200)
    W = sorted(pa["assignment"], key=int)
    x = np.arange(len(W))
    for ax, key, title in ((axs[0], "cost_max_over_mean", "Slowest partition: % above mean cost"),
                           (axs[1], "hellinger_mean", "Class skew (mean Hellinger distance)")):
        f = (lambda v: (v - 1) * 100) if key == "cost_max_over_mean" else (lambda v: v)
        d = [f(pa["assignment"][w]["default"][key]) for w in W]
        a = [f(pa["assignment"][w]["aware"][key]) for w in W]
        ax.bar(x - 0.19, d, 0.36, color=COL["TorchDistributor"], label="Default", edgecolor="white")
        ax.bar(x + 0.19, a, 0.36, color=COL["TorchDistributor + aware"], label="Partition-aware", edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels([f"{w} workers" for w in W])
        ax.set_title(title, fontsize=8.5, color=TXT)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_partitions.png"), facecolor="white"); plt.close()

print(json.dumps([{k: r[k] for k in ("run", "img_per_s", "speedup", "segm_mAP50", "bbox_mAP",
                                      "loopback_MB_per_epoch", "time_to_target_s", "forward_imbalance")}
                  for r in rows], indent=1))
print("figures ->", OUT)
