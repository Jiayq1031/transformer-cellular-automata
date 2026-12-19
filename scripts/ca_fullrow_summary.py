"""Rebuild the 200-case full-row baseline tables and plots from saved predictions."""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from ca.prediction_store import unpack_binary_grid

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/fullrow_20261206_001"
EVAL = BASE / "fullrow_baseline/eval_quadrants_200"
OUT = ROOT / "results"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
GROUPS = {
    "A": ("train_rule_train_state", "已见规则 · 已见初态", "#2462ae"),
    "B": ("train_rule_test_state", "已见规则 · 未见初态", "#00947a"),
    "C": ("test_rule_train_state", "未见规则 · 已见初态", "#d2690b"),
    "D": ("test_rule_test_state", "未见规则 · 未见初态", "#a44898"),
}
INK = "#142d47"


def write_csv(name, rows):
    with (TABLES / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measure(record, group):
    grid, pred, tf = (unpack_binary_grid(record[k]) for k in
                      ("ground_truth_grid", "predicted_rows", "teacher_predicted_rows"))
    assert grid.shape == (1024, 64) and pred.shape == tf.shape == (1022, 64)
    prev = np.concatenate((grid[1:2], pred[:-1]))
    codes = 4*np.roll(prev, 1, axis=1) + 2*prev + np.roll(prev, -1, axis=1)
    wrong = pred != grid[2:]
    violated = pred != ((record["rule_id"] >> codes) & 1)
    idx = np.flatnonzero(wrong)
    assert np.array_equal(idx[:1], np.flatnonzero(violated)[:1])
    pos = int(idx[0]) if idx.size else None
    sample = dict(group=group, rule=record["rule_id"], seed=record["seed_id"],
                  first_row=None if pos is None else pos//64+2,
                  first_column=None if pos is None else pos%64,
                  correct_prefix_bits=wrong.size if pos is None else pos,
                  wrong_cells=int(wrong.sum()), violations=int(violated.sum()))
    counts = np.stack([x.sum(1) for x in (wrong, violated, tf != grid[2:],
                                         wrong & ~violated, ~wrong & violated)])
    return sample, counts


def aggregate(group, counts):
    n = len(counts)
    cumul = counts.cumsum(axis=2)
    wrong, violations, teacher, propagation, compensating = cumul.sum(axis=0)
    failed = (cumul[:, 0] > 0).sum(axis=0)
    bad_rows = (counts[:, 0] > 0).sum(axis=0).cumsum()
    series = []
    for i in range(counts.shape[-1]):
        cells = n * (i+1) * 64
        series.append(dict(group=group, row=i+2, total_rows=i+3, n=n, predicted_cells=cells,
                           wrong_cells=wrong[i], wrong_per_sample=wrong[i]/n,
                           cell_error_rate=wrong[i]/cells, cell_accuracy=1-wrong[i]/cells,
                           row_accuracy=1-bad_rows[i]/(n*(i+1)), exact=n-failed[i],
                           exact_rate=1-failed[i]/n, ever_failed=failed[i], ever_failed_rate=failed[i]/n,
                           violations=violations[i], violations_per_sample=violations[i]/n,
                           violation_rate=violations[i]/cells, propagation_only=propagation[i],
                           compensating=compensating[i], teacher_wrong=teacher[i],
                           teacher_accuracy=1-teacher[i]/cells))
    return series


def plot_cumulative(series):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4))
    fig.subplots_adjust(top=.82, bottom=.095, left=.079, right=.972, wspace=.20, hspace=.41)
    fig.text(.037, .933, "随着上下文增长，错误怎样累积？", fontsize=20, weight="bold", color=INK)
    fig.text(.966, .936, "每组 50 条轨迹   /   虚线为训练最长行数", ha="right", color="#53667a", fontsize=11)
    charts = [("wrong_per_sample", "每条轨迹平均累计错格数"),
              ("cell_error_rate", "累计错格数占所有已预测格子的比例"),
              ("violations_per_sample", "每条轨迹平均累计违反规则的格数"),
              ("ever_failed_rate", "截至该行至少错过一次的样本占比")]
    for ax, (key, title) in zip(axes.flat, charts):
        ax.set_title(title, loc="left", pad=10, color=INK, fontsize=13, weight="bold")
        ax.axvline(256, ls="--", color="#8395aa", lw=1.25)
        for label, (_, name, color) in GROUPS.items():
            data = series[label]
            ax.plot([r["total_rows"] for r in data], [r[key] for r in data], lw=1.85,
                    color=color, label=f"{label}  {name}", drawstyle="steps-post" if key=="ever_failed_rate" else "default")
        ax.set(xlim=(2,1024), xticks=[2,128,256,384,512,640,768,896,1024], ylim=(0,None))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0) if key.endswith("rate")
                                     else StrMethodFormatter("{x:,.0f}"))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.grid(axis="y", color="#dbe3ed")
        ax.set_axisbelow(True)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=4, loc="upper center",
               bbox_to_anchor=(.5,.91), frameon=False, fontsize=11)
    fig.text(.5,.02,"总行数 T（含两行提示，统计范围从 X2 到 X(T−1)）", ha="center", color=INK, fontsize=11)
    fig.savefig(FIGS / "cumulative.png", dpi=160)
    plt.close(fig)


def plot_first(samples):
    err = [r for r in samples if r["first_row"] is not None]
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 6.7))
    fig.subplots_adjust(top=.81, left=.07, right=.97, bottom=.079, hspace=.47)
    fig.text(.04,.918,"第一次出错，集中在哪些行和列？", color=INK, weight="bold", fontsize=19)
    fig.text(.04,.86,f"{len(err)} 条轨迹发生首错，每条只计一次。其余 {len(samples)-len(err)} 条至 X1023 仍全对。", color="#53667a", fontsize=11)
    rows = np.array([r["first_row"] for r in err])
    cols = np.bincount([r["first_column"] for r in err], minlength=64)
    ax, bx = axes
    bins = np.arange(0, 1025, 32)
    hist = np.histogram(rows, bins)[0]
    ax.bar(bins[:-1], hist, width=30, align="edge", color="#3b78ad")
    ax.axvline(256, color="#b95321", ls="--", lw=1.5)
    ax.text(245, .88*hist.max(), "X256", ha="right", color="#b95321")
    ax.text(530, .72*hist.max(), f"首错中位行  X{int(np.median(rows))}     /     X256–X383  共 {sum((rows>=256)&(rows<=383))} 条", color=INK, fontsize=12)
    ax.set(xticks=np.arange(0,1025,128), xlim=(0,1024), ylabel="样本数")
    ax.set_title("首错行号   /   每 32 行一组", loc="left", fontsize=12, color=INK)
    bx.bar(np.arange(64), cols, color=["#d2690b"] + ["#3b78ad"]*62 + ["#d2690b"])
    bx.set(xticks=[0,8,16,24,32,40,48,56,63], xlim=(-1,64), ylim=(0,max(cols)*1.17), ylabel="样本数")
    for x in (0,63):
        bx.text(x, cols[x]+2, str(cols[x]), ha="center", color=INK)
    bx.text(32, max(cols)*.68, f"首尾两列共 {cols[0]+cols[63]} 条，占 {(cols[0]+cols[63])/len(err):.1%}", ha="center", fontsize=12, color=INK)
    bx.set_title("首错列号   /   橙色为周期边界两端", loc="left", fontsize=12, color=INK)
    for a in axes:
        a.spines[:].set_visible(False)
        a.tick_params(colors=INK, length=0, pad=6)
        a.grid(axis="y",color="#dbe3ed")
        a.set_axisbelow(True)
    fig.savefig(FIGS / "first_error.png", dpi=160)
    plt.close(fig)


def collect_attention():
    """Export the replay population separately from the eight complete attention traces."""
    folder = BASE / "first_error_analysis"
    probes = json.loads((folder/"first_error_attention_all/summary.json").read_text())
    replay = []
    for rec in probes:
        row = {k:rec[k] for k in ("quadrant", "rule_id", "seed_id", "first_error_row",
                                   "first_error_column", "first_error_reproduced")}
        for stage in ("early", "late"):
            row[stage+"_local"] = rec[stage]["layer4_head2_correct_neighborhood_mass"]
        row["prefix_tokens"] = rec["late"]["prefix_tokens"]
        row["recent_coverage"] = rec["late"]["recent_true_neighborhood_coverage"]
        replay.append(row)
    write_csv("l4h2_replay.csv", replay)
    cases = json.loads((folder/"first_error_heads_8.json").read_text())["cases"]
    paired = []
    for i, case in enumerate(cases):
        row = {k:case[k] for k in ("quadrant","rule_id","seed_id","first_error_row","first_error_column")}
        with np.load(folder/f"first_error_attention/case_{i}.npz") as trace:
            for stage in ("early","late"):
                w = trace[stage+"_attention"][3,1]
                for key in ("pattern", "L4H2_local", "L6H2_matching"):
                    row[stage+"_"+key] = case[stage][key]
                row[stage+"_peak_offset"] = len(w)-int(w.argmax())
                row[stage+"_peak_mass"] = float(w.max())
        paired.append(row)
    write_csv("paired_heads.csv", paired)
    shutil.copyfile(folder/"l6h2_pattern_frequency.csv", TABLES/"l6h2_pattern_frequency.csv")
    for image in [folder/"first_error_attention_rows.png", folder/"l6h2_pattern_frequency.png",
                  BASE/"result_overview/x2_first_square.png", BASE/"result_overview/x2_l4h2_full.png",
                  BASE/"fullrow_baseline/loss_curve.png"]:
        shutil.copyfile(image, FIGS/image.name)


def main():
    for path in (TABLES, FIGS):
        path.mkdir(parents=True,exist_ok=True)
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    old = json.loads((EVAL/"summary.json").read_text())
    samples, data, series = [], [], {}
    for group,(directory, _, _) in GROUPS.items():
        with (EVAL/directory/"predictions.jsonl").open() as handle:
            measured = [measure(json.loads(line), group) for line in handle]
        assert len(measured) == 50
        samples.extend(row for row,_ in measured)
        data.append(np.stack([a for _,a in measured]))
        series[group] = aggregate(group, data[-1])
        for t, ref in old[directory]["horizons"].items():
            row = series[group][int(t)-3]
            for k, v in [("wrong_cells","raw_wrong_bits"), ("violations","rule_violation_count"),
                         ("exact","exact_samples"), ("teacher_accuracy","teacher_forced_bit_accuracy"),
                         ("row_accuracy","row_exact_rate"), ("propagation_only","propagation_only_count"),
                         ("compensating","compensating_violation_count")]:
                assert abs(row[k]-ref[v]) < 1e-10, (group,t,k)
    series["all"] = aggregate("all",np.concatenate(data))
    write_csv("first_errors.csv",samples)
    write_csv("cumulative.csv",[r for group in series.values() for r in group])
    write_csv("prefixes.csv",[s[t-3] for s in series.values() for t in (32,64,128,256,384,512,768,1024)])
    plot_cumulative(series)
    plot_first(samples)
    collect_attention()


if __name__ == "__main__":
    main()
