"""Offline check of L6H2 attention at the first error, using saved weights only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from ca.prediction_store import unpack_binary_grid

ROOT = Path(__file__).resolve().parents[1] / "artifacts/fullrow_20261206_001"
OUT = ROOT / "first_error_analysis"
SRC = OUT / "first_error_attention"


def measure(case_id, case):
    path = ROOT / "fullrow_baseline/eval_quadrants_200" / case["quadrant"] / "predictions.jsonl"
    with path.open() as f:
        rec = next(obj for obj in map(json.loads, f) if obj["rule_id"] == case["rule_id"]
                   and obj["seed_id"] == case["seed_id"])
    grid = unpack_binary_grid(rec["ground_truth_grid"])
    r, c = case["first_error_row"], case["first_error_column"]
    pred = unpack_binary_grid(rec["predicted_rows"])
    assert np.flatnonzero(pred != grid[2:])[0] == (r-2)*64 + c
    # Token zero is BOS. First eligible output token is X1[0], at index 65.
    with np.load(SRC / f"case_{case_id}.npz") as data:
        w = data["late_attention"][5, 1, 65:].astype(float)
    t, j = np.divmod(np.arange(64, 64*r+c), 64)
    assert len(t) == len(w)
    patterns = 4*grid[t-1, (j-1)%64] + 2*grid[t-1, j] + grid[t-1, (j+1)%64]
    bit = grid[t, j]
    assert np.array_equal(bit, (case["rule_id"] >> patterns) & 1)
    target = sum(
        int(grid[r-1, (c+offset)%64]) << (1-offset) for offset in (-1, 0, 1))
    # Expected weight under uniform redistribution within each (row, output bit) group.
    group = t*2 + bit
    within = np.bincount(group, weights=w)[group] / np.bincount(group)[group]
    rows = []
    for p in range(8):
        mask = patterns == p
        b = (case["rule_id"] >> p) & 1
        v = w[mask]
        rows.append(dict(rule=case["rule_id"], row=r, column=c, seed=case["seed_id"],
                         pattern=f"{p:03b}", target=f"{target:03b}", bit=b,
                         n=len(v), eligible=len(w), frequency=len(v)/len(w), mass=v.sum(),
                         mean=v.mean(), median=np.median(v), mean_over_all=v.mean()/w.mean(),
                         mean_over_same_bit=v.mean()/w[bit == b].mean(),
                         mass_over_row_bit_expectation=v.sum()/within[mask].sum()))
    return rows


def plot(groups):
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig = plt.figure(figsize=(13, 5.8))
    ink = "#142f47"
    fig.text(.035, .919, "首次出错时，L6H2 给每个历史输出格分了多少注意力？", fontsize=18, color=ink, weight="bold")
    fig.text(.035, .848, "红框标出当前需要的模式，下划线标出每行最大值。右图以该样本全部可归类输出格的平均权重为 1 倍。", fontsize=11, color=ink)
    labels = [f"R{g[0]['rule']}   X{g[0]['row']}[{g[0]['column']}]" for g in groups]
    for i, (key, title) in enumerate([("mass", "每种模式获得的总权重"), ("mean_over_all", "每次出现的平均权重 ÷ 全部输出格均值")]):
        x = [.143, .579][i]
        fig.text(x, .755, title, color=ink, fontsize=13, weight="bold")
        ax = fig.add_axes([x, .103, .39, .552])
        a = np.array([[v[key] for v in g] for g in groups])
        cmap = matplotlib.colormaps["Blues"] if i == 0 else matplotlib.colormaps["BrBG"]
        norm = matplotlib.colors.Normalize(0, 1.1) if i == 0 else TwoSlopeNorm(vmin=-.57, vcenter=1, vmax=4.4)
        ax.imshow(a, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(8), [f"{p:03b}" for p in range(8)])
        ax.xaxis.tick_top()
        ax.set_yticks(range(8), labels if i == 0 else [""]*8)
        ax.tick_params(length=0, labelsize=10, colors=ink, pad=6)
        ax.spines[:].set_visible(False)
        for r, g in enumerate(groups):
            for p, v in enumerate(a[r]):
                val = f"{v:.1%}" if i == 0 else f"{v:.2f}×"
                color = "white" if norm(v) > .72 else ink
                ax.text(p, r, val, color=color, ha="center", va="center", fontsize=10)
                if p == a[r].argmax():
                    ax.plot([p-.32,p+.32], [r+.29]*2, color=color, lw=1.7)
            ax.add_patch(Rectangle((int(g[0]["target"],2)-.47, r-.47),.94,.94,fill=False,ec="#e84330",lw=2, clip_on=False))
    fig.text(.035,.032,"只统计已有上行的可见输出格。左图保留原始 Softmax 权重，BOS 与 X₀ 未显示。数值经过四舍五入。", fontsize=10, color=ink)
    fig.savefig(OUT / "l6h2_pattern_frequency.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cases = json.loads((SRC / "summary.json").read_text())
    groups = [measure(i, case) for i, case in enumerate(cases)]
    old = json.loads((OUT / "first_error_locations_8.json").read_text())["cases"]
    with (OUT / "l6h2_pattern_frequency.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=groups[0][0].keys())
        writer.writeheader()
        for rows, previous in zip(groups, old):
            for row in rows:
                ref = previous["L6H2"]["patterns"][row["pattern"]]
                assert ref["n"] == row["n"] and np.isclose(ref["mass"], row["mass"])
            writer.writerows(rows)
            print(rows[0]["rule"], rows[0]["row"], "eligible", rows[0]["eligible"])
            for v in rows:
                if v["pattern"] in ("001", v["target"], max(rows,key=lambda x:x["mass"])["pattern"]):
                    print(v["pattern"], *(round(v[k],5) for k in ("mean_over_all","mean_over_same_bit","mass_over_row_bit_expectation")), "median_ppm",round(v["median"]*1e6,3))
    plot(groups)
