"""Read only the archived X2 attention arrays. No model or GPU required."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np


BASE = Path(__file__).resolve().parents[1] / "artifacts/fullrow_20261206_001"
SRC = BASE / "attention_x2"
OUT = BASE / "result_overview"
INK, MUTED, LOCAL, MATCH = "#132c45", "#52647a", "#df4122", "#008869"


def codes(row):
    return 4*np.roll(row, 1) + 2*row + np.roll(row, -1)


def read(item):
    with np.load(SRC / (item["quadrant"] + ".npz")) as data:
        return data["initial_rows"], data["generated_X2"], data["attention"]


def measure(item):
    rows, predicted, attn = read(item)
    prev, current = map(codes, rows)
    # A key at X1[j] is the outcome of the neighborhood centered at X0[j].
    same = current[:, None] == prev[None, :]
    # X2[j] is available only after step j.
    past = (current[:, None] == current[None, :63]) & (np.arange(64)[:, None] > np.arange(63))
    weights = attn[5, 1]
    history = (weights[:, 65:129] * same).sum(-1)
    recent = (weights[:, 129:] * past).sum(-1)
    return dict(rule=item["rule_id"], quadrant=item["quadrant"],
                L6H2_X1_mean=float(history.mean()), L6H2_X2_mean=float(recent.mean()),
                L6H2_combined_mean=float((history+recent).mean()),
                positions=[dict(column=i, pattern=f"{current[i]:03b}", prediction=int(predicted[i]),
                                matching_X1=np.flatnonzero(same[i]).tolist(),
                                L6H2_X1=float(history[i]), L6H2_X2=float(recent[i])) for i in range(64)])


def first_cell(rows, predicted, attn):
    first = attn[:, :, 0, :129]
    local = np.array([63, 0, 1])
    code = codes(rows[1])[0]
    match = np.flatnonzero(codes(rows[0]) == code)
    norm, cmap = LogNorm(1e-4, 1, clip=True), plt.get_cmap("Blues")
    fig = plt.figure(figsize=(14, 5.25))
    fig.text(.05, .917, f"预测 X₂[0]    ·    Rule 9    ·    当前邻域 {code:03b}    →    模型输出 {predicted[0]}",
             fontsize=18, weight="bold", color=INK)
    fig.text(.05, .84, "格内数字为输入值，底色越深，注意力越大", color=MUTED, fontsize=12)
    fig.text(.48, .84, "红框   X₁ 的当前邻域", color=LOCAL, fontsize=12)
    fig.text(.705, .84, f"绿框   X₀ 中 {code:03b} 对应的 X₁ 输出", color=MATCH, fontsize=12)
    stats = {}
    for k, (label, a) in enumerate([("36 个头的等权平均", first.mean((0, 1))),
                                    ("第 4 层 · 第 2 头", first[3, 1]),
                                    ("第 6 层 · 第 2 头", first[5, 1])]):
        top = .751 - k*.22
        near, hist = a[65+local], a[65+match]
        stats[label] = dict(BOS=float(a[0]), X0=float(a[1:65].sum()), X1=float(a[65:].sum()),
                            neighbors=near.tolist(), matching_X1=dict(zip(map(str, match), hist.tolist())))
        fig.text(.05, top, label, fontsize=13, weight="bold", color=INK)
        fig.text(.48, top, f"红框合计   {near.sum():.3%}", fontsize=12, color=LOCAL)
        fig.text(.705, top, f"绿框合计   {hist.sum():.3%}", fontsize=12, color=MATCH)
        ax = fig.add_axes([.08, top-.101, .89, .89*14/32/5.25])
        values = a[1:].reshape(2, 64)
        im = ax.imshow(values, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        ax.set_yticks([0, 1], ["X₀", "X₁"])
        ticks = [0, 1, 4, 8, 10, 12, 16, 18, 19, 22, 24, 28, 33, 34, 35, 40, 44, 48, 52, 56, 60, 63]
        ax.set_xticks(ticks, [str(c) if c not in (1, 19, 34) else "\n"+str(c) for c in ticks])
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        ax.set_xticks(np.arange(65)-.5, minor=True)
        ax.set_yticks([-.5, .5, 1.5], minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="#c4d3e2", lw=.5)
        ax.spines[:].set_visible(False)
        for (r, c), bit in np.ndenumerate(rows):
            ax.text(c, r, str(bit), color="white" if norm(values[r, c]) > .6 else INK,
                    fontsize=9, ha="center", va="center")
        for group, color in [(local, LOCAL), (match, MATCH)]:
            for c in group:
                ax.add_patch(Rectangle((c-.47, .53), .94, .94, fill=False, ec=color, lw=1.6,
                                       zorder=4, clip_on=False))
    fig.text(.05, .063, "单个位置的注意力权重（对数色标）", color=MUTED, fontsize=11)
    bar = fig.colorbar(im, cax=fig.add_axes([.34, .075, .59, .021]), orientation="horizontal")
    bar.set_ticks([1e-4, 1e-3, 1e-2, .1, 1], labels=["≤0.01%", "0.1%", "1%", "10%", "100%"])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    fig.savefig(OUT / "x2_first_square.png", dpi=160)
    plt.close(fig)
    return stats


def full_row(attn):
    fig = plt.figure(figsize=(14, 6.4))
    fig.text(.07, .923, "第 4 层 · 第 2 头     |     每预测一格，注意力如何移动", fontsize=18, color=INK, weight="bold")
    fig.text(.07, .86, "每一横行是一次预测，包含所有可见位置，权重合计 100%。灰色区域是还没有生成的格子。", color=MUTED, fontsize=12)
    ax = fig.add_axes([.07, .17, .9, .9*14/3/6.4])
    z = np.ma.masked_where(np.arange(192)[None, :] > 128+np.arange(64)[:, None], attn[3, 1])
    im = ax.imshow(z, origin="lower", interpolation="nearest", aspect="equal",
                   cmap=plt.get_cmap("magma").with_extremes(bad="#e7edf3"), norm=LogNorm(1e-5, 1, clip=True))
    for edge in [.5, 64.5, 128.5]:
        ax.axvline(edge, color="#31d8ec", lw=1, ls="--")
    ax.set_xticks([0, 16, 32, 48, 65, 81, 97, 113, 129, 145, 161, 177, 191],
                  ["BOS", "X₀[15]", "X₀[31]", "X₀[47]", "X₁[0]", "X₁[16]", "X₁[32]", "X₁[48]",
                   "X₂[0]", "X₂[16]", "X₂[32]", "X₂[48]", "X₂[62]"])
    ax.set_yticks([0, 8, 16, 24, 32, 40, 48, 56, 63])
    ax.set_ylabel("正在预测的 X₂ 列号", fontsize=12)
    ax.tick_params(length=0, colors=MUTED, pad=5)
    ax.spines[:].set_visible(False)
    fig.text(.07, .051, "注意力权重（对数色标）", color=MUTED, fontsize=11)
    bar = fig.colorbar(im, cax=fig.add_axes([.29, .062, .64, .018]), orientation="horizontal")
    bar.set_ticks([1e-5, 1e-4, 1e-3, 1e-2, .1, 1], labels=["≤0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    fig.savefig(OUT / "x2_l4h2_full.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    OUT.mkdir(exist_ok=True)
    items = json.loads((SRC / "summary.json").read_text())
    sample = next(s for s in items if s["quadrant"] == "test_rule_test_state")
    rows, predicted, attn = read(sample)
    stats = first_cell(rows, predicted, attn)
    full_row(attn)
    result = dict(first_bit=stats, cases=[measure(s) for s in items])
    (OUT / "x2_pattern_attention.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
