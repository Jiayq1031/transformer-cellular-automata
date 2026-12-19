"""Plot saved whole-row first-prediction attention and summarize accuracies."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np


def main():
    base=Path("artifacts/fullrow_20261206_001")
    output=base/"result_overview"
    output.mkdir(exist_ok=True)
    data=json.loads((base/"fullrow_baseline/eval_quadrants_200/summary.json").read_text())
    attention_summary=json.loads((base/"attention_x2/summary.json").read_text())
    item=next(r for r in attention_summary if r["quadrant"]=="test_rule_test_state")
    arrays=np.load(base/"attention_x2/test_rule_test_state.npz")
    attention=arrays["attention"]
    layer=item["strongest_local_head"]["layer_1based"]-1
    head=item["strongest_local_head"]["head_1based"]-1
    first_mean=attention[:,:,0,1:129].mean(axis=(0,1)).reshape(2,64)
    first_head=attention[layer,head,0,:129]
    top=np.argsort(first_head)[-8:][::-1]
    def label(position):
        if position==0:return "BOS"
        return f"X{(position-1)//64}[{(position-1)%64}]"
    item["selected_head_first_cell_neighbor_attention"]=float(first_head[[65,66,128]].sum())
    item["selected_head_first_cell_top_tokens"]=[{"token":label(int(i)),"attention":float(first_head[i])} for i in top]
    print(json.dumps(item,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    mesh=axes[0].imshow(first_mean,cmap="viridis",aspect="auto",interpolation="nearest")
    axes[0].set(title="First bit X2[0]: mean of all 36 heads",xlabel="Input cell column")
    axes[0].set_yticks([0,1],["Given X0","Given X1"])
    for column in (63,0,1):
        axes[0].add_patch(Rectangle((column-.5,.5),1,1,fill=False,edgecolor="#ef6550",linewidth=1.8))
    fig.colorbar(mesh,ax=axes[0],shrink=.8,label="Attention probability per input token")
    mesh=axes[1].imshow(attention[layer,head,:,1:129],origin="lower",aspect="auto",interpolation="nearest",cmap="magma",norm=LogNorm(vmin=1e-5,vmax=1))
    axes[1].axvline(63.5,color="cyan",linestyle="--",linewidth=1)
    axes[1].set(title=f"Whole first row X2: layer {layer+1}, head {head+1}",xlabel="Input token",ylabel="X2 cell being predicted")
    axes[1].set_xticks([0,31,64,95,127],["X0[0]","X0[31]","X1[0]","X1[31]","X1[63]"],rotation=45,ha="right")
    fig.colorbar(mesh,ax=axes[1],shrink=.8,label="Attention probability (log scale)")
    fig.suptitle(f"Rule {item['rule_id']}, case {item['seed_id']} | prompt = BOS + X0 + X1 | X2 has zero errors",fontsize=12)
    fig.savefig(output/"first_prediction_attention.png",dpi=170)
    fig.savefig(output/"first_prediction_attention.svg")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(12,7),constrained_layout=True)
    first=attention[:,:,0,:129].reshape(36,129)
    mesh=ax.imshow(first,aspect="auto",interpolation="nearest",cmap="magma",norm=LogNorm(vmin=1e-5,vmax=1))
    ax.set_yticks(np.arange(36),[f"L{l+1}H{h+1}" for l in range(6) for h in range(6)],fontsize=7)
    ax.axvline(.5,color="cyan",linewidth=.7)
    ax.axvline(64.5,color="cyan",linewidth=.7)
    ax.set_xticks([0,32,65,96,128],["BOS","X0[31]","X1[0]","X1[31]","X1[63]"])
    ax.set(title="All 6 layers x 6 heads when predicting the very first bit X2[0]",xlabel="Available input token",ylabel="Layer and head (one-based)")
    fig.colorbar(mesh,ax=ax,label="Attention probability")
    fig.savefig(output/"first_bit_all_heads.png",dpi=150)
    plt.close(fig)

    results={"quadrants_1024":{name:group["horizons"]["1024"] for name,group in data.items()},"overall_prefixes":{},"attention_example":item,
        "input_format":"BOS (ID 2), flatten(X0), flatten(X1); 129 tokens, no delimiters; generate X2 onward bit by bit.",
        "scope":"200 samples, 50 per quadrant; unseen-rule groups cover five rules, selected for completed-prediction reuse."}
    for horizon in ("32","64","128","256","512","1024"):
        rows=[group["horizons"][horizon] for group in data.values()]
        results["overall_prefixes"][horizon]={"samples":200,"exact_samples":sum(r["exact_samples"] for r in rows),
            **{k:float(np.mean([r[k] for r in rows])) for k in ("bit_accuracy","teacher_forced_bit_accuracy","row_exact_rate","grid_exact_rate","rule_violation_rate")}}
    (output/"accuracy_and_attention.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
