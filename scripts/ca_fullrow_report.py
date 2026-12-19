"""Produce loss curves and continuation/error summaries from saved outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ca.fullrow import rollout_profile
from ca.prediction_store import unpack_binary_grid


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--eval-dir",type=Path)
    args=parser.parse_args()
    root=args.run_dir
    evaluation_dir=args.eval_dir or root/"eval"
    records=[json.loads(s) for s in (root/"metrics.jsonl").read_text().splitlines()]
    validation=[r for r in records if "val_loss" in r]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    axes[0].plot([r["step"] for r in records],[r["loss"] for r in records],alpha=.35,linewidth=.5,label="Train CE")
    axes[0].plot([r["step"] for r in validation],[r["val_loss"] for r in validation],"o-",label="Validation CE")
    if validation:
        for length in (32,64,128,256):
            axes[1].plot([r["step"] for r in validation],[r["val_loss_by_length"][str(length)] for r in validation],"o-",label=f"T={length}")
    for ax in axes:
        ax.set(yscale="log",xlabel="Optimizer step",ylabel="Cross entropy / generated bit")
        ax.axhline(1e-4,color="gray",linestyle=":")
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle("Whole-row continuation: X0,X1 given; generate X2 onward")
    fig.savefig(root/"loss_curve.png",dpi=150)
    plt.close(fig)
    training=json.loads((root/"training_summary.json").read_text())
    steps_seconds=sum(r["step_elapsed_s"] for r in records)
    accounting={"training":training,"input_tokens":sum(r["tokens_per_step"] for r in records),
        "supervised_target_tokens":sum(r["supervised_tokens_per_step"] for r in records),
        "samples":records[-1]["stream_accepted"],"length_counts":records[-1]["stream_length_counts"],
        "estimated_mfu_train_steps":sum(r["estimated_train_flops"] for r in records)/steps_seconds/165.2e12,
        "estimated_mfu_wall_time":sum(r["estimated_train_flops"] for r in records)/training["elapsed_s"]/165.2e12}
    (root/"training_statistics.json").write_text(json.dumps(accounting,indent=2)+"\n")
    lines=["Whole-row CA continuation baseline", "Given X0,X1 only; periodic width 64; zero-based row numbering.",json.dumps(accounting,indent=2)]
    if (evaluation_dir/"summary.json").exists():
        evaluation=json.loads((evaluation_dir/"summary.json").read_text())
        lines.append("Prefix results: total rows include X0/X1.")
        for horizon,row in evaluation["horizons"].items():
            lines.append(f"T={horizon}, samples={row['samples']}, TF={row['teacher_forced_bit_accuracy']:.8f}, free={row['bit_accuracy']:.8f}, exact={row['grid_exact_rate']:.8f}, violations={row['rule_violation_rate']:.8f}")
        lines.extend(["Intervals:",json.dumps(evaluation["intervals"],indent=2)])
        profile=json.loads((evaluation_dir/"by_time.json").read_text())
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
        x=[r["ca_row"] for r in profile]
        for key,label in (("wrong","Trajectory error"),("violations","Rule violation"),("teacher_wrong","Teacher-forced error")):
            axes[0].plot(x,[r[key]/r["predicted_cells"] for r in profile],label=label)
        axes[0].set(ylabel="Cell error rate")
        axes[0].legend()
        axes[1].plot(x,[sum(n*i for i,n in enumerate(r["recent_true_coverage_sample_counts"]))/sum(r["recent_true_coverage_sample_counts"]) for r in profile])
        axes[1].set(xlabel="CA row (zero-based)",ylabel="Mean recent rule-table coverage",ylim=(0,8.2))
        for ax in axes:
            ax.axvline(255.5,color="gray",linestyle="--")
            ax.grid(alpha=.2)
        fig.suptitle("Whole-row rollout; extrapolation starts at X256")
        fig.savefig(evaluation_dir/"error_by_time.png",dpi=150)
        plt.close(fig)
        selected={"correct":0,"error":0}
        with (evaluation_dir/"predictions.jsonl").open() as handle:
            for line in handle:
                item=json.loads(line)
                grid=unpack_binary_grid(item["ground_truth_grid"])
                pred=unpack_binary_grid(item["predicted_rows"])
                kind="correct" if np.array_equal(pred,grid[2:]) else "error"
                if selected[kind]>=3:
                    continue
                selected[kind]+=1
                p=rollout_profile(pred,grid,item["rule_id"])
                fig,axes=plt.subplots(1,4,figsize=(12,7),constrained_layout=True)
                for ax,image,title in zip(axes,[grid[2:],pred,p["wrong"],p["violations"]],["True rows","Generated rows","Trajectory errors","Rule violations"]):
                    ax.imshow(image,cmap="binary",aspect="auto",interpolation="nearest",vmin=0,vmax=1)
                    ax.set_title(title)
                axes[0].set_ylabel("Generated row offset (0 = X2)")
                fig.suptitle(f"Rule {item['rule_id']}, seed {item['seed_id']}")
                fig.savefig(evaluation_dir/f"{kind}_{selected[kind]}_rule{item['rule_id']}_seed{item['seed_id']}.png",dpi=120)
                plt.close(fig)
                if min(selected.values())>=3:
                    break
    (root/"report.txt").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
