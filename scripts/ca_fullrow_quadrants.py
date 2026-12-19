"""Four matched rule/initial-state quadrants, with reuse-prioritized sampling."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ca.fullrow import covers_all
from ca.prediction_store import unpack_binary_grid
from scripts.ca_fullrow_pipeline import ROOT, RUN, MANIFEST, phase, run


def sample_plans(manifest, checkpoint, count=120):
    """Reconstruct genuinely seen states up to the chosen checkpoint, without CA rollout."""
    config=checkpoint["config"]
    total=checkpoint["stream"]["accepted"]
    chosen=np.linspace(0,total-1,count,dtype=int)
    rng=np.random.default_rng(config["seed"]+1)
    seen=[]
    for index in range(total):
        length=config["lengths"][int(rng.integers(len(config["lengths"])))]
        rule=manifest["train_rules"][int(rng.integers(len(manifest["train_rules"])))]
        while True:
            row=rng.integers(0,2,size=64,dtype=np.uint8)
            if covers_all(row):
                break
        if len(seen)<count and index==chosen[len(seen)]:
            seen.append({"rule_id":rule,"initial_row":"".join(map(str,row.tolist())),"training_sample_index":index,"training_length":length})
    # Four or five cases per unseen rule; 120 distinct new initial states.
    unknown_rules=[]
    for i,rule in enumerate(manifest["test_rules"]):
        unknown_rules.extend([rule]*(count//len(manifest["test_rules"])+(i<count%len(manifest["test_rules"]))))
    plans={name:[] for name in ("train_rule_train_state","train_rule_test_state","test_rule_train_state","test_rule_test_state")}
    for i,(old,new_rule) in enumerate(zip(seen,unknown_rules)):
        for name,rule,row in (("train_rule_train_state",old["rule_id"],old["initial_row"]),
                ("train_rule_test_state",old["rule_id"],manifest["test_seed_rows"][i]),
                ("test_rule_train_state",new_rule,old["initial_row"]),
                ("test_rule_test_state",new_rule,manifest["test_seed_rows"][i])):
            plans[name].append({"rule_id":rule,"seed_id":i,"initial_row":row,"matched_case":i,
                "training_sample_index":old["training_sample_index"] if "train_state" in name else None})
    return plans


def reuse_priority_plans(old_seen_plan, cached_records, rule_order, count=50):
    """Select completed pairs without using their accuracy; match the other quadrants."""
    unique={}
    for r in cached_records:
        initial="".join(map(str,unpack_binary_grid(r["ground_truth_grid"])[0].tolist()))
        unique[(r["rule_id"],initial)]=(r,initial)
    buckets={rule:[] for rule in rule_order}
    for (rule,initial),item in unique.items():
        buckets[rule].append(item)
    selected=[]
    used_states=set()
    while len(selected)<count:
        added=False
        for rule in rule_order:
            candidates=buckets[rule]
            if not candidates:
                continue
            index=next((i for i,(_,row) in enumerate(candidates) if row not in used_states),0)
            item=candidates.pop(index)
            selected.append(item)
            used_states.add(item[1])
            added=True
            if len(selected)==count:
                break
        if not added:
            raise ValueError("Not enough completed predictions for reuse-only quadrant")
    plans={name:[] for name in ("train_rule_train_state","train_rule_test_state","test_rule_train_state","test_rule_test_state")}
    seen_candidates=list(old_seen_plan)
    reused=[]
    novel_pairs=set()
    for i,(record,new_row) in enumerate(selected):
        at=next(j for j,r in enumerate(seen_candidates) if (r["rule_id"],new_row) not in novel_pairs)
        old=seen_candidates.pop(at)
        novel_pairs.add((old["rule_id"],new_row))
        for name,rule,row in (("train_rule_train_state",old["rule_id"],old["initial_row"]),
                ("train_rule_test_state",old["rule_id"],new_row),
                ("test_rule_train_state",record["rule_id"],old["initial_row"]),
                ("test_rule_test_state",record["rule_id"],new_row)):
            plans[name].append({"rule_id":rule,"seed_id":i,"initial_row":row,"matched_case":i,
                "training_sample_index":old.get("training_sample_index") if "train_state" in name else None})
        copied=dict(record)
        copied.update(source_seed_id=record["seed_id"],seed_id=i,quadrant="test_rule_test_state")
        reused.append(copied)
    return plans,reused,{"reused_predictions":len(reused),"unique_unseen_initial_states":len(used_states),
        "unseen_rules_included":sorted({r["rule_id"] for r in reused}),
        "selection":"Completed predictions only; round-robin over available rules, prefer distinct initial states; no selection by model accuracy."}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--samples-per-quadrant",type=int,default=120)
    parser.add_argument("--prefer-reuse",action="store_true")
    args=parser.parse_args()
    count=args.samples_per_quadrant
    phase("evaluation_reconfiguring")
    root=RUN/("eval_quadrants_200" if args.prefer_reuse else "eval_quadrants")
    root.mkdir(exist_ok=True)
    manifest=json.loads(MANIFEST.read_text())
    cache_file=RUN/"eval/predictions.jsonl"
    if args.prefer_reuse:
        old_root=RUN/"eval_quadrants"
        previous=json.loads((old_root/"design.json").read_text())
        old_seen=json.loads((old_root/"train_rule_train_state.plan.json").read_text()) if (old_root/"train_rule_train_state.plan.json").exists() else None
        if old_seen is None:
            checkpoint=torch.load(RUN/"best.pt",weights_only=False,map_location="cpu")
            old_seen=sample_plans(manifest,checkpoint)["train_rule_train_state"]
            del checkpoint
        cached_records=[]
        for path in (RUN/"eval/predictions.jsonl",old_root/"test_rule_test_state/predictions.jsonl"):
            if path.exists():
                cached_records.extend(json.loads(line) for line in path.read_text().splitlines())
        plans,reused,reuse_metadata=reuse_priority_plans(old_seen,cached_records,manifest["test_rules"],count)
        cache_file=root/"reused_predictions.jsonl"
        cache_file.write_text("\n".join(json.dumps(r) for r in reused)+"\n")
        checkpoint_step=previous["best_checkpoint_step"]
    else:
        checkpoint=torch.load(RUN/"best.pt",weights_only=False,map_location="cpu")
        plans=sample_plans(manifest,checkpoint,count)
        checkpoint_step=checkpoint["step"]
        del checkpoint
        reuse_metadata={}
    metadata={"samples_per_quadrant":count,"total":count*4,"best_checkpoint_step":checkpoint_step,
        "seen_state_definition":"Actual initial rows used before the selected best checkpoint, selected from recovered training samples. Seen-rule/seen-state pairs are genuine training pairs.",
        "matched_design":"Same seen/unseen state cases across rule groups; same rule lists across state groups.",
        "old_eval":"Original partial evaluations preserved separately; matching predictions reused.",**reuse_metadata}
    (root/"design.json").write_text(json.dumps(metadata,indent=2)+"\n")
    # Preserve old source snapshot, and record the code that implements this requested change.
    subprocess.run(["tar","-czf",str(RUN/"quadrant_source.tar.gz"),"ca","nanochat","scripts","configs","tests"],cwd=ROOT,check=True)
    for name in ("test_rule_test_state","train_rule_train_state","train_rule_test_state","test_rule_train_state"):
        plan=root/f"{name}.plan.json"
        plan.write_text(json.dumps(plans[name],indent=2)+"\n")
        status={"stage":"evaluation","quadrant":name,"evaluation_root":str(root),"samples_per_quadrant":count,"total_samples":count*4,"updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        (RUN/"status.json").write_text(json.dumps(status)+"\n")
        print(json.dumps(status),flush=True)
        cmd=["-m","scripts.ca_fullrow_eval",RUN/"best.pt","--manifest",MANIFEST,"--output-dir",root/name,"--sample-plan",plan,"--quadrant",name]
        if name=="test_rule_test_state":
            cmd.extend(["--cached-predictions",cache_file])
        run(*cmd)
        run("-m","scripts.ca_fullrow_report",RUN,"--eval-dir",root/name)
        if (ROOT/"quadrants.log").exists():
            shutil.copyfile(ROOT/"quadrants.log",RUN/"quadrants.log")
        print(json.dumps({"quadrant_complete":name}),flush=True)
    phase("reporting")
    run("-m","scripts.ca_fullrow_report",RUN)
    summaries={name:json.loads((root/name/"summary.json").read_text()) for name in plans}
    (root/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
    lines=[f"Whole-row continuation: four quadrants, {count} cases each, {count*4} total.",json.dumps(metadata,indent=2)]
    for name,summary in summaries.items():
        lines.append(name)
        for horizon,row in summary["horizons"].items():
            lines.append(f"T={horizon}, n={row['samples']}, TF={row['teacher_forced_bit_accuracy']:.8f}, free={row['bit_accuracy']:.8f}, exact={row['grid_exact_rate']:.8f}, violations={row['rule_violation_rate']:.8f}")
    (root/"report.txt").write_text("\n".join(lines)+"\n")
    with (RUN/"report.txt").open("a") as handle:
        handle.write("\n"+"\n".join(lines)+"\n")
    phase("complete")


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        phase("failed")
        (RUN/"failure.txt").write_text(repr(exc)+"\n")
        raise
