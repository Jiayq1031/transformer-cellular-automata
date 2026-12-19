"""One 1024-row rollout per sample, with prefix and rule-consistency metrics."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ca.automaton import evolve
from ca.fullrow import encode, greedy_rollout, rollout_profile, summarize
from ca.prediction_store import pack_binary_grid, unpack_binary_grid
from ca.splits import load_manifest
from scripts.ca_fullrow_train import build_model
from ca.training import _write_jsonl


def aggregate(records):
    errors = [r["first_error_row"] for r in records if r["first_error_row"] >= 0]
    rule_errors = [r["first_rule_violation_row"] for r in records if r["first_rule_violation_row"] >= 0]
    result = {"samples": len(records), "predicted_cells": sum(r["predicted_cells"] for r in records),
        "exact_samples": sum(r["grid_exact"] for r in records),
        "samples_with_rule_violation": len(rule_errors),
        "mean_first_error_row_conditional": float(np.mean(errors)) if errors else None,
        "mean_first_rule_violation_row_conditional": float(np.mean(rule_errors)) if rule_errors else None}
    for key in ("bit_accuracy", "teacher_forced_bit_accuracy", "row_exact_rate", "rule_violation_rate", "longest_exact_prefix"):
        result[key] = float(np.mean([r[key] for r in records]))
    result["grid_exact_rate"] = result["exact_samples"] / len(records)
    for key in ("raw_wrong_bits", "rule_violation_count", "propagation_only_count", "compensating_violation_count"):
        result[key] = sum(r[key] for r in records)
    for key in ("neighborhood_counts", "neighborhood_violations", "coverage_cell_counts", "coverage_rule_violations"):
        result[key] = np.sum([r[key] for r in records], axis=0).tolist()
    result["neighborhood_violation_rates"] = [bad/n if n else None for bad,n in zip(result["neighborhood_violations"], result["neighborhood_counts"])]
    result["coverage_conditioned_violation_rates"] = [bad/n if n else None for bad,n in zip(result["coverage_rule_violations"], result["coverage_cell_counts"])]
    return result


@torch.inference_mode()
def teacher_forced(model, grid):
    encoded = encode(grid)
    ids = torch.from_numpy(encoded["input_ids"]).long().unsqueeze(0).to(next(model.parameters()).device)
    logits = model(ids)
    # Target at index 128 is X2[0], predicted from the final X1 input token.
    return logits[0, 128:, :2].argmax(dim=-1).cpu().numpy().astype(np.uint8).reshape(len(grid)-2, 64)


def evaluate(args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    model = build_model(64*args.time, torch.device("cuda"), config["layers"], config["embd"], config["heads"])
    model.load_state_dict(state["model"])
    model.eval()
    del state
    plan_path = getattr(args, "sample_plan", None)
    if plan_path:
        plan = json.loads(Path(plan_path).read_text())
        keys = [(r["rule_id"], r["seed_id"]) for r in plan]
        initial_rows = {(r["rule_id"],r["seed_id"]):r["initial_row"] for r in plan}
        rules = list(dict.fromkeys(rule for rule,seed in keys))
    else:
        rules = manifest["test_rules"][:args.max_rules]
        keys = [(rule, seed) for rule in rules for seed in range(args.seeds_per_rule)]
        initial_rows = {(rule,seed):manifest["test_seed_rows"][seed] for rule,seed in keys}
    cached = {}
    cache_path = getattr(args, "cached_predictions", None)
    if cache_path:
        with Path(cache_path).open() as handle:
            for line in handle:
                r = json.loads(line)
                key = (r["rule_id"], r["seed_id"])
                if key in initial_rows:
                    cached[key] = r
    horizons = [h for h in (32,64,128,256,512,1024) if h <= args.time]
    if args.time not in horizons:
        horizons.append(args.time)
    intervals = {"first_prediction_X2": (2,3), "later_X3_onward": (3,args.time), "within_training_X2_X255": (2,min(256,args.time))}
    if args.time > 256:
        intervals["extrapolation_X256_onward"] = (256,args.time)
    intervals = {k:v for k,v in intervals.items() if v[1]>v[0]}
    horizon_records = {h:[] for h in horizons}
    interval_records = {name:[] for name in intervals}
    by_rule = {rule:{h:[] for h in horizons} for rule in rules}
    per_time = {k:np.zeros(args.time-2,dtype=np.int64) for k in ("wrong", "violations", "propagation", "compensating", "teacher_wrong")}
    neighborhood_counts = np.zeros((args.time-2,8), dtype=np.int64)
    neighborhood_violations = np.zeros_like(neighborhood_counts)
    coverage_counts = np.zeros((args.time-2,9), dtype=np.int64)
    started = time.monotonic()
    cursor, batch_size, reused = 0, args.batch_size, 0
    while cursor < len(keys):
        group = keys[cursor:cursor+batch_size]
        grids = [evolve(rule, initial_rows[(rule,seed)], args.time, boundary="periodic") for rule,seed in group]
        missing = [i for i,key in enumerate(group) if key not in cached]
        teachers = [unpack_binary_grid(cached[key]["teacher_predicted_rows"]) if key in cached else teacher_forced(model,grid) for key,grid in zip(group,grids)]
        try:
            fresh = greedy_rollout(model, [grids[i] for i in missing], args.time) if missing else []
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            torch.cuda.empty_cache()
            print(json.dumps({"eval_oom_batch_size": batch_size}), flush=True)
            continue
        fresh_by_index = dict(zip(missing, fresh))
        predicted = [unpack_binary_grid(cached[key]["predicted_rows"]) if key in cached else fresh_by_index[i] for i,key in enumerate(group)]
        reused += len(group) - len(missing)
        for (rule,seed), grid, pred, teacher in zip(group,grids,predicted,teachers):
            _write_jsonl(output/"predictions.jsonl", {"task":"fullrow_continuation", "quadrant":getattr(args,"quadrant",None), "rule_id":rule, "seed_id":seed,
                "boundary":"periodic", "prompt_rows":2, "ground_truth_grid":pack_binary_grid(grid),
                "predicted_rows":pack_binary_grid(pred), "teacher_predicted_rows":pack_binary_grid(teacher)})
            profile = rollout_profile(pred,grid,rule,teacher)
            sample = {"rule_id":rule,"seed_id":seed,"prefixes":{},"intervals":{}}
            for horizon in horizons:
                record = summarize(profile,2,horizon)
                record.update(rule_id=rule,seed_id=seed,horizon=horizon)
                horizon_records[horizon].append(record)
                by_rule[rule][horizon].append(record)
                sample["prefixes"][str(horizon)] = {k:v for k,v in record.items() if not k.endswith("_by_row")}
            for name,(begin,end) in intervals.items():
                record = summarize(profile,begin,end)
                interval_records[name].append(record)
                sample["intervals"][name] = {k:v for k,v in record.items() if not k.endswith("_by_row")}
            full = horizon_records[args.time][-1]
            sample.update({k:v for k,v in full.items() if k.endswith("_by_row")})
            _write_jsonl(output/"samples.jsonl",sample)
            for key in per_time:
                per_time[key] += profile[key].sum(axis=1)
            neighborhood_counts += profile["neighborhood_counts"]
            neighborhood_violations += profile["neighborhood_violations"]
            coverage_counts[np.arange(args.time-2),profile["coverage"]] += 1
        cursor += len(group)
        progress = {"completed":cursor,"total":len(keys),"total_rows":args.time,"elapsed_s":time.monotonic()-started,
            "quadrant":getattr(args,"quadrant",None),"reused_predictions":reused}
        (output/"progress.json").write_text(json.dumps(progress)+"\n")
        print(json.dumps(progress),flush=True)
    summary = {"task":"fullrow_continuation", "quadrant":getattr(args,"quadrant",None), "reused_predictions":reused,
        "checkpoint":str(args.checkpoint), "elapsed_s":time.monotonic()-started,
        "horizons":{str(h):aggregate(records) for h,records in horizon_records.items()},
        "intervals":{name:aggregate(records) for name,records in interval_records.items()},
        "row_numbering":"Zero-based: X0/X1 given; trained positions end at X255; extrapolation begins at X256."}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    rule_summary = {str(rule):{str(h):aggregate(records) for h,records in groups.items()} for rule,groups in by_rule.items()}
    (output/"by_rule.json").write_text(json.dumps(rule_summary,indent=2)+"\n")
    profiles = []
    for i in range(args.time-2):
        profiles.append({"ca_row":i+2,"predicted_cells":len(keys)*64,**{key:int(value[i]) for key,value in per_time.items()},
            "neighborhood_counts":neighborhood_counts[i].tolist(),"neighborhood_violations":neighborhood_violations[i].tolist(),
            "recent_true_coverage_sample_counts":coverage_counts[i].tolist()})
    (output/"by_time.json").write_text(json.dumps(profiles,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--time",type=int,default=1024)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--seeds-per-rule",type=int,default=32)
    parser.add_argument("--max-rules",type=int)
    parser.add_argument("--sample-plan",type=Path)
    parser.add_argument("--cached-predictions",type=Path)
    parser.add_argument("--quadrant")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
