import json

import numpy as np
import torch

from ca.automaton import evolve, step
from ca.fullrow import FullRowStream, covers_all, covered_rows, decode, encode, greedy_rollout, infer_rule, neighborhood_codes, prompt, rollout_profile, summarize


def test_periodic_coverage_and_identification_of_all_256_rules():
    row = np.array(list(map(int,"00010111")),dtype=np.uint8)
    assert covers_all(row)
    assert np.unique(4*row[:-2]+2*row[1:-1]+row[2:]).size < 8
    assert not covers_all(np.zeros(64,dtype=np.uint8))
    for initial in covered_rows(3,22):
        for rule in range(256):
            assert infer_rule(evolve(rule,initial,2,boundary="periodic")) == rule


def test_codec_masks_only_two_prompt_rows_and_does_not_leak_future():
    grid = evolve(30,covered_rows(1,6)[0],4,boundary="periodic")
    encoded = encode(grid)
    assert len(encoded["input_ids"]) == 64*4
    assert np.sum(encoded["targets"]>=0) == 64*(4-2)
    assert len(prompt(grid)) == 129
    assert np.array_equal(encoded["input_ids"][:129],prompt(grid))
    assert np.all(encoded["targets"][:128]==-1)
    assert encoded["targets"][128] == grid[2,0]
    assert encoded["targets"][-1] == grid[-1,-1]
    assert np.array_equal(decode(encoded["sequence"]),grid)
    changed=grid.copy()
    changed[2:]^=1
    assert np.array_equal(prompt(changed),prompt(grid))


def test_fresh_stream_state_replays_exactly():
    stream=FullRowStream([30,90],[4,8],seed=2)
    first=stream.sample()
    assert covers_all(first["grid"][0])
    state=stream.state_dict()
    second=stream.sample()
    stream.load_state_dict(state)
    assert np.array_equal(second["grid"],stream.sample()["grid"])
    assert not np.array_equal(first["grid"][0],second["grid"][0])


def test_real_trajectory_has_no_violations_and_errors_are_separated():
    grid=evolve(90,covered_rows(1,7)[0],8,boundary="periodic")
    profile=rollout_profile(grid[2:],grid,90,grid[2:])
    clean=summarize(profile,2,8)
    assert clean["rule_violation_count"] == clean["raw_wrong_bits"] == 0
    assert clean["neighborhood_counts"] and sum(clean["neighborhood_counts"]) == 6*64
    assert clean["recent_true_coverage_by_row"][0] == 8
    altered=grid[2].copy()
    altered[10]^=1
    generated=[altered]
    for _ in range(5):
        generated.append(step(90,generated[-1],boundary="periodic"))
    bad=summarize(rollout_profile(np.array(generated),grid,90,grid[2:]),2,8)
    assert bad["rule_violation_count"] == 1
    assert bad["propagation_only_count"] > 0
    assert bad["first_error_row"] == bad["first_rule_violation_row"] == 2
    assert bad["raw_wrong_bits"] == bad["rule_violation_count"]+bad["propagation_only_count"]-bad["compensating_violation_count"]


def test_prefix_and_interval_counts_use_absolute_ca_rows():
    grid=evolve(30,covered_rows(1,8)[0],1024,boundary="periodic")
    profile=rollout_profile(grid[2:],grid,30,grid[2:])
    assert summarize(profile,2,256)["predicted_cells"] == 254*64
    assert summarize(profile,256,1024)["predicted_cells"] == 768*64
    assert summarize(profile,2,1024)["predicted_cells"] == 65408


def test_kv_greedy_generation_matches_normal_forward(monkeypatch):
    import nanochat.common as common
    import nanochat.gpt as gpt
    import nanochat.flash_attention as attention
    from scripts.ca_fullrow_train import build_model
    monkeypatch.setattr(common,"COMPUTE_DTYPE",torch.float32)
    monkeypatch.setattr(gpt,"COMPUTE_DTYPE",torch.float32)
    monkeypatch.setattr(attention,"USE_FA3",False)
    previous_threads=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(77)
        model=build_model(192,torch.device("cpu"),layers=2,embd=32,heads=2).eval()
        grid=evolve(30,covered_rows(1,4)[0],3,boundary="periodic")
        cached=greedy_rollout(model,[grid],3)[0]
        ids=torch.from_numpy(prompt(grid)).long()[None]
        naive=[]
        with torch.inference_mode():
            for _ in range(64):
                bit=model(ids)[:,-1,:2].argmax(-1)
                naive.append(int(bit.item()))
                ids=torch.cat([ids,bit[:,None]],dim=1)
        assert np.array_equal(cached,np.array(naive,dtype=np.uint8).reshape(1,64))
    finally:
        torch.set_num_threads(previous_threads)


def test_fullrow_training_ce_early_stop_and_checkpoint(tmp_path,monkeypatch):
    import argparse
    from scripts import ca_fullrow_train as training
    from ca.splits import make_v2_manifest
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.tensor(.1))
        def num_matmul_params(self):
            return 1
        def forward(self,inputs,targets=None):
            return (self.weight-1).square()
    manifest=make_v2_manifest(num_train_seeds=1,num_validation_seeds=1,num_test_seeds=1)
    manifest["validation_seed_rows"]=covered_rows(1,5)
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    values=iter([9e-5,8e-5,7e-5])
    monkeypatch.setattr(training,"build_model",lambda *a,**kw:TinyModel())
    monkeypatch.setattr(training,"_evaluate_examples",lambda *a:(next(values),{4:0.0}))
    args=argparse.Namespace(seed=7,device="cpu",manifest=path,lengths=[4],validation_seeds_per_rule=1,layers=6,embd=384,heads=6,lr=3e-4,weight_decay=.1,
        warmup_steps=500,steps=10,min_lr=3e-5,run_dir=tmp_path/"run",grad_accum=1,micro_batch_size=1,eval_every=1,save_every=1,
        ce_threshold=1e-4,ce_consecutive=3,max_hours=12)
    training.train(args)
    best=torch.load(tmp_path/"run/best.pt",weights_only=False,map_location="cpu")
    assert best["step"]==3 and best["low_ce_streak"]==3
    assert json.loads((tmp_path/"run/training_summary.json").read_text())["ce_target_reached"]


def test_evaluation_saves_once_and_prefix_metrics_match(tmp_path,monkeypatch):
    import argparse
    from ca.splits import make_v2_manifest
    from ca.prediction_store import unpack_binary_grid
    from scripts import ca_fullrow_eval as evaluation
    class EmptyModel(torch.nn.Module):
        pass
    manifest=make_v2_manifest(num_train_seeds=1,num_validation_seeds=1,num_test_seeds=1)
    manifest["test_seed_rows"]=covered_rows(1,11)
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    checkpoint=tmp_path/"best.pt"
    torch.save({"model":{},"config":{"layers":6,"embd":384,"heads":6}},checkpoint)
    monkeypatch.setattr(evaluation,"build_model",lambda *a,**kw:EmptyModel())
    monkeypatch.setattr(evaluation,"teacher_forced",lambda model,grid:grid[2:].copy())
    calls=[]
    def rollout(model,grids,time):
        calls.append(time)
        pred=np.stack([grid[2:].copy() for grid in grids])
        pred[:,-1,0]^=1
        return pred
    monkeypatch.setattr(evaluation,"greedy_rollout",rollout)
    args=argparse.Namespace(output_dir=tmp_path/"eval",manifest=path,checkpoint=checkpoint,time=64,max_rules=1,seeds_per_rule=1,batch_size=8)
    evaluation.evaluate(args)
    summary=json.loads((args.output_dir/"summary.json").read_text())
    assert calls==[64]
    assert summary["horizons"]["32"]["raw_wrong_bits"]==0
    assert summary["horizons"]["64"]["raw_wrong_bits"]==1
    assert summary["horizons"]["64"]["rule_violation_count"]==1
    captured=[json.loads(line) for line in (args.output_dir/"predictions.jsonl").read_text().splitlines()]
    assert len(captured)==1
    assert unpack_binary_grid(captured[0]["predicted_rows"]).shape==(62,64)
    assert len(json.loads((args.output_dir/"by_time.json").read_text()))==62
    plan=tmp_path/"plan.json"
    plan.write_text(json.dumps([{"rule_id":manifest["test_rules"][0],"seed_id":0,"initial_row":manifest["test_seed_rows"][0]}]))
    args.sample_plan=plan
    args.cached_predictions=args.output_dir/"predictions.jsonl"
    args.output_dir=tmp_path/"reused"
    def unexpected(*a,**kw):
        raise AssertionError("Cached prediction must not invoke model inference")
    monkeypatch.setattr(evaluation,"greedy_rollout",unexpected)
    monkeypatch.setattr(evaluation,"teacher_forced",unexpected)
    evaluation.evaluate(args)
    reused=json.loads((args.output_dir/"summary.json").read_text())
    assert reused["reused_predictions"]==1
    assert reused["horizons"]["64"]["raw_wrong_bits"]==1


def test_four_quadrants_are_matched_and_use_real_training_states():
    from ca.splits import make_v2_manifest
    from scripts.ca_fullrow_quadrants import sample_plans
    manifest=make_v2_manifest(num_train_seeds=1,num_validation_seeds=1,num_test_seeds=120)
    manifest["test_seed_rows"]=covered_rows(120,93)
    stream=FullRowStream(manifest["train_rules"],[4,8],8)
    actual=[stream.sample() for _ in range(160)]
    checkpoint={"config":{"seed":7,"lengths":[4,8]},"stream":{"accepted":160}}
    plans=sample_plans(manifest,checkpoint)
    assert all(len(rows)==120 for rows in plans.values())
    a,b,c,d=[plans[name] for name in ("train_rule_train_state","train_rule_test_state","test_rule_train_state","test_rule_test_state")]
    for i in range(120):
        original=actual[a[i]["training_sample_index"]]
        assert a[i]["rule_id"]==original["rule_id"]
        assert a[i]["initial_row"]=="".join(map(str,original["grid"][0].tolist()))
        assert a[i]["initial_row"]==c[i]["initial_row"]
        assert b[i]["initial_row"]==d[i]["initial_row"]
        assert a[i]["rule_id"]==b[i]["rule_id"]
        assert c[i]["rule_id"]==d[i]["rule_id"]
    assert set(row["rule_id"] for row in d)==set(manifest["test_rules"])
    assert all(sum(row["rule_id"]==rule for row in d) in (4,5) for rule in manifest["test_rules"])


def test_reuse_priority_keeps_fifty_completed_cases_and_matches_quadrants():
    from ca.splits import make_v2_manifest
    from ca.prediction_store import pack_binary_grid,unpack_binary_grid
    from scripts.ca_fullrow_quadrants import sample_plans,reuse_priority_plans
    manifest=make_v2_manifest(num_train_seeds=1,num_validation_seeds=1,num_test_seeds=120)
    manifest["test_seed_rows"]=covered_rows(120,94)
    checkpoint={"config":{"seed":7,"lengths":[4,8]},"stream":{"accepted":160}}
    seen=sample_plans(manifest,checkpoint)["train_rule_train_state"]
    cached=[]
    for rule in manifest["test_rules"][:4]:
        for seed in range(16):
            grid=evolve(rule,manifest["test_seed_rows"][seed],3,boundary="periodic")
            cached.append({"rule_id":rule,"seed_id":seed,"ground_truth_grid":pack_binary_grid(grid),
                "predicted_rows":pack_binary_grid(grid[2:]),"teacher_predicted_rows":pack_binary_grid(grid[2:])})
    plans,reused,metadata=reuse_priority_plans(seen,cached,manifest["test_rules"],50)
    assert metadata["reused_predictions"]==50
    assert metadata["unique_unseen_initial_states"]==16
    assert all(len(rows)==50 for rows in plans.values())
    a,b,c,d=[plans[name] for name in ("train_rule_train_state","train_rule_test_state","test_rule_train_state","test_rule_test_state")]
    for i in range(50):
        assert a[i]["initial_row"]==c[i]["initial_row"]
        assert b[i]["initial_row"]==d[i]["initial_row"]
        assert a[i]["rule_id"]==b[i]["rule_id"]
        assert c[i]["rule_id"]==d[i]["rule_id"]==reused[i]["rule_id"]
        assert reused[i]["seed_id"]==i
        actual="".join(map(str,unpack_binary_grid(reused[i]["ground_truth_grid"])[0].tolist()))
        assert actual==d[i]["initial_row"]
    assert len({(r["rule_id"],r["initial_row"]) for r in b})==50
