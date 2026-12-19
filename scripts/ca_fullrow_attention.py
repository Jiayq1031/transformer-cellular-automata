"""Capture all layer/head attention queries used to generate the first row X2."""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from ca.fast_rollout import _new_cache
from ca.fullrow import prompt
from ca.prediction_store import unpack_binary_grid
from scripts.ca_fullrow_train import build_model


@torch.inference_mode()
def capture(model,grid):
    from nanochat.flash_attention import flash_attn
    original=flash_attn.flash_attn_with_kvcache
    weights=np.zeros((6,6,64,192),dtype=np.float32)
    calls=0
    checks=[]
    def traced(q,k_cache,v_cache,k=None,v=None,cache_seqlens=None,**kwargs):
        nonlocal calls
        layer,cell=calls%6,calls//6
        calls+=1
        end=int(cache_seqlens[0])+q.shape[1]
        result=original(q,k_cache,v_cache,k=k,v=v,cache_seqlens=cache_seqlens,**kwargs)
        scores=torch.einsum("hd,khd->hk",q[0,-1].float(),k_cache[0,:end].float())/math.sqrt(q.shape[-1])
        probabilities=scores.softmax(-1)
        weights[layer,:,cell,:end]=probabilities.cpu().numpy()
        if cell==0:
            reconstructed=torch.einsum("hk,khd->hd",probabilities,v_cache[0,:end].float())
            reference=result[0,-1].float()
            checks.append(float((reconstructed-reference).norm()/reference.norm().clamp_min(1e-12)))
        return result
    flash_attn.flash_attn_with_kvcache=traced
    try:
        device=next(model.parameters()).device
        ids=torch.from_numpy(prompt(grid)).long()[None].to(device)
        cache=_new_cache(model,1,192,device)
        logits=model(ids,kv_cache=cache)[:,-1,:]
        generated=[]
        for cell in range(64):
            bit=logits[:,:2].argmax(-1)
            generated.append(int(bit.item()))
            if cell<63:
                logits=model(bit[:,None],kv_cache=cache)[:,-1,:]
    finally:
        flash_attn.flash_attn_with_kvcache=original
    return weights,np.array(generated,dtype=np.uint8),checks


def main():
    source=Path(__file__).resolve().parents[1]
    for variable,name in {"HF_HOME":"huggingface","XDG_CACHE_HOME":"","NANOCHAT_BASE_DIR":"nanochat","TORCH_HOME":"torch","TRITON_CACHE_DIR":"triton"}.items():
        os.environ[variable]=str(source/".cache"/name)
    run=source/"artifacts/fullrow_baseline"
    output=run/"attention_x2"
    output.mkdir(exist_ok=True)
    state=torch.load(run/"best.pt",map_location="cpu",weights_only=False)
    cfg=state["config"]
    model=build_model(65536,torch.device("cuda"),cfg["layers"],cfg["embd"],cfg["heads"])
    model.load_state_dict(state["model"])
    model.eval()
    records=[]
    for quadrant in ("train_rule_train_state","train_rule_test_state","test_rule_train_state","test_rule_test_state"):
        with (run/"eval_quadrants_200"/quadrant/"predictions.jsonl").open() as handle:
            sample=json.loads(next(handle))
        grid=unpack_binary_grid(sample["ground_truth_grid"])
        attention,generated,checks=capture(model,grid)
        np.savez_compressed(output/f"{quadrant}.npz",attention=attention,initial_rows=grid[:2],generated_X2=generated,true_X2=grid[2])
        first=attention[:,:,0,:129]
        groups=[float(first[:,:,0].mean()),float(first[:,:,1:65].sum(-1).mean()),float(first[:,:,65:129].sum(-1).mean())]
        neighbors=np.array([65+(np.arange(64)+offset)%64 for offset in (-1,0,1)]).T
        local_mass=np.stack([attention[:,:,i,neighbors[i]].sum(-1) for i in range(64)],axis=-1).mean(-1)
        best=np.unravel_index(local_mass.argmax(),local_mass.shape)
        record={"quadrant":quadrant,"rule_id":sample["rule_id"],"seed_id":sample["seed_id"],"prompt_tokens":129,
            "first_cell_group_names":["BOS","X0","X1"],"first_cell_group_attention":groups,
            "mean_X1_correct_neighborhood_attention":float(local_mass.mean()),
            "strongest_local_head":{"layer_1based":int(best[0])+1,"head_1based":int(best[1])+1,"mean_neighborhood_attention":float(local_mass[best])},
            "X2_wrong_cells":int(np.sum(generated!=grid[2])),
            "difference_from_saved_prediction":int(np.sum(generated!=unpack_binary_grid(sample["predicted_rows"])[0])),
            "max_attention_reconstruction_relative_error":max(checks),
            "X0":"".join(map(str,grid[0].tolist())),"X1":"".join(map(str,grid[1].tolist()))}
        records.append(record)
        print(json.dumps(record),flush=True)
    (output/"summary.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    main()
