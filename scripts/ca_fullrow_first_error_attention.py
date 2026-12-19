"""Probe first-error input prefixes and same-column early correct controls."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from ca.fast_rollout import _new_cache
from ca.fullrow import neighborhood_codes
from ca.prediction_store import unpack_binary_grid
from scripts.ca_fullrow_train import build_model


@torch.inference_mode()
def probe(model,grid,row,column):
    from nanochat.flash_attention import flash_attn
    prefix=np.concatenate([np.array([2],dtype=np.int64),grid.reshape(-1)[:row*64+column].astype(np.int64)])
    device=next(model.parameters()).device
    attention=np.zeros((6,6,len(prefix)),dtype=np.float32)
    original=flash_attn.flash_attn_with_kvcache
    layer=0
    def traced(q,k_cache,v_cache,k=None,v=None,cache_seqlens=None,**kw):
        nonlocal layer
        output=original(q,k_cache,v_cache,k=k,v=v,cache_seqlens=cache_seqlens,**kw)
        score=torch.einsum('hd,khd->hk',q[0,-1].float(),k_cache[0,:len(prefix)].float())/math.sqrt(q.shape[-1])
        attention[layer]=score.softmax(-1).cpu().numpy()
        layer+=1
        return output
    flash_attn.flash_attn_with_kvcache=traced
    try:
        cache=_new_cache(model,1,len(prefix),device)
        logits=model(torch.from_numpy(prefix)[None].to(device),kv_cache=cache)[0,-1].float()
    finally:
        flash_attn.flash_attn_with_kvcache=original
    previous_start=1+(row-1)*64
    neighbor_columns=[(column-1)%64,column,(column+1)%64]
    neighbors=np.array([previous_start+c for c in neighbor_columns])
    head=attention[3,1]
    mean=attention.mean(axis=(0,1))
    previous=head[previous_start:previous_start+64]
    top_columns=np.argsort(previous)[-5:][::-1]
    all_head_local=attention[:,:,neighbors].sum(-1)
    result={"row":row,"column":column,"prefix_tokens":len(prefix),"true_bit":int(grid[row,column]),
        "replayed_bit":int(logits[:2].argmax()),"probability_true_bit":float(logits.softmax(-1)[int(grid[row,column])]),
        "all_heads_initial_rows_mass":float(mean[1:129].sum()),
        "all_heads_previous_row_mass":float(mean[previous_start:previous_start+64].sum()),
        "all_heads_correct_neighborhood_mass":float(all_head_local.mean()),
        "layer4_head2_correct_neighborhood_mass":float(head[neighbors].sum()),
        "layer4_head2_previous_row_mass":float(previous.sum()),
        "layer4_head2_neighbor_weights":head[neighbors].tolist(),"neighbor_columns":neighbor_columns,
        "layer4_head2_top_previous_columns":top_columns.tolist(),"layer4_head2_top_previous_weights":previous[top_columns].tolist(),
        "recent_true_neighborhood_coverage":int(np.unique(neighborhood_codes(grid[max(0,row-33):row-1])).size)}
    return result,attention


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    source=Path(__file__).resolve().parents[1]
    for variable,name in {"HF_HOME":"huggingface","XDG_CACHE_HOME":"","NANOCHAT_BASE_DIR":"nanochat","TORCH_HOME":"torch","TRITON_CACHE_DIR":"triton"}.items():
        os.environ[variable]=str(source/'.cache'/name)
    run=source/'artifacts/fullrow_baseline'
    output=run/('first_error_attention_all' if args.summary_only else 'first_error_attention')
    output.mkdir(exist_ok=True)
    state=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    cfg=state['config']
    model=build_model(65536,torch.device('cuda'),cfg['layers'],cfg['embd'],cfg['heads'])
    model.load_state_dict(state['model']);model.eval()
    del state
    records=[]
    for index,case in enumerate(json.loads(args.cases.read_text())):
        with (run/'eval_quadrants_200'/case['quadrant']/'predictions.jsonl').open() as handle:
            sample=next(r for r in map(json.loads,handle) if r['rule_id']==case['rule_id'] and r['seed_id']==case['seed_id'])
        grid=unpack_binary_grid(sample['ground_truth_grid'])
        pred=unpack_binary_grid(sample['predicted_rows'])
        late,late_attention=probe(model,grid,case['first_error_row'],case['first_error_column'])
        early,early_attention=probe(model,grid,2,case['first_error_column'])
        record={**case,'late':late,'early':early,
            'saved_wrong_bit':int(pred[case['first_error_row']-2,case['first_error_column']]),
            'first_error_reproduced':late['replayed_bit']!=late['true_bit']}
        if not args.summary_only:
            np.savez_compressed(output/f'case_{index}.npz',early_attention=early_attention,late_attention=late_attention,initial_rows=grid[:2],
                preceding_row=grid[case['first_error_row']-1])
        records.append(record)
        (output/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
