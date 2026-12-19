"""One real 256-row backward pass and short cached continuation; no checkpoints."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from ca.automaton import evolve
from ca.fullrow import covered_rows, encode, greedy_rollout
from scripts.ca_fullrow_train import build_model
from ca.training import _set_seed


def main():
    _set_seed(20260904)
    device=torch.device("cuda")
    grid=evolve(30,covered_rows(1,20261206)[0],256,boundary="periodic")
    encoded=encode(grid)
    model=build_model(64*256,device)
    tick=time.perf_counter()
    loss=model(torch.from_numpy(encoded["input_ids"])[None].to(device),targets=torch.from_numpy(encoded["targets"])[None].to(device))
    loss.backward()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-tick
    model.eval()
    generated=greedy_rollout(model,[grid[:4]],4)
    assert generated.shape==(1,2,64)
    assert np.all((generated==0)|(generated==1))
    report={"256_row_CE":float(loss.detach()),"forward_backward_s":elapsed,"max_memory_mb":torch.cuda.max_memory_allocated()/2**20,"short_rollout_shape":list(generated.shape),"checkpoint_files_saved":0}
    Path("artifacts/fullrow_baseline/smoke_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
