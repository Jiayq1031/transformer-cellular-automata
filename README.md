# Transformer Cellular Automata

[中文说明](README.zh-CN.md) · [Research report in Chinese](results/README.md) · [Figures](results/figures/) · [Data tables](results/tables/)

Can a small Transformer infer a cellular automaton's rule from two rows and keep applying it beyond the longest trajectory it saw during training?

We trained a six-layer GPT on trajectories of up to 256 rows. On a matched set of 200 trajectories, **195 were exactly correct through 256 rows, 59 through 384, and 15 through 1,024**. The sharp change in exact accuracy prompted us to study where the first errors occur and how individual attention heads behave at those positions.

## Task

Each row is a periodic ring of 64 bits. Every cell updates synchronously from its left neighbor, itself, and its right neighbor. The first row contains all eight possible three-bit neighborhoods, so the transition from X0 to X1 determines the entire rule table.

```text
Prompt (129 tokens)                 Autoregressive continuation
BOS  X0[0] ... X0[63]  X1[0] ... X1[63]  →  X2[0]  X2[1] ... X1023[63]
```

The vocabulary consists of 0, 1 and BOS. The model sees no rule ID, row separator or future row. Training uses teacher forcing with loss on X2 onward. Free generation selects the more likely bit and retains the full history in the KV cache.

| Setting | Baseline |
|---|---|
| Architecture | 6 layers, 6 heads, width 384, RoPE, full causal attention |
| Training lengths | 32, 64, 128 and 256 total rows, sampled uniformly |
| Rule split | 200 training, 28 validation, 28 test |
| Training | 256,000 fresh samples, 4,000 optimizer steps |
| Selection | Lowest validation cross-entropy at step 3,500 |

## Results at 1,024 rows

Each trajectory contains 65,408 predicted bits. The two prompt rows are excluded from all accuracy denominators. Shorter horizons use prefixes of the same rollout.

| Rule | Initial state | Free bit accuracy | Teacher-forced bit accuracy | Exact rows | Exact trajectories |
|---|---|---:|---:|---:|---:|
| Seen | Seen | 80.42% | 97.20% | 47.47% | 8/50 |
| Seen | Unseen | 79.96% | 96.91% | 46.83% | 7/50 |
| Unseen | Seen | 77.11% | 94.65% | 34.11% | 0/50 |
| Unseen | Unseen | 76.46% | 93.82% | 34.15% | 0/50 |
| **All** | | **78.49%** | **95.65%** | **40.64%** | **15/200** |

The [matched evaluation](data/quadrants_200/design.json) reused completed predictions and covers only five of the 28 held-out rules. These figures describe that sample. Seen states are tied to the training stream up to the selected checkpoint.

![Cumulative errors, error rates, rule violations and fraction of trajectories with at least one error](results/figures/cumulative.png)

The top panels show cumulative wrong bits per trajectory and the fraction of wrong bits. The bottom panels show cumulative rule violations per trajectory and the fraction of trajectories with at least one error. The dashed line marks the longest training length.

A wrong cell may follow the true rule applied to a previously incorrect row. At 1,024 rows, **86.56% of wrong cells** fall into this category. We therefore track rule violations independently of disagreement with the reference trajectory.

## First errors and attention

Of the 185 trajectories with an error, 112 first failed between X256 and X287 and 135 first failed in column 0 or 63. [First-error distribution](results/figures/first_error.png) · [Per-trajectory records](results/tables/first_errors.csv)

- **Layer 4, head 2** concentrated on the previous row's local neighborhood. Across 174 reproduced first errors, mean attention to the three neighbors fell from 63.88% at the same column in X2 to 23.37% at the first error.
- **Layer 6, head 2** attended to historical outputs whose generating neighborhood matched the current one. In eight selected full attention traces, mean mass on these outputs fell from 83.55% to 16.52%. [Pattern frequencies and per-instance weights](results/figures/l6h2_pattern_frequency.png)

The measurements are descriptive. The early controls differ in context length and may have different neighborhoods. Establishing a causal role for either head would require further tests.

## Run the project

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. The CPU test suite uses small synthetic examples and does not require a checkpoint.

```bash
uv sync --extra cpu --group dev
uv run --no-sync python -m pytest -q
```

For a new training run on a CUDA machine, use a fresh output directory.

```bash
uv sync --extra gpu --group dev
uv run --no-sync python -m scripts.ca_fullrow_train --manifest data/manifests/split_fullrow_baseline.json --run-dir artifacts/new_run
```

To evaluate the fixed 200-case plan, run the following in Bash. Keep the original sampling configuration and checkpoint selection when interpreting which training examples were seen.

```bash
for group in train_rule_train_state train_rule_test_state test_rule_train_state test_rule_test_state; do
  uv run --no-sync python -m scripts.ca_fullrow_eval artifacts/new_run/best.pt \
    --manifest data/manifests/split_fullrow_baseline.json \
    --sample-plan "data/quadrants_200/$group.plan.json" --quadrant "$group" \
    --output-dir "artifacts/new_run/eval_quadrants_200/$group"
done
```

Omitting the sample plan and quadrant evaluates the full test split by default. The [baseline configuration](configs/ca_fullrow_baseline.toml), [task implementation](ca/fullrow.py), [training code](scripts/ca_fullrow_train.py) and [evaluation code](scripts/ca_fullrow_eval.py) describe the protocol.

The repository includes the report, summary tables and figures. Checkpoints, raw predictions, full attention traces and historical experiments stay outside Git. The [offline summary script](scripts/ca_fullrow_summary.py) reads the original local experiment archive described in the [Chinese guide](README.zh-CN.md). The published tables can be read directly without that archive.

## Acknowledgements and license

The GPT implementation and supporting modules in [nanochat/](nanochat/) come from Andrej Karpathy's [nanochat at 92d63d4](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd). This project develops the cellular automaton task, data generation, training and evaluation protocols, and attention analyses. The [MIT license](LICENSE) retains the upstream notice.
