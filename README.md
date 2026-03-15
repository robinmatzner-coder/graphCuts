# graphCuts

Implementation scaffold for the limiting-cut methodology described in [main.tex](/Users/robin/graphCuts/main.tex).

This codebase is set up around four workstreams:

1. dataset generation across graph and traffic families,
2. exact limiting-cut calculation with GPU-accelerated brute-force search for small graphs,
3. supervised MPNN learning from exact partition labels,
4. soft MPNN learning from a differentiable limiting-cut loss.

## Important objective note

This implementation follows your clarification that limiting cut is an `argmin` of

$$
\frac{\text{traffic separated by the partition}}{\text{structural edges crossing the partition} + \alpha}.
$$

That objective is degenerate if trivial partitions are allowed, because assigning every node to the same side yields zero separated traffic. The exact solver and the training code therefore assume nontrivial partitions by default:

- both sides must contain at least one node,
- the cut must cross at least one structural edge,
- optional balance constraints can be added later if needed.

## Layout

- [docs/implementation_plan.md](/Users/robin/graphCuts/docs/implementation_plan.md)
- [scripts/generate_dataset.py](/Users/robin/graphCuts/scripts/generate_dataset.py)
- [scripts/evaluate_model.py](/Users/robin/graphCuts/scripts/evaluate_model.py)
- [scripts/run_baseline.py](/Users/robin/graphCuts/scripts/run_baseline.py)
- [scripts/train_supervised.py](/Users/robin/graphCuts/scripts/train_supervised.py)
- [scripts/train_soft.py](/Users/robin/graphCuts/scripts/train_soft.py)
- [src/graphcuts/data.py](/Users/robin/graphCuts/src/graphcuts/data.py)
- [src/graphcuts/exact.py](/Users/robin/graphCuts/src/graphcuts/exact.py)
- [src/graphcuts/models.py](/Users/robin/graphCuts/src/graphcuts/models.py)
- [src/graphcuts/objectives.py](/Users/robin/graphCuts/src/graphcuts/objectives.py)

## Environment

Install a PyTorch build that matches your accelerator setup first:

- Apple Silicon: use a recent PyTorch build with `mps` support.
- NVIDIA: use a CUDA-enabled PyTorch build.

Then install the package:

```bash
pip install -e .
```

## Quick start

Generate a mixed dataset with exact labels for graphs up to 18 nodes:

```bash
python scripts/generate_dataset.py --output data/processed/dataset.pt --num-samples 400 --max-exact-nodes 18 --num-workers 4 --compression xz
```

Generate a family-holdout or graph-size-holdout dataset:

```bash
python scripts/generate_dataset.py --output data/processed/family_holdout.pt --num-samples 400 --max-exact-nodes 12 --split-strategy family_holdout
python scripts/generate_dataset.py --output data/processed/size_holdout.pt --num-samples 400 --min-nodes 8 --max-nodes 12 --max-exact-nodes 12 --split-strategy graph_size_holdout --train-max-nodes 10 --val-max-nodes 11
```

You can speed up dataset generation with `--num-workers`. If Ray is installed, the generator creates one Ray task per sample shard, not per sample, and clamps the effective worker count to the number of shards. If Ray is unavailable, it automatically falls back to the local shard backend. In both cases the final dataset stays deterministic for a fixed seed, and the rich CLI shows one global sample-progress bar across all workers.

For space-constrained runs, `scripts/generate_dataset.py` also supports `--compression {none,gzip,xz}` and defaults to `xz`, which writes files like `dataset.pt.xz`. All training and evaluation scripts load compressed bundles transparently.

Train the supervised exact-label learner:

```bash
python scripts/train_supervised.py --dataset data/processed/dataset.pt --epochs 40 --device auto
```

Train the soft differentiable learner:

```bash
python scripts/train_soft.py --dataset data/processed/dataset.pt --epochs 40 --device auto
```

Both trainers support optional Weights & Biases logging. Install it with `pip install -e .[wandb]` and then pass `--wandb` plus your preferred metadata. Batch metrics are logged on every optimizer step, and epoch summaries are logged alongside them:

```bash
python scripts/train_soft.py \
  --dataset data/processed/dataset.pt \
  --epochs 40 \
  --eval-max-samples 64 \
  --wandb \
  --wandb-project graphcuts \
  --wandb-run-name soft-baseline
```

For faster large runs, both trainers also support `--eval-max-samples` so epoch-time evaluation only checks a prefix of the labelled train/validation splits instead of the full split. You can further cut monitoring overhead with `--eval-every 5`, and training-time evaluation skips local-search refinement by default unless you pass `--eval-refine`.

On CUDA devices, the trainers can also overlap data loading with `--loader-workers`, use automatic mixed precision by default, and optionally enable `--compile-model`. The compile flag is intentionally restricted to CUDA in this project because it is unreliable on the current macOS CPU/MPS stack.

The soft trainer also supports optional warm starts, temperature schedules, and supervised auxiliary loss on exact-labelled samples:

```bash
python scripts/train_soft.py \
  --dataset data/processed/dataset.pt \
  --init-checkpoint checkpoints/supervised.pt \
  --lambda-supervised 0.25 \
  --temperature 1.2 \
  --temperature-end 0.6
```

Evaluate a saved checkpoint:

```bash
python scripts/evaluate_model.py --dataset data/processed/dataset.pt --checkpoint checkpoints/supervised.pt --split test
```

Run the solver tests:

```bash
python -m unittest discover -s tests
```

Run the end-to-end baseline suite with plots and JSON reports:

```bash
python scripts/run_baseline.py --output-dir artifacts/baseline
```

The baseline runner benchmarks the exact solver, trains both learners on random, family-holdout, and graph-size-holdout splits, evaluates the saved checkpoints, and writes SVG plots plus JSON summaries.

## Current scope

The scaffold is intentionally narrow:

- exact solving is practical only for small graphs,
- batching is graph-list based rather than packed-graph optimized,
- decoding supports thresholding, sweep-cut, and greedy local-search refinement,
- dataset generation supports random, family-holdout, and graph-size-holdout protocols,
- tiny hand-constructed unit tests cover the exact solver,
- traffic is represented as a sparse weighted undirected edge list.

That is enough to get the full pipeline working before spending effort on performance engineering or larger-scale data infrastructure.

## Current baseline snapshot

The most recent end-to-end run is in `artifacts/baseline-pass2/`.

- Random split: supervised and soft models both reached about `0.09` test regret.
- Family holdout: the soft model was slightly better in the kept run, at about `0.086` test regret.
- Graph-size holdout: the supervised model was strongest, at about `0.088` test regret.

These numbers are not meant to be final, but they are sensible enough to use as a baseline while iterating on modeling and search.

## Soft-tuning snapshot

Soft-model tuning artifacts are in `artifacts/soft-tuning/`.

- Untuned soft test regret on the exact-labelled tuning set: about `0.094`.
- Best tuned soft run (`soft_hybrid_a.pt`): about `0.063` test regret.
- Supervised-only reference on the same split: about `0.039` test regret.

So the new hybrid soft setup materially improves over the earlier soft baseline, even though it still trails the exact-label supervised reference on tiny graphs.

## Large-graph snapshot

Large-graph artifacts are in `artifacts/large-graphs/`, using a graph-size holdout over roughly `96`--`192` nodes.

- Best plain large-graph soft baseline: validation decoded ratio about `7.99`, test decoded ratio about `11.19`.
- Warm-started large-graph soft variants stayed competitive but did not beat that objective on the kept run.
- End-to-end model plus decoding runtime on the 100s-node test graphs was roughly `0.39`--`0.46` seconds per graph on this machine.

That makes the current recommendation:

- use the hybrid soft setup for small/exact-labelled tuning,
- keep the plain soft large-graph configuration as the default large-scale baseline until a stronger transfer setup is found.
