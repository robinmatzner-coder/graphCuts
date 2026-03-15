# Implementation Plan

## Decision

The paper in [main.tex](/Users/robin/graphCuts/main.tex) currently describes the ratio as something to maximize, but the implementation in this repository is planned around your corrected objective:

$$
x^\star \in \arg\min_x \frac{N(x)}{D(x) + \alpha}.
$$

Because this objective collapses to trivial partitions unless constrained, the implementation treats exact and learned partitions as nontrivial by default.

## Phase 1

The first deliverable is a single coherent pipeline with four components.

1. Dataset generation
   Produces structural graphs, sparse traffic graphs, node features, metadata, and exact labels when graph size is small enough.
2. Exact limiting-cut calculator
   Uses chunked brute-force enumeration on top of PyTorch tensors and runs on `mps`, `cuda`, or CPU.
3. Supervised MPNN learner
   Learns nodewise partition logits from exact labels, with symmetry-aware supervision.
4. Soft MPNN learner
   Learns nodewise soft decisions directly from a differentiable limiting-cut ratio with regularization.

## Shared representation

Every sample is stored as a dictionary with these keys:

- `node_features`: `float32[n, d]`
- `structural_edges`: `int64[2, m]` with undirected edges stored once as `u < v`
- `traffic_edges`: `int64[2, mt]` with undirected edges stored once as `u < v`
- `traffic_weights`: `float32[mt]`
- `num_nodes`: integer
- `metadata`: graph family, traffic regime, and generator parameters
- optional exact labels: `label_partition`, `label_ratio`, `label_numerator`, `label_denominator`

That same representation is consumed by the exact solver, the supervised trainer, and the soft trainer.

## Dataset generation plan

Structural graph families in the first cut:

- Erdős-Rényi
- Barabási-Albert
- Watts-Strogatz
- stochastic block model
- random geometric graph
- grid with random shortcuts

Traffic regimes in the first cut:

- sparse random
- community aligned
- community opposing
- hub dominated
- distance based
- low rank latent

Labels are computed exactly only up to a configurable graph size threshold. Larger graphs are still useful for the soft learner.

## Exact solver plan

The exact solver fixes one node to break label symmetry and enumerates the remaining `2^(n-1)` assignments in chunks. For each chunk it computes:

$$
N(x) = \sum_{(i,j)\in E_T} T_{ij} \mathbf{1}[x_i \oplus x_j],
$$

$$
D(x) = \sum_{(i,j)\in E} \mathbf{1}[x_i \oplus x_j],
$$

$$
R_\alpha(x) = \frac{N(x)}{D(x)+\alpha}.
$$

Invalid assignments are masked out if they violate nontriviality or cut-edge requirements.

## Model plan

The initial model is a custom dual-channel MPNN in plain PyTorch.

- structural message channel over the structural graph,
- traffic message channel over the sparse traffic graph,
- residual updates with layer normalization,
- scalar output logit per node.

This avoids a hard dependency on PyTorch Geometric and keeps accelerator support simpler across Apple Silicon and CUDA.

## Training plan

Supervised learner:

- symmetry-aware BCE against the exact label partition,
- evaluation by decoding logits into a hard partition and comparing its exact ratio to the label ratio.

Soft learner:

- minimize the soft ratio directly,
- add cut-activity, sharpness, and balance regularizers,
- evaluate with hard decoding plus exact discrete scoring.

## Immediate next upgrades

1. Add family-holdout and size-holdout dataset splits.
2. Add local-search refinement after sweep-cut decoding.
3. Add a ranking loss if the soft model is later used as a surrogate scorer inside search.
4. Add unit tests for exact solver correctness on tiny hand-constructed graphs.
