"""Benchmark harness: score any stimulus embedding on a task, one protocol for every model.

A *model* here is whatever a feature table carries under one ``model`` name —
a battery member (``ebind``, ``clip``), a psytwill-space family
(``pspace_v``), or a baseline built by psytwill's own code path. The harness
never knows which; every model goes through the same task code, the same
folds and the same bootstrap, so a difference between two scores is a
difference between the embeddings.

Tasks (each module exposes one scoring function and writes per-item rows, so
a CI is always recomputable from the output alone):

- ``retrieval``   — cross-modal identification between two keyed sets
- ``oddoneout``   — triplet odd-one-out against human choices
- ``nextwindow``  — identify a film's next window among its other windows
- ``congruence``  — per-pair cross-modal similarity scored against
  per-pair human outcomes (ratings, memory)
- ``rdm``         — model item distances against human dissimilarity
  judgements (RSA), with item-bootstrap CIs and noise-ceiling bounds
- ``rating``      — mapped prediction of each item's mean human rating
- ``boundary``    — a film grid's change (and slow-feature prediction error)
  at annotated event boundaries against cut-matched controls

Every task has a ``zero-shot`` mode (raw cosine; only meaningful when both
sides share one trained space, e.g. EBind image vs EBind text) and a
``mapped`` mode (cross-validated ridge between the two sides, held-out
items only), which is the mode that is comparable across models.
"""

#: 0.2: sidecars carry `view` ({input: metric view record}, psytwill-space 0.3.0
#: rule 9.5); `compare` refuses two runs read through different views unless told.
#: 0.3: same sidecar format, moved values. Boundaries snap to the grid and an
#: edge boundary is dropped (counted in `n_dropped`); grouped CV folds shuffle
#: with the seed (nextwindow's film folds too); odd-one-out ties give 1/k
#: credit; prototypes average unit-normalised replicates and rescale by their
#: mean norm; rdm ceilings average within-participant ranks scaled to (0, 1);
#: plus bug fixes that move values. `compare` and `select` refuse runs whose
#: bench_schema_version differs, or is missing.
BENCH_SCHEMA_VERSION = "0.3"
