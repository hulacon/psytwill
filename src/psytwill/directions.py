"""Per-direction properties of a fitted block: how its members share each direction, and how stable it is.

A block (:class:`psytwill.space.BlockMap`) is a PCA over its members'
whitened columns side by side, so each direction's loading vector splits into
one part per member. This module reads two things off each direction d:

- **Member energy** ``e_md``: the squared norm of d's loading on member m's
  columns. The loading vectors are unit-norm, so ``e_md`` sums to 1 over the
  members. It is a share of d's direction, in the block's whitened metric;
  it says nothing about how well a member predicts d.
- **Universality** ``u_d``: the participation ratio of d's member energies,
  over the member count, ``(sum_m e_md)^2 / sum_m e_md^2 / M``. It runs from
  ``1/M`` (one member carries d) to 1 (every member equally). It is symmetric:
  no member predicts another, so a one-column member cannot be trivially
  "shared". It can hold at most one direction's worth of energy.

And, from two fits of the same block on disjoint halves of the fit corpus:

- **Reliability** ``rho_d``: the correlation of d's scores between the two
  half fits, each aligned to the reference fit (:func:`direction_reliability`).
  A Procrustes alignment is cross-fitted (rotation fitted on one part of the
  rows, rho scored on the other), so it does not fit noise into rho. The two
  parts are whole units (sha256 parity of each row's unit id, as
  :func:`psytwill.shared_unique.unit_halves`) when row labels are given, and
  alternating rows otherwise.
  A low-eigenvalue direction that one member carries alone may be a noisy
  estimate, and that alone would lower any score read from it.

:func:`direction_table` writes one row per direction (``component``,
``eigenvalue``, ``u``, optionally ``rho``), the per-direction table that
mmmdata's ``scripts/braintwill_encoding/universality.py read`` takes;
:func:`member_energy` keeps the per-member energies in long form, for splits
by member type.

    python -m psytwill.directions <fit manifest.json> --out <table.csv> [--energy <energy.csv>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from psytwill.exceptions import SpaceError
from psytwill.shared_unique import unit_halves, unit_of

#: How each half fit is aligned to the reference before its scores are correlated.
ALIGNMENTS = ("procrustes", "sign")


def _member_slices(block_map) -> dict[str, slice]:
    out, start = {}, 0
    for m in block_map.members:
        w = int(block_map.whiteners[m].rank)
        out[m] = slice(start, start + w)
        start += w
    if start != block_map.block_components.shape[1]:
        raise SpaceError(f"the members' whitened ranks sum to {start}, but the block's components have "
                         f"{block_map.block_components.shape[1]} columns")
    return out


def member_energy(block_map, k: int | None = None) -> pd.DataFrame:
    """Each direction's energy on each member: long form, one row per (component, member).

    ``energy`` is normalised over members, so it sums to 1 per component (the
    loading vectors are unit-norm, so this is a guard against rounding, not a
    rescale). ``width`` is the member's whitened rank.
    """
    V = np.asarray(block_map.block_components, dtype=float)
    if k is not None and int(k) < 1:
        raise SpaceError(f"k must be >= 1 direction; got {k}")
    k = V.shape[0] if k is None else min(int(k), V.shape[0])
    sl = _member_slices(block_map)
    E = np.stack([(V[:k, s] ** 2).sum(axis=1) for s in sl.values()], axis=1)  # (k, M)
    tot = E.sum(axis=1, keepdims=True)
    if not (tot > 0).all():
        raise SpaceError("a block direction has zero loading on every member")
    E = E / tot
    members = list(sl)
    return pd.DataFrame({
        "component": np.repeat(np.arange(k), len(members)),
        "member": members * k,
        "width": [sl[m].stop - sl[m].start for m in members] * k,
        "energy": E.ravel(),
    })


def universality(energy: np.ndarray) -> np.ndarray:
    """``u_d`` from a (directions x members) energy matrix: participation ratio over member count."""
    E = np.asarray(energy, dtype=float)
    if E.ndim != 2 or E.shape[1] < 1:
        raise SpaceError(f"energy must be (directions x members); got shape {E.shape}")
    if (E < 0).any():
        raise SpaceError("member energies must be non-negative")
    s = E.sum(axis=1)
    q = (E ** 2).sum(axis=1)
    if not (q > 0).all():
        raise SpaceError("a direction has zero energy on every member")
    return (s ** 2) / q / E.shape[1]


def _rotation(S: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Orthogonal R minimising ||S R - ref||: S's k directions rotated onto the reference's."""
    U, _, Vt = np.linalg.svd(S.T @ ref, full_matrices=False)
    return U @ Vt


def _colwise_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.einsum("ij,ij->j", a, b)
    den = np.sqrt(np.einsum("ij,ij->j", a, a) * np.einsum("ij,ij->j", b, b))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _align(S: np.ndarray, ref: np.ndarray, how: str) -> np.ndarray:
    if how == "procrustes":
        return S @ _rotation(S, ref)
    # sign: direction d stays direction d, flipped to correlate positively with the reference's d
    sgn = np.sign(np.einsum("ij,ij->j", S, ref))
    sgn[sgn == 0] = 1.0
    return S * sgn


def _cross_fit_parts(n: int, labels, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the cross-fit's two parts: whole units by hash parity, else alternating rows."""
    if labels is None:
        idx = np.arange(n)
        return idx[0::2], idx[1::2]
    side = unit_halves(labels, seed)
    parts = (np.flatnonzero(side == 0), np.flatnonzero(side == 1))
    if not len(parts[0]) or not len(parts[1]):
        n_units = len({unit_of(lab) for lab in labels})
        raise SpaceError(f"the {n} finite rows' {n_units} unit(s) all fall in one part of the cross-fit "
                         f"(sha256 parity, seed {seed}), so the other part is empty; give rows from more "
                         "units, another seed, or align='sign'")
    return parts


def direction_reliability(reference, half_a, half_b, *, align: str = "procrustes",
                          labels=None, seed: int = 0) -> np.ndarray:
    """``rho_d``: correlation of each direction's scores between two half fits, after aligning both to ``reference``.

    All three are (rows x k) block scores on the **same rows** (typically every
    row, projected through each fit). Each half is centred and aligned to the
    centred reference, then direction d's correlation between the aligned
    halves is ``rho_d``. Rows with a non-finite value in any of the three are
    dropped.

    ``align``:

    - ``"procrustes"`` (default): one orthogonal rotation of the half's k
      directions onto the reference's. It absorbs sign flips and rotations
      among near-equal eigenvalues, so ``rho_d`` asks whether the half's
      k-dimensional span reproduces the reference's direction d. It is lenient
      inside the span: a direction is penalised only as far as the halves'
      spans differ from the reference's around it. The rotation is
      **cross-fitted**: the finite rows are split into two parts (alternating
      rows, or whole units by hash parity when ``labels`` are given; see
      below), the rotation is fitted on one part and rho scored on the other,
      then the roles swapped and the two rhos averaged, each part centred on
      its own rows. A rotation fitted
      on the rows it is scored on fits noise once k is a sizeable share of the
      rows (rho on independent noise is then clearly positive); fitted on
      other rows it cannot. It needs 3 finite rows in each part, and at least
      k + 1: a part's centred rank is at most its rows - 1, and below k the
      rotation is arbitrary on the leftover directions, which drags rho on a
      real signal down. Fewer are refused.

      ``labels`` (one per row of the inputs) forms the two parts from whole
      units: a row's unit is its label's first key part
      (:func:`psytwill.shared_unique.unit_of`, the stimulus id, so a bare unit
      id works too), and a unit's side is the sha256 parity of
      ``"<seed>:<unit>"`` (:func:`psytwill.shared_unique.unit_halves`). The
      frames of one unit stay in one part, and the parts mix corpora and
      stimulus sets rather than following the rows' order. Without
      ``labels`` the parts are alternating finite rows. A split that leaves a
      part empty is refused. ``labels`` and ``seed`` (default 0) shape only
      this split; ``"sign"`` does not use them.
    - ``"sign"``: no rotation, each half's direction d flipped to agree with
      the reference's d. Strict: two near-equal eigenvalues that swap order
      between halves score low although the span is stable.
    """
    if align not in ALIGNMENTS:
        raise SpaceError(f"align must be one of {', '.join(ALIGNMENTS)}; got {align!r}")
    R, A, B = (np.asarray(x, dtype=float) for x in (reference, half_a, half_b))
    if R.ndim != 2 or A.shape != R.shape or B.shape != R.shape:
        raise SpaceError(f"reference and both halves must be (rows x k) of one shape; got "
                         f"{R.shape}, {A.shape}, {B.shape}")
    if labels is not None:
        labels = [str(x) for x in labels]
        if len(labels) != R.shape[0]:
            raise SpaceError(f"labels has {len(labels)} entries; the inputs have {R.shape[0]} rows")
    keep = np.isfinite(R).all(1) & np.isfinite(A).all(1) & np.isfinite(B).all(1)
    if keep.sum() < 3:
        raise SpaceError(f"only {int(keep.sum())} rows are finite in the reference and both halves")
    if align == "sign":
        R, A, B = (x[keep] - x[keep].mean(0) for x in (R, A, B))
        return _colwise_corr(_align(A, R, align), _align(B, R, align))
    R, A, B = (x[keep] for x in (R, A, B))
    n = R.shape[0]
    parts = _cross_fit_parts(n, None if labels is None else [lab for lab, k in zip(labels, keep) if k], seed)
    if min(len(p) for p in parts) < 3:
        raise SpaceError(f"a cross-fitted Procrustes alignment needs 3 finite rows in each of the two row parts "
                         f"of the cross-fit; the parts have {len(parts[0])} and {len(parts[1])} of the {n} rows "
                         "finite in the reference and both halves")
    k = R.shape[1]
    if min(len(p) for p in parts) - 1 < k:
        raise SpaceError(f"a cross-fitted Procrustes alignment of {k} directions is underdetermined: the parts "
                         f"have {len(parts[0])} and {len(parts[1])} rows, so a part's centred rank is at most "
                         f"{min(len(p) for p in parts) - 1} < k and its rotation is arbitrary on the rest; "
                         f"give each part at least k + 1 = {k + 1} finite rows, fewer directions, or align='sign'")
    rhos = []
    for fit_rows, score_rows in (parts, parts[::-1]):
        Rf, Af, Bf = (x[fit_rows] - x[fit_rows].mean(0) for x in (R, A, B))
        As, Bs = (x[score_rows] - x[score_rows].mean(0) for x in (A, B))
        rhos.append(_colwise_corr(As @ _rotation(Af, Rf), Bs @ _rotation(Bf, Rf)))
    return np.mean(rhos, axis=0)


def direction_table(block_map, k: int | None = None, rho=None) -> pd.DataFrame:
    """One row per direction: ``component``, ``eigenvalue``, ``u`` and, when given, ``rho``."""
    E = member_energy(block_map, k)
    kk = int(E["component"].max()) + 1
    mat = E["energy"].to_numpy(float).reshape(kk, -1)
    out = pd.DataFrame({
        "component": np.arange(kk),
        "eigenvalue": np.asarray(block_map.block_eigenvalues, dtype=float)[:kk],
        "u": universality(mat),
    })
    if rho is not None:
        r = np.asarray(rho, dtype=float)
        if r.shape != (kk,):
            raise SpaceError(f"rho has shape {r.shape}; the table has {kk} directions")
        out["rho"] = r
    return out


def main(argv=None) -> int:
    from psytwill.space import load_fit

    ap = argparse.ArgumentParser(prog="python -m psytwill.directions",
                                 description="Per-direction table (component, eigenvalue, u) of a fitted block.")
    ap.add_argument("manifest", help="a block fit's manifest (.json beside its .npz)")
    ap.add_argument("--out", required=True, help="table path (.csv or .parquet)")
    ap.add_argument("--energy", help="also write the long per-member energies here")
    ap.add_argument("--k", type=int, help="only the first k directions (default: all the fit kept)")
    a = ap.parse_args(argv)
    fit = load_fit(a.manifest)
    t = direction_table(fit.map, a.k)
    frames = [(Path(a.out), t)] + ([(Path(a.energy), member_energy(fit.map, a.k))] if a.energy else [])
    for path, df in frames:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False) if path.suffix == ".parquet" else df.to_csv(path, index=False)
    print(f"wrote {a.out}: {len(t)} directions over {len(fit.members)} members")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
