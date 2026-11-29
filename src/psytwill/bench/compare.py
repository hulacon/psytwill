"""Paired comparison of two arms on one task: the difference, its CI, and a verdict.

Two runs of the same task (two models, or one model in two modes) score the
same items. Comparing their separate CIs answers the wrong question and is
conservative; the CI that matters is the one on the per-item difference,
resampled over the task's unit. This module joins the two items files on the
items they share, refuses a pair whose scoring parameters differ or whose
sidecars carry different ``bench_schema_version`` values (:func:`check_schema`),
and bootstraps the difference ``a - b``:

- ``retrieval``: per item, the two directions' scores averaged; resampled over
  stimuli when the runs scored within stimulus, else over items. ``top1``'s
  chance is 1/n_candidates, so when the joined items' candidate counts differ
  (zero-shot against mapped) its difference is kept but marked
  ``top1_comparable: false`` with verdict ``n/a``; ``pct_beaten`` (chance .5
  at any count) is compared as usual.
- ``oddoneout``: per triplet, correct (1, 0, or 1/k on a k-way tie); resampled over triplets.
- ``congruence``: per outcome, the within-subject Spearman of each arm,
  differenced per subject and averaged over subjects; pairs resampled within
  subject with the same draw for both arms, subjects fixed.
- ``rdm``: mean participant Spearman, a - b and a / b; items resampled with
  the RDMs rebuilt per draw, the same draws for both arms (``rdm.compare_rdm``).
- ``rating``: per dimension, out-of-fold r, a - b and a / b; items resampled
  (``rating.compare_rating``).
- ``boundary``: per statistic, the film-SD effect, a - b and a / b on the
  boundaries both runs kept; films resampled within annotator
  (``boundary.compare_boundary``).

Verdict: ``win`` when the CI lies above 0, ``loss`` below, ``tie`` otherwise.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from psytwill.exceptions import BenchError

from .core import bootstrap_mean, in_subset, paired_bootstrap, stimulus_of

# Parameters two runs must share for their items to be comparable. Mode and
# metric may differ (a zero-shot arm against a mapped one is a legitimate
# comparison only if the panel says so; that is the caller's call), but the
# item set, folds and grouping may not.
MUST_MATCH = {
    "retrieval": ("n_splits", "seed", "within_stimulus", "target_segments", "target_window", "query_segments",
                  "query_window", "drop_ids"),
    "oddoneout": ("triplets", "split", "only_ids"),
    "congruence": ("pairs", "n_splits", "seed"),
    "rdm": ("pairs", "seed", "drop_ids"),
    "rating": ("ratings", "outcomes", "n_splits", "seed", "drop_ids"),
    "boundary": ("boundaries", "cuts", "durations", "level", "window", "tol", "exclude", "seed", "drop_ids"),
}


def verdict(ci: dict) -> str:
    if ci["lo"] > 0:
        return "win"
    if ci["hi"] < 0:
        return "loss"
    return "tie"


def check_params(task: str, pa: dict, pb: dict) -> None:
    if task not in MUST_MATCH:
        raise BenchError(f"no paired comparison is defined for task {task!r}")
    bad = [k for k in MUST_MATCH[task] if pa.get(k) != pb.get(k)]
    if bad:
        raise BenchError(f"the two {task} runs differ in {bad}: "
                         + "; ".join(f"{k}: {pa.get(k)!r} vs {pb.get(k)!r}" for k in bad))


def _schema_key(v) -> tuple:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (-1,)


def check_schema(sides: dict[str, dict]) -> None:
    """Refuse runs whose sidecars were written under different bench schemas (or carry none).

    A bench schema bump marks a change that moves the values themselves, so a
    run written before it and one written after are not scored the same way,
    even with the same parameters. ``sides`` maps a name for each run (a or b,
    or a path) to its sidecar. Every bench sidecar has carried
    ``bench_schema_version``; one without it cannot be dated and is treated as
    the older side.
    """
    vers = {name: sd.get("bench_schema_version") for name, sd in sides.items()}
    if None not in vers.values() and len(set(map(str, vers.values()))) == 1:
        return
    newest = max((v for v in vers.values() if v is not None), key=_schema_key, default=None)
    older = [n for n, v in vers.items() if v is None or str(v) != str(newest)]
    raise BenchError("the runs were written under different bench schemas ("
                     + ", ".join(f"{n}: {v if v is not None else 'none recorded'}" for n, v in vers.items())
                     + "), and values moved between them; rerun the older side ("
                     + ", ".join(older) + ") with this psytwill before comparing")


def _view_keys(side: dict) -> set:
    from psytwill.views import view_record_key

    return {view_record_key(r) for r in (side.get("view") or {}).values()}


def check_views(a: dict, b: dict, *, allow: bool = False) -> dict:
    """Two runs read through different metric views are not one comparison (rule 4.3).

    Both sidecars must carry a view for this to bite: a raw extractor arm (a
    reference such as E) declares none, and that pairing is recorded, not
    refused. ``allow`` compares different views on purpose (a view sweep).
    """
    ka, kb = _view_keys(a), _view_keys(b)
    rec = {"a": a.get("view") or {}, "b": b.get("view") or {}, "same": ka == kb,
           "checked": bool(ka and kb), "allowed_different": False}
    if ka and kb and ka != kb:
        if not allow:
            raise BenchError("the two runs read different metric views (alpha, g, k' or fit differ); pass "
                             "--views-differ to compare them on purpose")
        rec["allowed_different"] = True
    return rec


def _joined(a: pd.DataFrame, b: pd.DataFrame, key: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
    for name, d in (("a", a), ("b", b)):
        if d.duplicated(list(key)).any():
            raise BenchError(f"items file {name} repeats a key {list(key)}; it cannot be joined item by item")
    m = a[[*key, *cols]].merge(b[[*key, *cols]], on=list(key), suffixes=("_a", "_b"), how="inner")
    if len(m) < max(len(a), len(b)):
        raise BenchError(f"only {len(m)} of {len(a)} / {len(b)} items are in both runs; a paired comparison "
                         "needs the same items on both sides")
    return m


def _retrieval_stats(m: pd.DataFrame, within_stimulus: bool, n_boot: int, seed: int) -> dict:
    unit = m["stimulus_id"].map(stimulus_of).to_numpy() if within_stimulus else None
    # top1's chance is 1/n_candidates: two arms scored among different candidate counts differ by that alone
    comparable = bool(np.allclose(m["n_candidates_a"], m["n_candidates_b"]))
    out: dict = {"n_items": int(len(m)), "top1_comparable": comparable}
    for stat in ("pct_beaten", "top1"):
        # pct_beaten's chance is 0.5 whatever the candidate count; top1's varies per item, so no retention
        pb = paired_bootstrap(m[f"{stat}_a"], m[f"{stat}_b"], unit, chance=0.5 if stat == "pct_beaten" else None,
                              n_boot=n_boot, seed=seed)
        call = "n/a" if stat == "top1" and not comparable else verdict(pb["diff"])
        out[stat] = {"a": pb["a"]["mean"], "b": pb["b"]["mean"], "diff": pb["diff"], "verdict": call,
                     "a_interval": pb["a"], "b_interval": pb["b"]}
        if "retention" in pb:
            out[stat] |= {"retention": pb["retention"], "retention_chance": pb["retention_chance"],
                          "retention_defined": pb["retention_defined"]}
    return out


def compare_retrieval(a: pd.DataFrame, b: pd.DataFrame, *, within_stimulus: bool, n_boot: int = 2000,
                      seed: int = 0, subsets: dict[str, set[str]] | None = None) -> tuple[pd.DataFrame, dict]:
    """Paired a - b per item (both directions averaged), and retention against b for ``pct_beaten``.

    ``subsets`` ({name: ids}) repeats the comparison on the items whose label
    or stimulus is listed, each with its own resampling over its own units.
    ``top1_comparable`` (per comparison and per subset) is false when an item
    was scored among different candidate counts in the two runs; ``top1``'s
    verdict is then ``n/a``.
    """
    def per_item(d):
        return d.assign(top1=d["top1"].astype(float)).groupby("stimulus_id", as_index=False)[
            ["pct_beaten", "top1", "n_candidates"]].mean()

    m = _joined(per_item(a), per_item(b), ["stimulus_id"], ["pct_beaten", "top1", "n_candidates"])
    for stat in ("pct_beaten", "top1"):
        m[f"{stat}_diff"] = m[f"{stat}_a"] - m[f"{stat}_b"]
    summary = {"ci_unit": "stimulus" if within_stimulus else "item"}
    summary |= _retrieval_stats(m, within_stimulus, n_boot, seed)
    if subsets:
        summary["subsets"] = {}
        for name, ids in subsets.items():
            keep = in_subset(m["stimulus_id"], ids)
            if not keep.any():
                raise BenchError(f"subset {name!r} matches no compared item")
            summary["subsets"][name] = _retrieval_stats(m[keep], within_stimulus, n_boot, seed)
    return m, summary


def compare_oddoneout(a: pd.DataFrame, b: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0
                      ) -> tuple[pd.DataFrame, dict]:
    cols = ["item1", "item2", "item3", "odd"]
    if len(a) != len(b) or not (a[cols].astype(str).values == b[cols].astype(str).values).all():
        raise BenchError("the two oddoneout items files do not list the same triplets in the same order")
    m = a[cols].copy()
    m["correct_a"] = a["correct"].astype(float).to_numpy()
    m["correct_b"] = b["correct"].astype(float).to_numpy()
    m["correct_diff"] = m["correct_a"] - m["correct_b"]
    ci = bootstrap_mean(m["correct_diff"], n_boot=n_boot, seed=seed)
    return m, {"n_items": int(len(m)), "ci_unit": "triplet",
               "accuracy": {"a": float(m["correct_a"].mean()), "b": float(m["correct_b"].mean()), "diff": ci,
                            "verdict": verdict(ci)}}


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def compare_congruence(a: pd.DataFrame, b: pd.DataFrame, outcomes: Sequence[str], *, n_boot: int = 2000,
                       seed: int = 0) -> tuple[pd.DataFrame, dict]:
    key = ["subject", "image_id", "word_id"]
    a = a.astype({k: str for k in key})
    b = b.astype({k: str for k in key})
    for name, d in (("a", a), ("b", b)):
        missing = [o for o in outcomes if o not in d.columns]
        if missing:
            raise BenchError(f"outcome column(s) {missing} are not in items file {name}")
    m = _joined(a[[*key, "congruence", *outcomes]], b[[*key, "congruence"]], key, ["congruence"])
    m = m.merge(a[[*key, *outcomes]], on=key, how="left")
    ob = m[key].merge(b[[*key, *outcomes]], on=key, how="left")
    differ = [o for o in outcomes if not np.allclose(m[o].to_numpy(dtype=float), ob[o].to_numpy(dtype=float),
                                                      equal_nan=True)]
    if differ:
        raise BenchError(f"the two runs carry different {differ} for the same pairs; they were scored against "
                         "different outcomes")
    summary: dict = {"n_items": int(len(m)), "ci_unit": "pairs within subject; subjects fixed"}
    for oc in outcomes:
        rng = np.random.default_rng(seed)  # each outcome's draws do not depend on which others are listed
        per_sub, boots = {}, []
        for s, d in m.groupby("subject"):
            d = d[d[oc].notna() & np.isfinite(d["congruence_a"]) & np.isfinite(d["congruence_b"])]
            xa, xb, y = d["congruence_a"].to_numpy(), d["congruence_b"].to_numpy(), d[oc].to_numpy(dtype=float)
            ra, rb = _rho(xa, y), _rho(xb, y)
            per_sub[s] = {"rho_a": ra, "rho_b": rb, "diff": ra - rb, "n": int(len(y))}
            draws = rng.integers(0, len(y), size=(n_boot, len(y))) if len(y) >= 3 else None
            boots.append(np.array([_rho(xa[k], y[k]) - _rho(xb[k], y[k]) for k in draws]) if draws is not None
                         else np.full(n_boot, np.nan))
        mean_b = np.nanmean(np.vstack(boots), axis=0)
        diff = float(np.nanmean([v["diff"] for v in per_sub.values()]))
        ci = {"mean": diff, "lo": float(np.nanquantile(mean_b, .025)), "hi": float(np.nanquantile(mean_b, .975)),
              "n": sum(v["n"] for v in per_sub.values()), "n_units": len(per_sub)}
        summary[oc] = {"a": float(np.nanmean([v["rho_a"] for v in per_sub.values()])),
                       "b": float(np.nanmean([v["rho_b"] for v in per_sub.values()])),
                       "diff": ci, "verdict": verdict(ci), "per_subject": per_sub}
    return m, summary
