"""The membership pass: one declared pass per release (psytwill-space 0.3.0 rules 6.1-6.10).

Two halves around ordinary ``space fit`` jobs:

- :func:`plan` reads one **prereg** (TOML, written before any number) and the
  base block's fit manifest. It freezes both by sha256 and writes the fit
  list: one leave-one-member-out fit per incumbent (rule 6.4), one guard fit
  per nameable incumbent (rule 6.5) and one coverage fit per candidate (rule
  6.7's "not covered" half). Every fit is ``space fit --like <base>``: a
  left-out member is scored as an outside target by an OLS map from the
  block's scores, at its own scale. Leave-one-out and candidate fits read at
  the base block's k (DECIDED 2026-11-28). A guard reads at the place-all k
  (``--fixed-k-rule place-all``, DECIDED 2026-12-10): the largest k at which
  its block places every scored row, so a thin gated member in the nameable
  rest cannot leave most rows unplaced. A candidate that declares split
  ``members`` gets one coverage fit scoring each member.
- :func:`decide` reads those manifests plus the declared **evidence** files
  for the reads psytwill does not run itself (V0 validity, the gap gain, the
  external brain add-one). It applies rule 6.2's order with the prereg's
  thresholds and writes the dispositions and their evidence. It refuses when
  the prereg or the base changed after ``plan`` (rule 6.1: nothing is amended
  mid-pass).

Rule 6.2's order, as :func:`decide` applies it:

1. **V0 validity** (new members only, 6.3). A column passes when its
   permutation p, family-wise over the candidate's columns, is below
   ``validity.alpha`` (.01), and it is item-level and beyond the nearest
   existing member. The prereg fixes the adjustment: Holm here, or max-T
   already applied in the evidence. A candidate passes V0 when at least one
   column passes. A candidate the prereg declares ``validity_waived`` (with
   its reason) has no V0.
2. **Redundancy** (6.4). An incumbent is covered when its leave-one-out fit
   recovers >= ``covered_floor`` (.80) in the worst scored cell. A fit with
   no scoreable cell (below ``rows_per_param`` placed training rows per map
   parameter, 10) keeps the member as ``coverage_unscoreable``. A candidate
   in that state is declined, because the AND rule needs "not covered"
   shown.
3. **Nameable guard** (6.5). A covered nameable incumbent stays covered only
   if its guard fit (the nameable rest alone) also recovers it at the floor.
   An incumbent with no nameable rest is protected. A nameable member pruned
   anyway keeps its name as an axis-glossary label.
4. **Keep-if-unique** (6.6). A covered, unprotected incumbent stays only on a
   positive external add-one brain read. A subject passes when its smallest
   Holm-adjusted one-sided p (over the read's family) is below
   ``rescue.holm_alpha`` (.025). The member is rescued when the passing
   share is >= ``rescue.min_subject_share`` (2/3) and the median ΔR² >=
   ``rescue.min_median_delta_r2`` (.002). With ``rescue.available`` false
   (no external set for the modality) there is no rescue.
5. **Entry, the AND rule** (6.7). A candidate enters when it passes V0, is
   not covered by the base block, and shows a gap gain. In the ``feature``
   form, a gap gain is at least one target whose permutation p (null with
   refit), Holm-adjusted over the targets, is below ``entry.alpha`` (.05)
   with a positive gain. In the ``brain`` form (an external-brain register),
   it is rule 6.6's read in at least one target section. A candidate with
   split ``members`` enters with the members shown not covered.
6. **Joint prune** (the 0.2.x precedent: joint, then greedy prune sets).
   Each incumbent is judged on its own leave-one-out fit, so two members
   that cover each other could both be pruned, losing what they carried.
   The prune set is therefore walked greedily, highest single-member
   coverage first. A member joins the set when a fit leaving out the set so
   far plus it still covers every member of the set at the floor;
   otherwise it is kept (``kept_joint_coverage``). Each step after the first
   needs one fit (``joint__<members>``), which :func:`decide` lists in
   ``fits_joint.txt``. Run it, then decide again.
7. **Attached tier** (6.8). It holds the base fit's class-5 auto-moves
   (``auto``) plus the prereg's ``[[attached]]`` declarations (``bar`` |
   ``decided``).

The Holm forms follow the 0.2.x pass these rules carry (family-wise per
candidate, per subject, per target family).
"""

from __future__ import annotations

import hashlib
import json
import math
import shlex
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from psytwill.exceptions import SpaceError

# 1.1: guards at the place-all k (plan fits carry k_rule); a candidate may declare
# split `members` (coverage per member, `members_admitted`, `admitted_members`) and
# `validity_waived`; validity `adjustment`; gap `form` (feature | brain); rescue
# evidence may list per-ROI `targets`
# 1.2: a one-member block keeps its member as `sole_member` (no leave-one-out fit); declared
# validity columns, gap targets and rescue targets must equal the evidence's
MEMBERSHIP_SCHEMA_VERSION = "1.2"
MEMBERSHIP_RULE = "psytwill-space 0.3.0 rules 6.1-6.10"
DEFAULTS = {
    "covered_floor": 0.80,
    "rows_per_param": 10.0,
    # adjustment: how column p-values are made family-wise. "holm" applies Holm here;
    # "max_t" reads each column's p as already max-T adjusted (Westfall-Young single
    # step), the 0.2.x form when Holm at .01 over many columns can't be resolved
    "validity": {"alpha": 0.01, "adjustment": "holm"},
    # alpha: Holm over targets for a feature register's gap (rule 6.7). brain_*: an
    # external-brain register's gap, read in rule 6.6's form per target section
    "entry": {"alpha": 0.05, "brain_holm_alpha": 0.025, "brain_min_subject_share": 2 / 3,
              "brain_min_median_delta_r2": 0.002},
    # targets: the sections (ROIs) the per-ROI rescue form is read in; declared, the evidence must list
    # exactly these (no section added or dropped after the prereg)
    "rescue": {"available": True, "holm_alpha": 0.025, "min_subject_share": 2 / 3, "min_median_delta_r2": 0.002,
               "targets": []},
}
GAP_KEYS = {"name", "register", "form", "targets", "note"}
VALIDITY_ADJUSTMENTS = ("holm", "max_t")
GAP_FORMS = ("feature", "brain")
PASS_KEYS = {"name", "block", "base", "out", "covered_floor", "rows_per_param"}
TOP_KEYS = {"pass", "nameable", "validity", "entry", "rescue", "candidate", "attached", "evidence"}
CANDIDATE_REQUIRED = ("name", "construct", "grain", "window", "columns", "validity_reference", "gap",
                      "gates", "interpretability", "features")
#: members: the split members a candidate is fitted as (``space.MEMBER_SPLITS``);
#: one candidate, one V0 and one gap read, coverage read per member.
#: validity_waived: the reason a candidate has no V0 (an embedding with no
#: construct); declared here, so it is never waived after a score.
CANDIDATE_OPTIONAL = ("members", "validity_waived")
ATTACHED_BASES = ("bar", "decided")


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# prereg
# --------------------------------------------------------------------------


def load_prereg(path: str | Path) -> dict:
    """The prereg, strictly read: unknown sections or keys are refused, defaults filled."""
    import tomllib

    p = Path(path)
    doc = tomllib.loads(p.read_text())
    extra = set(doc) - TOP_KEYS
    if extra:
        raise SpaceError(f"{p}: unknown prereg sections {sorted(extra)}; known {sorted(TOP_KEYS)}")
    ps = doc.get("pass") or {}
    missing = [k for k in ("name", "block", "base", "out") if k not in ps]
    if missing:
        raise SpaceError(f"{p}: [pass] needs {missing}")
    if set(ps) - PASS_KEYS:
        raise SpaceError(f"{p}: unknown [pass] keys {sorted(set(ps) - PASS_KEYS)}")
    out = {"pass": {**ps, "covered_floor": float(ps.get("covered_floor", DEFAULTS["covered_floor"])),
                    "rows_per_param": float(ps.get("rows_per_param", DEFAULTS["rows_per_param"]))}}
    for sec in ("validity", "entry", "rescue"):
        given = doc.get(sec) or {}
        bad = set(given) - set(DEFAULTS[sec])
        if bad:
            raise SpaceError(f"{p}: unknown [{sec}] keys {sorted(bad)}")
        out[sec] = {**DEFAULTS[sec], **given}
    if out["validity"]["adjustment"] not in VALIDITY_ADJUSTMENTS:
        raise SpaceError(f"{p}: [validity] adjustment is one of {VALIDITY_ADJUSTMENTS}")
    nm = doc.get("nameable") or {"source": "labels"}
    if nm.get("source", "labels") not in ("labels", "declared") or set(nm) - {"source", "members"}:
        raise SpaceError(f"{p}: [nameable] is source = 'labels' | 'declared' (with members = [...])")
    if nm.get("source") == "declared" and "members" not in nm:
        raise SpaceError(f"{p}: [nameable] source = 'declared' needs members")
    out["nameable"] = {"source": nm.get("source", "labels"), "members": list(nm.get("members", []))}
    cands = doc.get("candidate") or []
    names = set()
    for c in cands:
        miss = [k for k in CANDIDATE_REQUIRED if k not in c]
        if miss:
            raise SpaceError(f"{p}: candidate {c.get('name', '?')!r} lacks {miss} (rule 6.10)")
        if c["name"] in names:
            raise SpaceError(f"{p}: candidate {c['name']!r} declared twice (rule 6.13: one shot per release)")
        names.add(c["name"])
        if not isinstance(c["gap"], dict) or not {"name", "register"} <= set(c["gap"]):
            raise SpaceError(f"{p}: candidate {c['name']!r}: gap = {{name = ..., register = ...}}")
        unknown = set(c) - set(CANDIDATE_REQUIRED) - set(CANDIDATE_OPTIONAL)
        if unknown:
            raise SpaceError(f"{p}: candidate {c['name']!r}: unknown keys {sorted(unknown)}")
        if set(c["gap"]) - GAP_KEYS:
            raise SpaceError(f"{p}: candidate {c['name']!r}: unknown gap keys {sorted(set(c['gap']) - GAP_KEYS)}")
        c["gap"] = {**c["gap"], "form": c["gap"].get("form", "feature")}
        if c["gap"]["form"] not in GAP_FORMS:
            raise SpaceError(f"{p}: candidate {c['name']!r}: gap form is one of {GAP_FORMS}")
        if "members" in c:
            from psytwill.space import member_source

            ms = list(c["members"])
            wrong = [m for m in ms if member_source(m)[0] != c["name"]]
            if not ms or wrong or len(set(ms)) != len(ms):
                raise SpaceError(f"{p}: candidate {c['name']!r}: members must be its own split members "
                                 f"(space.MEMBER_SPLITS), each once; not {wrong or ms}")
        if "validity_waived" in c and not str(c["validity_waived"]).strip():
            raise SpaceError(f"{p}: candidate {c['name']!r}: validity_waived names the reason")
    out["candidate"] = cands
    att = doc.get("attached") or []
    for a in att:
        if a.get("basis") not in ATTACHED_BASES or "member" not in a:
            raise SpaceError(f"{p}: [[attached]] needs member and basis in {ATTACHED_BASES}")
    out["attached"] = att
    ev = doc.get("evidence") or {}
    if set(ev) - {"dir"}:
        raise SpaceError(f"{p}: [evidence] takes dir only")
    out["evidence"] = {"dir": ev.get("dir") or str(Path(ps["out"]) / "evidence")}
    return out


def nameable_members(manifest: Mapping, members: Sequence[str], declared: Sequence[str] | None = None) -> dict:
    """{member: True | False}: nameable when every labelled column resolves to ``interpretability: nameable``.

    ``declared`` (the prereg's [nameable] members) replaces the labels. A
    member with no labels, under the labels source, is refused: the guard
    cannot be decided for it.
    """
    if declared is not None:
        unknown = sorted(set(declared) - set(members))
        if unknown:
            raise SpaceError(f"[nameable] members {unknown} are not in the block {list(members)}")
        return {m: m in set(declared) for m in members}
    out, unlabelled = {}, []
    pm = manifest.get("per_member") or {}
    for m in members:
        labels = (pm.get(m) or {}).get("labels")
        if not labels:
            unlabelled.append(m)
            continue
        out[m] = all((v or {}).get("interpretability") == "nameable" for v in labels.values())
    if unlabelled:
        raise SpaceError(f"members {unlabelled} carry no Contract B 1.2 labels in the base fit, so the nameable "
                         "guard (rule 6.5) cannot be decided: refit on labelled tables, or declare "
                         "[nameable] source = 'declared'")
    return out


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------


def _fit_argv(base: str, out: str, stem: str, *, leave_out: str | None = None, drop: Sequence[str] = (),
              targets: Sequence[str] = (), target_features: Sequence[str] = (),
              rows_per_param: float = 10.0, k_rule: str | None = None) -> list[str]:
    argv = ["space", "fit", "--like", base]
    if k_rule:
        argv += ["--fixed-k-rule", k_rule]
    if leave_out:
        argv += ["--leave-out", leave_out]
    if drop:
        argv += ["--drop-members", ",".join(drop)]
    if targets:
        argv += ["--targets", ",".join(targets)]
    if target_features:
        argv += ["--target-features", *target_features]
    return argv + ["--target-rows", "block", "--cap-k-at-rank", "--target-rows-per-param", f"{rows_per_param:g}",
                   "-o", out, "--stem", stem]


def plan(prereg_path: str | Path) -> Path:
    """Freeze the prereg and base, and write ``plan.json`` + ``fits.txt`` under the prereg's [pass] out."""
    pr = load_prereg(prereg_path)
    ps = pr["pass"]
    base = Path(ps["base"])
    bm = json.loads(base.read_text())
    if bm.get("block") != ps["block"]:
        raise SpaceError(f"[pass] block {ps['block']!r} but {base.name} is block {bm.get('block')!r}")
    if (bm.get("criterion") or {}).get("name") != "variance_kept":
        raise SpaceError(f"{base.name} is not a variance-kept fit; the pass reads coverage at its k (rule 6.4)")
    members = list(bm["members"])
    declared = pr["nameable"]["members"] if pr["nameable"]["source"] == "declared" else None
    nameable = nameable_members(bm, members, declared)
    out = Path(ps["out"])
    plan_path = out / "plan.json"
    sha = _sha(prereg_path)
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old["prereg"]["sha256"] != sha:
            raise SpaceError(f"{plan_path} was planned from another prereg (sha {old['prereg']['sha256'][:12]}…): "
                             "one pass per release, nothing amended mid-pass (rule 6.1)")
    fits_dir = out / "fits"
    rpp = float(ps["rows_per_param"])
    fits = []
    # a one-member block has no rest to cover its member (rule 6.4): no leave-one-out fit
    for m in (members if len(members) > 1 else []):
        fits.append({"id": f"lomo__{m}", "kind": "lomo", "member": m,
                     "argv": _fit_argv(str(base), str(fits_dir), f"lomo__{m}", leave_out=m, rows_per_param=rpp)})
    for m in members:
        if not nameable[m]:
            continue
        rest = [x for x in members if x != m and nameable[x]]
        if not rest:
            continue  # no nameable rest: the guard protects m without a fit
        drop = [x for x in members if x != m and x not in rest]
        # rule 6.5's guard k (DECIDED 2026-12-10): the place-all k, so a thin gated member in the
        # rest can't leave most rows unplaced; leave-one-out and candidate fits keep the base k
        fits.append({"id": f"guard__{m}", "kind": "guard", "member": m, "rest": rest, "k_rule": "place-all",
                     "argv": _fit_argv(str(base), str(fits_dir), f"guard__{m}", leave_out=m, drop=drop,
                                       rows_per_param=rpp, k_rule="place-all")})
    for c in pr["candidate"]:
        targets = list(c.get("members") or [c["name"]])
        fits.append({"id": f"cand__{c['name']}", "kind": "candidate", "member": c["name"], "targets": targets,
                     "argv": _fit_argv(str(base), str(fits_dir), f"cand__{c['name']}", targets=targets,
                                       target_features=list(c["features"]), rows_per_param=rpp)})
    for f in fits:
        f["manifest"] = str(fits_dir / f"{f['id']}.json")
    from psytwill import __version__

    doc = {
        "membership_schema_version": MEMBERSHIP_SCHEMA_VERSION, "rule": MEMBERSHIP_RULE,
        "psytwill_version": __version__, "planned_at": _now(),
        "prereg": {"path": str(Path(prereg_path).resolve()), "sha256": sha, "content": pr},
        "base": {"path": str(base.resolve()), "sha256": _sha(base), "block": bm["block"], "k": bm["k"],
                 "members": members, "auto_attached": [a["member"] for a in bm.get("auto_attached") or []]},
        "nameable": nameable, "nameable_source": pr["nameable"]["source"],
        "fits": fits,
        "evidence_dir": pr["evidence"]["dir"],
        "evidence_always_needed": ([str(Path(pr["evidence"]["dir"]) / "validity" / f"{c['name']}.json")
                                    for c in pr["candidate"] if "validity_waived" not in c]
                                   + [str(Path(pr["evidence"]["dir"]) / "gap" / f"{c['name']}.json")
                                      for c in pr["candidate"]]),
    }
    out.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(doc, indent=2) + "\n")
    (out / "fits.txt").write_text("".join("psytwill " + shlex.join(f["argv"]) + "\n" for f in fits))
    return plan_path


# --------------------------------------------------------------------------
# decide
# --------------------------------------------------------------------------


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adj, running = [0.0] * n, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n - rank) * float(pvals[i])))
        adj[i] = running
    return adj


def validity_verdict(ev: Mapping, alpha: float, adjustment: str = "holm") -> dict:
    """V0 (rule 6.3): >= 1 column family-wise below ``alpha``, item-level and beyond the nearest member.

    ``adjustment`` "holm" Holm-adjusts each column's ``p_perm``; "max_t" reads
    ``p_perm`` as already max-T adjusted (the evidence must say so), never Holm on top.
    """
    cols = ev.get("columns") or []
    if not cols:
        raise SpaceError(f"validity evidence for {ev.get('candidate')!r} lists no columns")
    if adjustment not in VALIDITY_ADJUSTMENTS:
        raise SpaceError(f"validity adjustment {adjustment!r}: one of {VALIDITY_ADJUSTMENTS}")
    if (ev.get("adjustment") or "holm") != adjustment:
        raise SpaceError(f"validity evidence for {ev.get('candidate')!r} is {ev.get('adjustment') or 'holm'}-"
                         f"adjusted, but the prereg fixed {adjustment!r}")
    raw = [float(c["p_perm"]) for c in cols]
    adj = holm(raw) if adjustment == "holm" else raw
    passing = [c["column"] for c, a in zip(cols, adj)
               if a < alpha and bool(c.get("item_level")) and bool(c.get("beyond_nearest"))]
    return {"passed": bool(passing), "passing_columns": passing, "n_columns": len(cols), "alpha": alpha,
            "adjustment": adjustment, "adjusted_p": dict(zip([c["column"] for c in cols], adj))}


def brain_target_verdict(targets: Sequence[Mapping], holm_alpha: float, min_share: float,
                         min_median: float) -> dict:
    """Rule 6.6's brain form, per target (an ROI or section): passes on >= 1 target.

    Each target lists ``subjects`` [{subject, p (one-sided), delta_r2}]. Per subject,
    p is Holm-adjusted over the targets. A target passes when the share of subjects
    below ``holm_alpha`` is >= ``min_share`` AND the median of its delta_r2 over
    subjects is >= ``min_median`` (both in the same target: "in one ROI", 0.2.x
    10-16 rule). The floor is what stops a pass on noise (0.2.x 11-13).
    """
    if not targets:
        raise SpaceError("brain evidence lists no targets")
    names = [t["target"] for t in targets]
    subjects = sorted({str(s["subject"]) for t in targets for s in t["subjects"]})
    by = {(t["target"], str(s["subject"])): s for t in targets for s in t["subjects"]}
    miss = [(n, sub) for n in names for sub in subjects if (n, sub) not in by]
    if miss:
        raise SpaceError(f"brain evidence: every target needs every subject; missing {miss[:4]}")
    adj = {sub: dict(zip(names, holm([float(by[n, sub]["p"]) for n in names]))) for sub in subjects}
    per = []
    for n in names:
        passed = [sub for sub in subjects if adj[sub][n] < holm_alpha]
        share = len(passed) / len(subjects)
        med = statistics.median(float(by[n, sub]["delta_r2"]) for sub in subjects)
        per.append({"target": n, "subject_share": share, "median_delta_r2": med, "subjects_passing": passed,
                    "holm_p": {sub: adj[sub][n] for sub in subjects},
                    "passed": bool(share >= min_share - 1e-12 and med >= min_median)})
    return {"passed": any(t["passed"] for t in per), "passing_targets": [t["target"] for t in per if t["passed"]],
            "targets": per, "subjects": subjects,
            "rule": {"holm_alpha": holm_alpha, "min_subject_share": min_share, "min_median_delta_r2": min_median}}


def gap_verdict(ev: Mapping, alpha: float, form: str = "feature", entry: Mapping | None = None) -> dict:
    """Rule 6.7's gap gain, in the form the prereg declared for the candidate's register.

    "feature": each target's p comes from a permutation null with refit (0.2.x, 11-13:
    a bootstrap over fixed predictions passes on noise); Holm over targets below
    ``alpha`` with a positive gain. "brain": :func:`brain_target_verdict` with the
    prereg's [entry] brain thresholds.
    """
    ts = ev.get("targets") or []
    if not ts:
        raise SpaceError(f"gap evidence for {ev.get('candidate')!r} lists no targets")
    if (ev.get("form") or "feature") != form:
        raise SpaceError(f"gap evidence for {ev.get('candidate')!r} is in form {ev.get('form') or 'feature'!r}, "
                         f"but the prereg declared {form!r}")
    if form == "brain":
        e = {**DEFAULTS["entry"], **(entry or {})}
        v = brain_target_verdict(ts, float(e["brain_holm_alpha"]), float(e["brain_min_subject_share"]),
                                 float(e["brain_min_median_delta_r2"]))
        return {**v, "form": "brain", "register": ev.get("register")}
    adj = holm([float(t["p"]) for t in ts])
    passing = [t["target"] for t, a in zip(ts, adj) if a < alpha and float(t["gain"]) > 0]
    return {"passed": bool(passing), "passing_targets": passing, "register": ev.get("register"), "alpha": alpha,
            "form": "feature", "holm_p": dict(zip([t["target"] for t in ts], adj))}


def rescue_verdict(ev: Mapping, rule: Mapping) -> dict:
    """Rule 6.6. Evidence with ``targets`` (per ROI, each with its subjects) is read by
    :func:`brain_target_verdict`, the 0.2.x "in one ROI" form. The older ``subjects``
    form (one Holm family and one delta_r2 per subject) is still read."""
    if ev.get("targets"):
        return brain_target_verdict(ev["targets"], float(rule["holm_alpha"]), float(rule["min_subject_share"]),
                                    float(rule["min_median_delta_r2"]))
    subs = ev.get("subjects") or []
    if not subs:
        raise SpaceError(f"rescue evidence for {ev.get('member')!r} lists no subjects")
    per = []
    for s in subs:
        adj = holm([float(p) for p in s["p_values"]])
        per.append({"subject": s["subject"], "min_holm_p": min(adj), "delta_r2": float(s["delta_r2"]),
                    "passed": min(adj) < rule["holm_alpha"]})
    share = sum(p["passed"] for p in per) / len(per)
    med = statistics.median(p["delta_r2"] for p in per)
    return {"passed": bool(share >= rule["min_subject_share"] - 1e-12 and med >= rule["min_median_delta_r2"]),
            "subject_share": share, "median_delta_r2": med, "subjects": per,
            "rule": {k: rule[k] for k in ("holm_alpha", "min_subject_share", "min_median_delta_r2")}}


def _coverage(fit: Mapping, man_path: str, member: str, base_sha: str) -> dict:
    p = Path(man_path)
    if not p.exists():
        raise SpaceError(f"fit {p.name} has not been run (`fits.txt`)")
    man = json.loads(p.read_text())
    like = man.get("like") or {}
    if like.get("manifest_sha256") != base_sha:
        raise SpaceError(f"{p.name} was not fitted --like the planned base (sha {str(like.get('manifest_sha256'))[:12]}…)")
    t = (man.get("per_target") or {}).get(member)
    if t is None or "covered" not in t:
        raise SpaceError(f"{p.name} scores no outside target {member!r} under variance kept")
    return {"manifest": str(p), "sha256": _sha(p), "k": t.get("k"), "fixed_k_capped": man.get("fixed_k_capped"),
            "covered": t["covered"], "var_kept_worst": t.get("var_kept_worst"),
            "worst_cell": t.get("var_kept_worst_cell"), "var_kept_per_fold": t.get("var_kept_per_fold")}


def _evidence(path: Path, kind: str, key: str, name: str, missing: list) -> dict | None:
    if not path.exists():
        missing.append(str(path))
        return None
    ev = json.loads(path.read_text())
    if ev.get("kind") != kind or ev.get(key) != name:
        raise SpaceError(f"{path}: expected kind {kind!r} for {key} {name!r}, got {ev.get('kind')!r} / {ev.get(key)!r}")
    return {**ev, "_path": str(path), "_sha256": _sha(path)}


def _same_set(ev: Mapping, field: str, key: str, declared, what: str) -> None:
    """The evidence's ``field`` lists exactly the declared names (a declared list; a string declares none).

    A family read on fewer columns or sections than the prereg named would loosen its
    correction, and one read on others was not preregistered (rule 6.1).
    """
    if not isinstance(declared, (list, tuple)) or not declared:
        return
    got = [str(x[key]) for x in ev.get(field) or []]
    if sorted(got) != sorted(map(str, declared)) or len(set(got)) != len(got):
        extra, lack = sorted(set(got) - set(map(str, declared))), sorted(set(map(str, declared)) - set(got))
        raise SpaceError(f"{what}: evidence {field} differ from the prereg's (extra {extra[:5]}, missing "
                         f"{lack[:5]}{', duplicates' if len(set(got)) != len(got) else ''})")


def _joint_id(members: Sequence[str]) -> str:
    return "joint__" + "+".join(members)


def _joint_prune(pl: Mapping, incumbents: dict, floor: float, base_sha: str, missing: list) -> dict:
    """Greedy joint prune (module docstring, step 6); edits ``incumbents`` in place."""
    pruned = [m for m, r in incumbents.items() if r["disposition"] == "prune"]
    order = sorted(pruned, key=lambda m: (-(incumbents[m]["evidence"]["lomo"]["var_kept_worst"] or 0.0), m))
    steps, kept_set = [], []
    fits_dir = Path(pl["fits"][0]["manifest"]).parent if pl["fits"] else Path(pl["evidence_dir"])
    needed = []
    for m in order:
        trial = kept_set + [m]
        if len(trial) == 1:
            kept_set = trial  # its own leave-one-out fit already covers it
            steps.append({"set": trial, "fit": "lomo__" + m, "covered_all": True})
            continue
        fid = _joint_id(trial)
        man = fits_dir / f"{fid}.json"
        if not man.exists():
            needed.append(_fit_argv(pl["base"]["path"], str(fits_dir), fid, leave_out=",".join(trial),
                                    rows_per_param=float(pl["prereg"]["content"]["pass"]["rows_per_param"])))
            missing.append(str(man))
            break
        covs = {x: _coverage({}, str(man), x, base_sha) for x in trial}
        ok = all(c["covered"] is True and c["var_kept_worst"] >= floor for c in covs.values())
        steps.append({"set": trial, "fit": fid, "covered_all": ok,
                      "var_kept_worst": {x: c["var_kept_worst"] for x, c in covs.items()},
                      "manifest_sha256": next(iter(covs.values()))["sha256"]})
        if ok:
            kept_set = trial
        else:
            incumbents[m].update(disposition="keep", reason="kept_joint_coverage")
            incumbents[m].pop("axis_glossary_label", None)
    if needed:
        (Path(pl["plan_dir"]) / "fits_joint.txt").write_text(
            "".join("psytwill " + shlex.join(a) + "\n" for a in needed))
    return {"order": order, "steps": steps, "pruned_set": kept_set}


def decide(plan_path: str | Path, out: str | Path | None = None) -> Path:
    """Apply rule 6.2 to a planned, fitted pass; write ``membership.json`` (or ``out``)."""
    from psytwill import __version__

    plan_path = Path(plan_path)
    pl = json.loads(plan_path.read_text())
    pl["plan_dir"] = str(plan_path.parent)
    pr_path = Path(pl["prereg"]["path"])
    if _sha(pr_path) != pl["prereg"]["sha256"]:
        raise SpaceError(f"{pr_path} changed after `plan`: nothing is amended mid-pass (rule 6.1)")
    if _sha(pl["base"]["path"]) != pl["base"]["sha256"]:
        raise SpaceError(f"the base fit {pl['base']['path']} changed after `plan`")
    pr = pl["prereg"]["content"]
    floor = float(pr["pass"]["covered_floor"])
    ev_dir = Path(pl["evidence_dir"])
    fits = {f["id"]: f for f in pl["fits"]}
    base_sha = pl["base"]["sha256"]
    missing: list[str] = []

    incumbents = {}
    for m in pl["base"]["members"]:
        if len(pl["base"]["members"]) == 1:
            incumbents[m] = {"nameable": pl["nameable"][m], "evidence": {}, "disposition": "keep",
                             "reason": "sole_member"}
            continue
        f = fits[f"lomo__{m}"]
        lomo = _coverage(f, f["manifest"], m, base_sha)
        rec: dict[str, Any] = {"nameable": pl["nameable"][m], "evidence": {"lomo": lomo}}
        if lomo["covered"] is None:
            # no scoreable cell (rows-per-parameter floor, rule 6.4): no evidence of redundancy
            rec.update(disposition="keep", reason="coverage_unscoreable")
            incumbents[m] = rec
            continue
        covered = lomo["covered"] is True and lomo["var_kept_worst"] is not None and lomo["var_kept_worst"] >= floor
        if not covered:
            rec.update(disposition="keep", reason="not_covered")
            incumbents[m] = rec
            continue
        if pl["nameable"][m]:
            g = fits.get(f"guard__{m}")
            if g is None:
                rec.update(disposition="keep", reason="protected_no_nameable_rest")
                incumbents[m] = rec
                continue
            guard = _coverage(g, g["manifest"], m, base_sha)
            rec["evidence"]["guard"] = guard
            if guard["covered"] is None:
                rec.update(disposition="keep", reason="guard_unscoreable")
                incumbents[m] = rec
                continue
            if not (guard["covered"] is True and guard["var_kept_worst"] >= floor):
                rec.update(disposition="keep", reason="protected_by_nameable_guard")
                incumbents[m] = rec
                continue
        if not pr["rescue"]["available"]:
            rec.update(disposition="prune", reason="covered_no_external_rescue_set")
        else:
            ev = _evidence(ev_dir / "rescue" / f"{m}.json", "rescue", "member", m, missing)
            if ev is None:
                rec.update(disposition=None, reason="awaiting_rescue_evidence")
            else:
                _same_set(ev, "targets", "target", pr["rescue"].get("targets"), f"rescue of {m!r}")
                v = rescue_verdict(ev, pr["rescue"])
                rec["evidence"]["rescue"] = {**v, "file": ev["_path"], "sha256": ev["_sha256"]}
                rec.update(disposition="keep" if v["passed"] else "prune",
                           reason="rescued_external_brain" if v["passed"] else "covered_not_rescued")
        if rec["disposition"] == "prune" and pl["nameable"][m]:
            rec["axis_glossary_label"] = True  # rule 6.5: a pruned nameable member keeps its name
        incumbents[m] = rec

    joint = _joint_prune(pl, incumbents, floor, base_sha, missing)

    attached_decl = {a["member"]: a for a in pr.get("attached") or []}
    candidates = {}
    for c in pr["candidate"]:
        n = c["name"]
        targets = list(c.get("members") or [n])
        rec = {"declaration": {k: c[k] for k in (*CANDIDATE_REQUIRED, *CANDIDATE_OPTIONAL)
                               if k in c and k != "features"}, "evidence": {}}
        waived = c.get("validity_waived")
        val = None if waived else _evidence(ev_dir / "validity" / f"{n}.json", "validity", "candidate", n, missing)
        gap = _evidence(ev_dir / "gap" / f"{n}.json", "gap", "candidate", n, missing)
        f = fits[f"cand__{n}"]
        cov = {t: _coverage(f, f["manifest"], t, base_sha) for t in targets}
        rec["evidence"]["coverage"] = cov if c.get("members") else cov[n]
        if (val is None and not waived) or gap is None:
            rec.update(disposition=None, reason="awaiting_evidence")
            candidates[n] = rec
            continue
        if val is not None:
            _same_set(val, "columns", "column", c["columns"], f"validity of {n!r}")
        _same_set(gap, "targets", "target", c["gap"].get("targets"), f"gap of {n!r}")
        vv = ({"passed": True, "waived": waived} if waived
              else validity_verdict(val, float(pr["validity"]["alpha"]), pr["validity"]["adjustment"]))
        gv = gap_verdict(gap, float(pr["entry"]["alpha"]), c["gap"]["form"], pr["entry"])
        rec["evidence"].update(validity=vv if waived else {**vv, "file": val["_path"], "sha256": val["_sha256"]},
                               gap={**gv, "file": gap["_path"], "sha256": gap["_sha256"]})
        # the AND rule needs "not covered" shown, per member: an unscoreable member can't show it
        # (rule 6.4 floor); a candidate with members enters with exactly the members it shows
        shown = [t for t in targets if cov[t]["covered"] is not None
                 and not (cov[t]["covered"] is True and cov[t]["var_kept_worst"] >= floor)]
        unscoreable = [t for t in targets if cov[t]["covered"] is None]
        if not vv["passed"]:
            rec.update(disposition="decline", reason="failed_validity")
        elif not shown:
            rec.update(disposition="decline", reason="coverage_unscoreable" if unscoreable else "covered_by_block")
        elif not gv["passed"]:
            rec.update(disposition="decline", reason="no_gap_gain")
        else:
            rec.update(disposition="admit", reason="not_covered_and_gap_gain", members_admitted=shown)
        if c.get("members"):
            rec["members_not_entering"] = {t: ("unscoreable" if t in unscoreable else "covered")
                                           for t in targets if t not in shown}
        if rec["disposition"] == "decline" and n in attached_decl:
            rec["attached"] = attached_decl[n]["basis"]
        candidates[n] = rec

    if missing:
        raise SpaceError("evidence or fits not yet in (decide writes nothing until every read is in; "
                         "joint-prune fits, if any, are listed in fits_joint.txt):\n  "
                         + "\n  ".join(sorted(set(missing))))
    attached = ([{"member": m, "basis": "auto"} for m in pl["base"]["auto_attached"]]
                + [{"member": a["member"], "basis": a["basis"], "note": a.get("note")} for a in pr.get("attached") or []])
    after = ([m for m, r in incumbents.items() if r["disposition"] == "keep"]
             + [m for r in candidates.values() if r["disposition"] == "admit" for m in r["members_admitted"]])
    doc = {
        "membership_schema_version": MEMBERSHIP_SCHEMA_VERSION, "rule": MEMBERSHIP_RULE,
        "psytwill_version": __version__, "decided_at": _now(),
        "pass": pr["pass"]["name"], "block": pl["base"]["block"], "k": pl["base"]["k"],
        "plan": {"path": str(plan_path.resolve()), "sha256": _sha(plan_path)},
        "prereg": {"path": str(pr_path), "sha256": pl["prereg"]["sha256"]},
        "base": {"path": pl["base"]["path"], "sha256": base_sha},
        "covered_floor": floor,
        "incumbents": incumbents, "candidates": candidates, "attached": attached, "joint_prune": joint,
        "members_after": after,
        "pruned": [m for m, r in incumbents.items() if r["disposition"] == "prune"],
        "admitted": [n for n, r in candidates.items() if r["disposition"] == "admit"],
        "admitted_members": [m for r in candidates.values() if r["disposition"] == "admit"
                             for m in r["members_admitted"]],
    }
    out = Path(out) if out else plan_path.parent / "membership.json"
    out.write_text(json.dumps(doc, indent=2, default=float) + "\n")
    return out
