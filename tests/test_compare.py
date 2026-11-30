"""Second-order measures: known values, invariances, and the two silent traps.

The traps are the reason this file exists. Random folds on autocorrelated rows
and a row-shuffle null on temporally ordered data both produce confident,
plausible, wrong numbers — no exception, no warning. Each has a test here that
fails if the guard is removed.
"""

import numpy as np
import pytest

from psytwill.compare import (
    MEASURE_REGISTRY,
    applicability,
    block_permutation,
    cka,
    get_measure,
    knn_indices,
    linear_cka,
    neighbor_overlap,
    neighbor_overlap_null,
    participation_ratio,
    permutation_null,
    rbf_cka,
    ridge_predictivity,
    second_order_rsa,
)
from psytwill.exceptions import SpaceError


@pytest.fixture
def rng():
    return np.random.RandomState(0)


def smooth_walk(n, d, rng, step=1.0):
    """Temporally autocorrelated rows — a stand-in for a 0.5 s movie grid."""
    return np.cumsum(rng.randn(n, d) * step, axis=0)


# --- effective dimensionality ---------------------------------------------


def test_participation_ratio_isotropic_is_near_d(rng):
    X = rng.randn(2000, 8)
    assert participation_ratio(X) == pytest.approx(8, rel=0.15)


def test_participation_ratio_rank_one_is_one(rng):
    X = rng.randn(200, 1) @ rng.randn(1, 10)
    assert participation_ratio(X) == pytest.approx(1.0, abs=1e-6)


def test_participation_ratio_needs_rows():
    with pytest.raises(SpaceError):
        participation_ratio(np.zeros((1, 4)))


# --- ridge predictivity ----------------------------------------------------


def test_ridge_recovers_an_exact_linear_map(rng):
    X = rng.randn(200, 10)
    Y = X @ rng.randn(10, 4)
    assert ridge_predictivity(X, Y).r2 == pytest.approx(1.0, abs=1e-3)


def test_ridge_on_independent_spaces_is_about_zero(rng):
    X, Y = rng.randn(200, 10), rng.randn(200, 4)
    assert ridge_predictivity(X, Y).r2 < 0.1


def test_ridge_is_asymmetric(rng):
    """The whole point of including it: A->B is not B->A."""
    X = rng.randn(300, 10)
    Y = X[:, :3]
    assert ridge_predictivity(X, Y).r2 > 0.99  # subspace is fully contained
    assert ridge_predictivity(Y, X).r2 < 0.6   # 3 dims cannot rebuild 10


def test_ridge_selects_alpha_inside_each_fold(rng):
    X, Y = rng.randn(120, 6), rng.randn(120, 2)
    assert ridge_predictivity(X, Y).alphas_selected  # recorded, not assumed


def test_ridge_drops_nan_rows_and_reports_them(rng):
    X, Y = rng.randn(100, 5), rng.randn(100, 2)
    X[3, 0] = np.nan
    Y[7, 1] = np.nan
    r = ridge_predictivity(X, Y)
    assert (r.n_used, r.n_dropped) == (98, 2)


def test_ridge_grouped_folds_prevent_leakage(rng):
    """CONSTRAINT: fold by clip, never by frame.

    Rows carry a group identity that X can read off. With random folds the
    model memorizes each group's target from its other members and R^2 goes
    to ~1 with no generalizable signal present; with grouped folds the held-out
    group has never been seen and R^2 collapses. On a 0.5 s grid, adjacent
    frames play the role of group members.
    """
    n_groups, per_group = 20, 10
    groups = np.repeat(np.arange(n_groups), per_group)
    means = rng.randn(n_groups)
    X = np.eye(n_groups)[groups] + rng.randn(n_groups * per_group, n_groups) * 0.01
    Y = (means[groups] + rng.randn(n_groups * per_group) * 0.01)[:, None]

    leaky = ridge_predictivity(X, Y).r2
    honest = ridge_predictivity(X, Y, groups=groups).r2
    assert leaky > 0.8, "random folds should look great here — that is the trap"
    assert honest < 0.2, "grouped folds must not see the held-out group"
    assert ridge_predictivity(X, Y, groups=groups).grouped is True


def test_ridge_refuses_a_single_group(rng):
    X, Y = rng.randn(40, 4), rng.randn(40, 2)
    with pytest.raises(SpaceError, match="single group"):
        ridge_predictivity(X, Y, groups=np.zeros(40))


# --- CKA -------------------------------------------------------------------


def test_linear_cka_self_is_one(rng):
    X = rng.randn(100, 8)
    assert linear_cka(X, X) == pytest.approx(1.0)


def test_linear_cka_is_rotation_invariant(rng):
    X, Y = rng.randn(100, 8), rng.randn(100, 5)
    Q, _ = np.linalg.qr(rng.randn(8, 8))
    assert linear_cka(X @ Q, Y) == pytest.approx(linear_cka(X, Y), abs=1e-10)


def test_linear_cka_is_isotropic_scale_invariant(rng):
    X, Y = rng.randn(100, 8), rng.randn(100, 5)
    assert linear_cka(X * 17.0, Y) == pytest.approx(linear_cka(X, Y), abs=1e-10)


def test_linear_cka_independent_is_small(rng):
    assert linear_cka(rng.randn(500, 10), rng.randn(500, 10)) < 0.15


def test_rbf_cka_self_is_one(rng):
    X = rng.randn(80, 6)
    assert rbf_cka(X, X) == pytest.approx(1.0)


def test_cka_rejects_unknown_kernel(rng):
    with pytest.raises(SpaceError, match="linear, rbf"):
        cka(rng.randn(10, 3), rng.randn(10, 3), kernel="laplacian")


# --- second-order RSA ------------------------------------------------------


def test_rsa_identical_spaces_is_one(rng):
    X = rng.randn(60, 7)
    assert second_order_rsa(X, X) == pytest.approx(1.0)


def test_rsa_independent_is_about_zero(rng):
    assert abs(second_order_rsa(rng.randn(100, 7), rng.randn(100, 7))) < 0.2


# --- neighbour overlap -----------------------------------------------------


def test_neighbor_overlap_identical_is_one(rng):
    X = rng.randn(80, 6)
    assert neighbor_overlap(X, X, k=10) == pytest.approx(1.0)


def test_neighbor_overlap_independent_is_near_chance(rng):
    X, Y = rng.randn(200, 6), rng.randn(200, 6)
    assert neighbor_overlap(X, Y, k=10) < 0.2


def test_neighbor_overlap_clamps_k_to_available_rows(rng):
    X = rng.randn(5, 3)
    assert neighbor_overlap(X, X, k=100) == pytest.approx(1.0)


def _overlap_reference(na, nb):
    return sum(len(set(na[i]) & set(nb[i])) for i in range(len(na))) / (na.shape[0] * na.shape[1])


def test_overlap_from_knn_matches_set_intersection(rng, monkeypatch):
    """The vectorised count is the per-row set intersection, across chunk edges,
    and a list that repeats an index within a row still gets set semantics."""
    from psytwill import compare
    monkeypatch.setattr(compare, "_OVERLAP_CHUNK", 7)  # several chunks, one ragged
    for n, k in ((50, 5), (23, 10)):
        X, Y = rng.randn(n, 4), rng.randn(n, 4)
        na, nb = compare.knn_indices(X, k=k), compare.knn_indices(Y, k=k)
        assert compare._overlap_from_knn(na, nb) == pytest.approx(_overlap_reference(na, nb), abs=0)
        assert compare._overlap_from_knn(na, na) == 1.0
    dup = np.array([[1, 1, 2], [3, 4, 5]]); other = np.array([[1, 2, 9], [3, 3, 3]])
    assert compare._overlap_from_knn(dup, other) == pytest.approx(_overlap_reference(dup, other), abs=0)


# --- permutation nulls -----------------------------------------------------


def test_block_permutation_keeps_blocks_contiguous():
    perm = block_permutation(20, np.random.RandomState(1), block_size=5)
    assert sorted(perm) == list(range(20))
    diffs = np.diff(perm)
    # 4 steps of +1 inside each of 4 blocks = 16 contiguous steps
    assert (diffs == 1).sum() >= 16


def test_block_permutation_none_is_a_full_shuffle():
    perm = block_permutation(50, np.random.RandomState(1), block_size=None)
    assert sorted(perm) == list(range(50))
    assert (np.diff(perm) == 1).sum() < 10


def test_block_null_is_the_conservative_one_on_temporal_data(rng):
    """CONSTRAINT: temporal-block permutation, not row shuffle.

    Two *independent* smooth trajectories agree strongly on nearest neighbours
    for a reason that has nothing to do with their content: in either space a
    row's closest neighbours are the rows just before and after it. A
    row-shuffle null destroys that shared autocorrelation, so this
    uninformative agreement clears it easily. A block null keeps it, and
    correctly declines to call it a relationship.
    """
    X = smooth_walk(200, 3, rng)
    Y = smooth_walk(200, 3, rng)  # independent content, same smoothness

    def measure(a, b):
        return neighbor_overlap(a, b, k=5)

    shuffled = permutation_null(measure, X, Y, n_perm=60, block_size=None)
    blocked = permutation_null(measure, X, Y, n_perm=60, block_size=20)

    z_shuffled = (shuffled.observed - shuffled.null_mean) / shuffled.null_sd
    z_blocked = (blocked.observed - blocked.null_mean) / blocked.null_sd

    assert blocked.null_mean > shuffled.null_mean + 0.05
    assert z_shuffled > 10, (
        "shared autocorrelation alone puts the observed value many SDs above "
        "the row-shuffle null — no content agreement required"
    )
    assert z_shuffled > 5 * z_blocked, (
        "the row-shuffle null is the permissive one: it inflates the same "
        "uninformative agreement by an order of magnitude"
    )
    # Asserted on effect size, not on p: with n_perm this small the block
    # null's p is seed-dependent (measured 0.016-0.98 across six seeds) while
    # the z-ratio holds at >=9x everywhere. The block null is conservative but
    # not perfectly calibrated either — blocks land at new offsets, so a small
    # positive z survives.


def test_permutation_p_is_bounded_below(rng):
    X = rng.randn(50, 4)
    null = permutation_null(lambda a, b: neighbor_overlap(a, b, k=5), X, X, n_perm=19)
    assert null.p_value == pytest.approx(1 / 20)


# --- alignment, registry, applicability ------------------------------------


def test_mismatched_rows_name_the_fix(rng):
    with pytest.raises(SpaceError, match="common grain"):
        linear_cka(rng.randn(10, 3), rng.randn(11, 3))


def test_registry_lists_alternatives_on_a_typo():
    with pytest.raises(SpaceError, match="cka_linear"):
        get_measure("cka")


def test_registry_records_which_measures_are_symmetric():
    assert MEASURE_REGISTRY["ridge"].symmetric is False
    assert all(
        MEASURE_REGISTRY[n].symmetric
        for n in ("cka_linear", "cka_rbf", "rsa", "neighbor_overlap")
    )


def test_applicability_flags_scalar_heads_without_refusing_them():
    assert applicability("ridge", 1024, 1) is None       # scalar target is fine
    assert "1-d source" in applicability("ridge", 1, 1024)
    assert "single ordering" in applicability("neighbor_overlap", 1024, 1)
    assert applicability("rsa", 512, 20) is None


# --- the fast neighbour-overlap null ---------------------------------------


def test_knn_indices_excludes_self_and_clamps_k(rng):
    X = rng.randn(6, 4)
    idx = knn_indices(X, k=99)
    assert idx.shape == (6, 5)                       # k clamped to n - 1
    assert all(i not in idx[i] for i in range(6))    # never its own neighbour


def test_knn_indices_owns_its_memory(rng):
    """A cached graph must cost n*k, not pin the n^2 argsort it was cut from.

    An argsort-then-slice returns a view whose base is the full n x n index
    array; caching 33 such graphs at n=29,598 held 231 GB and OOM-killed the
    movie-grid run twice (jobs 46628461/46628942) before this was found.
    """
    X = rng.randn(50, 4)
    idx = knn_indices(X, k=5)
    base = idx.base
    assert base is None or base.nbytes <= idx.nbytes


@pytest.mark.parametrize("block_size", [None, 20])
def test_fast_null_reproduces_the_generic_one_exactly(rng, block_size):
    """The relabeling shortcut must be an optimization, not a second measure.

    Permuting Y's rows only relabels its neighbour graph, so both graphs are
    built once instead of once per permutation. If that identity is ever
    broken, this test catches it as a numeric divergence rather than as a
    plausible-looking null.
    """
    X = rng.randn(120, 8)
    Y = X @ rng.randn(8, 5) + rng.randn(120, 5) * 2

    generic = permutation_null(
        lambda a, b: neighbor_overlap(a, b, k=10),
        X, Y, n_perm=30, block_size=block_size, random_state=3,
    )
    fast = neighbor_overlap_null(
        X, Y, k=10, n_perm=30, block_size=block_size, random_state=3
    )
    assert fast.observed == pytest.approx(generic.observed)
    assert np.allclose(fast.null, generic.null)
    assert fast.p_value == pytest.approx(generic.p_value)


def test_participation_ratio_drops_nan_rows_before_centering(rng):
    """Centering first makes every column mean NaN, wiping the whole matrix."""
    X = rng.randn(50, 4)
    X[7, 2] = np.nan
    pr = participation_ratio(X)
    assert pr == pytest.approx(participation_ratio(np.delete(X, 7, axis=0)))
    assert 1.0 < pr <= 4.0


# --- noise ceiling ---------------------------------------------------------


def _replicated(n_groups, n_rep, d, rng, noise):
    """Replicate rows around a per-group truth, with a known noise level."""
    truth = rng.randn(n_groups, d)
    X = np.repeat(truth, n_rep, axis=0) + noise * rng.randn(n_groups * n_rep, d)
    groups = np.repeat(np.arange(n_groups), n_rep)
    return X, groups


def test_reliability_is_near_one_when_replicates_agree(rng):
    from psytwill.compare import split_half_reliability

    X, g = _replicated(200, 4, 5, rng, noise=0.01)
    assert split_half_reliability(X, g, n_splits=10).reliability > 0.99


def test_reliability_is_near_zero_when_replicates_are_noise(rng):
    from psytwill.compare import split_half_reliability

    X = rng.randn(800, 5)
    g = np.repeat(np.arange(200), 4)
    assert split_half_reliability(X, g, n_splits=10).reliability < 0.15


def test_reliability_falls_as_replicate_noise_rises(rng):
    from psytwill.compare import split_half_reliability

    vals = []
    for noise in (0.25, 1.0, 3.0):
        X, g = _replicated(200, 4, 5, rng, noise=noise)
        vals.append(split_half_reliability(X, g, n_splits=10).reliability)
    assert vals[0] > vals[1] > vals[2]


def test_spearman_brown_lifts_the_half_correlation(rng):
    from psytwill.compare import split_half_reliability

    X, g = _replicated(200, 4, 5, rng, noise=1.0)
    res = split_half_reliability(X, g, n_splits=10)
    assert res.reliability > res.half_correlation  # the pool beats half of it
    assert res.n_groups == 200 and res.n_singleton == 0


def test_singleton_groups_are_excluded_not_counted_as_perfect(rng):
    from psytwill.compare import split_half_reliability

    X, g = _replicated(100, 4, 5, rng, noise=0.5)
    X = np.vstack([X, rng.randn(6, 5)])
    g = np.concatenate([g, np.arange(1000, 1006)])  # six one-off groups
    res = split_half_reliability(X, g, n_splits=5)
    assert res.n_groups == 100 and res.n_singleton == 6


def test_reliability_needs_replicates_at_all(rng):
    from psytwill.compare import split_half_reliability

    with pytest.raises(SpaceError, match="nothing to split"):
        split_half_reliability(rng.randn(10, 3), np.arange(10), n_splits=2)


def test_reliability_checks_the_group_length(rng):
    from psytwill.compare import split_half_reliability

    with pytest.raises(SpaceError, match="entries for 10 rows"):
        split_half_reliability(rng.randn(10, 3), np.arange(4))


def test_groups_of_the_wrong_length_raise_space_error():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((30, 3)), rng.standard_normal((30, 2))
    with pytest.raises(SpaceError, match="groups"):
        ridge_predictivity(X, Y, groups=np.arange(29) % 5)


def test_group_bootstrap_r2_brackets_r2_score_and_is_seeded():
    from sklearn.metrics import r2_score

    from psytwill.compare import group_bootstrap_r2

    rng = np.random.default_rng(0)
    y = rng.normal(size=(200, 3))
    pred = y + rng.normal(scale=0.5, size=y.shape)
    g = np.repeat(np.arange(10), 20)
    lo, hi, draws = group_bootstrap_r2(y, pred, g, n_boot=500, random_state=0)
    assert lo < r2_score(y, pred, multioutput="variance_weighted") < hi
    assert draws.shape == (500,)
    assert np.array_equal(draws, group_bootstrap_r2(y, pred, g, n_boot=500, random_state=0)[2])
    with pytest.raises(SpaceError, match="at least 2 groups"):
        group_bootstrap_r2(y, pred, np.zeros(200), n_boot=10)


def test_group_bootstrap_r2_resamples_whole_groups():
    from psytwill.compare import group_bootstrap_r2

    # perfect in group 0, useless in group 1: draws spread between the two
    y = np.r_[np.linspace(-1, 1, 50), np.linspace(-1, 1, 50)][:, None]
    pred = np.r_[np.linspace(-1, 1, 50), np.zeros(50)][:, None]
    _, _, draws = group_bootstrap_r2(y, pred, np.repeat([0, 1], 50), n_boot=400, random_state=0)
    assert np.isclose(draws.max(), 1.0) and np.isclose(draws.min(), 0.0)


@pytest.mark.parametrize("c", [0.0, 0.3, 1e3])
def test_group_bootstrap_r2_refuses_draws_with_zero_target_variance(c):
    from psytwill.compare import group_bootstrap_r2

    # 2 groups, one constant: a resample of only that group has SST = 0 and no R^2
    rng = np.random.RandomState(0)
    y = np.r_[rng.randn(20), np.full(20, c)]
    pred = y + 0.1 * rng.randn(40)
    g = np.repeat([0, 1], 20)
    with pytest.raises(SpaceError, match=r"^\d+ of 50 bootstrap draws have zero target variance"):
        group_bootstrap_r2(y, pred, g, n_boot=50)
    # a seed whose resamples all draw both groups is defined, and unchanged
    lo, hi, d = group_bootstrap_r2(y, pred, g, n_boot=1, random_state=_both_groups_seed(2))
    assert np.isfinite(d).all() and lo <= hi


def _both_groups_seed(n_g):
    for seed in range(100):
        if len(set(np.random.default_rng(seed).integers(0, n_g, n_g).tolist())) == n_g:
            return seed
    raise AssertionError("no seed draws every group")


def test_ridge_predictivity_unchanged_by_the_oof_split():
    from psytwill.compare import DEFAULT_ALPHAS, _ridge_fit, ridge_predictivity

    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 4))
    Y = X @ rng.normal(size=(4, 2)) + rng.normal(size=(120, 2))
    g = np.repeat(np.arange(6), 20)
    a = ridge_predictivity(X, Y, groups=g, scaling="set")
    f = _ridge_fit(X, Y, groups=g, n_splits=5, alphas=DEFAULT_ALPHAS, random_state=0, scaling="set")
    assert a == f.result
    assert f.oof.shape == Y.shape and np.isfinite(f.oof).all()


# --------------------------------------------------------------------------
# degenerate inputs and numerical edge cases
# --------------------------------------------------------------------------


def test_participation_ratio_survives_a_gesdd_failure(monkeypatch):
    """The default SVD driver can fail on rank-deficient input; the gesvd fallback must catch it."""
    import psytwill.linalg

    X = np.random.default_rng(0).normal(size=(40, 5))
    expected = participation_ratio(X)
    real = np.linalg.svd

    def flaky(*a, **kw):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(psytwill.linalg.np.linalg, "svd", flaky)
    with pytest.warns(RuntimeWarning, match="gesvd"):
        got = participation_ratio(X)
    monkeypatch.setattr(psytwill.linalg.np.linalg, "svd", real)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("scale", [1e160, 1e-160])
def test_participation_ratio_is_scale_free_at_extreme_magnitudes(scale):
    X = np.random.default_rng(0).normal(size=(40, 5)) * [1, 2, 3, 4, 5]
    assert participation_ratio(X * scale) == pytest.approx(participation_ratio(X))


def test_split_half_reliability_drops_nan_rows():
    from psytwill.compare import split_half_reliability

    rng = np.random.default_rng(0)
    truth = rng.normal(size=(30, 3))
    groups = np.repeat(np.arange(30), 4)
    X = truth[groups] + 0.3 * rng.normal(size=(120, 3))
    clean = split_half_reliability(X, groups, n_splits=10)
    Xn = np.vstack([X, np.full((1, 3), np.nan)])
    gn = np.append(groups, 0)
    got = split_half_reliability(Xn, gn, n_splits=10)
    assert np.isfinite(got.reliability)
    assert got.reliability == pytest.approx(clean.reliability)


def test_group_bootstrap_r2_is_shift_invariant():
    from psytwill.compare import group_bootstrap_r2

    rng = np.random.default_rng(0)
    y = rng.normal(size=(200, 2))
    pred = y + 0.5 * rng.normal(size=y.shape)
    g = np.repeat(np.arange(20), 10)
    lo, hi, d = group_bootstrap_r2(y, pred, g, n_boot=200)
    lo2, hi2, d2 = group_bootstrap_r2(y + 1e8, pred + 1e8, g, n_boot=200)
    np.testing.assert_allclose(d2, d, atol=1e-6)


def test_group_bootstrap_r2_drops_nan_rows():
    from psytwill.compare import group_bootstrap_r2

    rng = np.random.default_rng(0)
    y = rng.normal(size=(200, 2))
    pred = y + 0.5 * rng.normal(size=y.shape)
    g = np.repeat(np.arange(20), 10)
    ref = group_bootstrap_r2(y, pred, g, n_boot=200)
    yn, pn = np.vstack([y, [[np.nan, 0.0]]]), np.vstack([pred, [[0.0, 0.0]]])
    got = group_bootstrap_r2(yn, pn, np.append(g, 0), n_boot=200)
    # after the drop the rows are the clean input's, so the draws are too
    assert got[0] == ref[0] and got[1] == ref[1]
    assert np.array_equal(got[2], ref[2])


@pytest.mark.parametrize("k", [0, -1])
def test_knn_indices_refuses_k_below_one(k):
    X = np.random.default_rng(0).normal(size=(10, 3))
    with pytest.raises(SpaceError, match="k"):
        knn_indices(X, k=k)


@pytest.mark.parametrize("n_perm", [0, -3])
def test_permutation_nulls_refuse_n_perm_below_one(n_perm):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
    with pytest.raises(SpaceError, match="n_perm"):
        neighbor_overlap_null(X, Y, k=3, n_perm=n_perm)
    with pytest.raises(SpaceError, match="n_perm"):
        permutation_null(linear_cka, X, Y, n_perm=n_perm)


def test_knn_indices_refuses_nan_rows():
    X = np.random.default_rng(0).normal(size=(10, 3))
    X[4] = np.nan
    with pytest.raises(SpaceError, match="NaN"):
        knn_indices(X, k=3)


@pytest.mark.parametrize("which", ["participation_ratio", "split_half", "bootstrap"])
def test_infinite_values_are_refused_not_dropped_or_zeroed(which):
    from psytwill.compare import group_bootstrap_r2, participation_ratio, split_half_reliability

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    X[5, 1] = np.inf
    g = np.repeat(np.arange(20), 3)
    with pytest.raises(SpaceError, match="infinite"):
        if which == "participation_ratio":
            participation_ratio(X)
        elif which == "split_half":
            split_half_reliability(X, g)
        else:
            group_bootstrap_r2(X, np.zeros_like(X), g, n_boot=20)


# --- CKA: the O(n^2) centring and the n x n linear form ----------------------
# Reference implementations are the earlier forms, kept here so the faster
# ones are held to them rather than only to known values.


def _center_gram_reference(K):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def _rbf_cka_reference(X, Y, gamma=None):
    from psytwill import compare

    A, B, _, _ = compare._align(X, Y)
    Kc = _center_gram_reference(compare._rbf_gram(A, gamma))
    Lc = _center_gram_reference(compare._rbf_gram(B, gamma))
    denom = np.linalg.norm(Kc, ord="fro") * np.linalg.norm(Lc, ord="fro")
    return 0.0 if denom == 0 else float((Kc * Lc).sum() / denom)


def _linear_cka_reference(X, Y):
    from psytwill import compare

    A, B, _, _ = compare._align(X, Y)
    A, B = compare._column_center(A), compare._column_center(B)
    cross = np.linalg.norm(B.T @ A, ord="fro") ** 2
    denom = np.linalg.norm(A.T @ A, ord="fro") * np.linalg.norm(B.T @ B, ord="fro")
    return 0.0 if denom == 0 else float(cross / denom)


def _cka_fixtures():
    rng = np.random.default_rng(11)
    cases = []
    for n, da, db, offset in [(3, 1, 1, 0.0), (3, 5, 2, 0.0), (40, 3, 7, 100.0), (60, 200, 150, 0.0),
                              (25, 400, 3, 1e3), (300, 20, 20, 1e-3), (120, 128, 512, 10.0)]:
        X = rng.standard_normal((n, da)) * rng.uniform(0.1, 10, da) + offset
        Y = rng.standard_normal((n, db)) + offset
        m = min(da, db)
        Y[:, :m] += 0.5 * X[:, :m]
        cases.append((X, Y))
    X, Y = cases[3]
    X, Y = X.copy(), Y.copy()
    X[4, 0] = np.nan  # a NaN row, dropped jointly
    Y[9, 3] = np.nan
    cases.append((X, Y))
    return cases


@pytest.mark.parametrize("case", range(len(_cka_fixtures())))
def test_rbf_cka_matches_the_projection_centring(case):
    X, Y = _cka_fixtures()[case]
    for gamma in (None, 0.05):
        assert rbf_cka(X, Y, gamma=gamma) == pytest.approx(_rbf_cka_reference(X, Y, gamma), rel=1e-12, abs=0)


def test_cka_of_a_constant_space_is_zero():
    """A space whose RBF Gram is numerically constant reads exactly 0.0 under RBF CKA.

    That covers identical rows, and also distances that vanish against the
    bandwidth: the median-bandwidth Gram then rounds to all ones. An all-equal
    Gram centres to exactly zero by means; the two-product centring left a
    ~1e-16 residue there, and CKA normalised that residue into an arbitrary
    value. The denominator is now exactly 0 and the read is 0.0, the convention
    linear CKA already followed. This is an accepted output change.
    """
    rng = np.random.default_rng(2)
    X, Y = np.ones((10, 30)), rng.standard_normal((10, 40))
    assert rbf_cka(X, Y) == 0.0 and rbf_cka(Y, X) == 0.0
    assert linear_cka(X, Y) == 0.0 == _linear_cka_reference(X, Y)
    # near-constant: every row equal to Y[0] except row 0, shifted by 1e-9
    Z = np.tile(Y[0], (10, 1))
    Z[0] += 1e-9
    assert rbf_cka(Z, Y) == 0.0 and rbf_cka(Y, Z) == 0.0


def test_center_gram_matches_the_projection_form():
    from psytwill.compare import _center_gram

    rng = np.random.default_rng(3)
    for n in (1, 2, 5, 80):
        K = rng.standard_normal((n, n))
        K = K @ K.T + 50.0
        np.testing.assert_allclose(_center_gram(K), _center_gram_reference(K), rtol=1e-12, atol=1e-12 * np.abs(K).max())


@pytest.mark.parametrize("case", range(len(_cka_fixtures())))
def test_linear_cka_matches_the_feature_space_form(case):
    X, Y = _cka_fixtures()[case]
    assert linear_cka(X, Y) == pytest.approx(_linear_cka_reference(X, Y), rel=1e-12, abs=0)
    assert linear_cka(Y, X) == pytest.approx(_linear_cka_reference(Y, X), rel=1e-12, abs=0)


def test_linear_cka_orthogonal_spaces_read_zero_in_both_forms():
    """Exactly unrelated spaces: both forms are rounding noise around 0, nothing more."""
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.standard_normal((50, 50)) - 0.0)
    Q = Q - Q.mean(axis=0)  # centred columns, still near-orthogonal subspaces
    X = Q[:, :10] @ rng.standard_normal((10, 300))
    Y = Q[:, 20:30] @ rng.standard_normal((10, 300))
    assert abs(linear_cka(X, Y) - _linear_cka_reference(X, Y)) < 1e-12


def _second_order_rsa_reference(X, Y, metric):
    """Spearman of the two off-diagonal RDMs, through the per-pair helpers."""
    from psytwill import compare
    from psytwill.metrics import get_metric

    A, B, _, _ = compare._align(X, Y)
    func = get_metric(metric).func
    a, b = compare._rank(compare._offdiag(func(A, A))), compare._rank(compare._offdiag(func(B, B)))
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if denom == 0 else float(a @ b / denom)


@pytest.mark.parametrize("metric", ["correlation", "cosine", "euclidean", "spearman"])
def test_second_order_rsa_matches_the_spearman_form(metric):
    """Split into per-space sides, RSA is the same float as before, ties and constants included."""
    rng = np.random.default_rng(13)
    cases = list(_cka_fixtures())
    cases.append((rng.integers(0, 3, (30, 2)).astype(float), rng.standard_normal((30, 4))))  # tied ranks
    cases.append((np.ones((12, 3)), rng.standard_normal((12, 5))))  # constant RDM side
    for X, Y in cases:
        with np.errstate(invalid="ignore", divide="ignore"):
            got, want = second_order_rsa(X, Y, metric=metric), _second_order_rsa_reference(X, Y, metric)
        assert got == want or (np.isnan(got) and np.isnan(want))


# --- kNN selection: partition, then the stable sort's tie order ---------------


def _knn_reference(X, k, metric):
    from psytwill import compare
    from psytwill.metrics import get_metric

    A = compare._as_2d(X, "X")
    n = A.shape[0]
    cfg = get_metric(metric)
    sign = -1.0 if cfg.form == "similarity" else 1.0
    D = sign * cfg.func(A, A)
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, : min(k, n - 1)].copy()


def _knn_fixtures():
    rng = np.random.default_rng(7)
    dup = rng.standard_normal((40, 3))
    dup[rng.integers(0, 40, 20)] = dup[0]  # exact duplicate rows: tied distances
    zeros = rng.standard_normal((30, 4))
    zeros[::3] = 0.0  # zero-norm rows: cosine 0 against everything
    inf = rng.standard_normal((25, 3))
    inf[6, 1] = np.inf  # NaN distances, which a stable sort puts last
    return [
        rng.standard_normal((3, 2)),
        rng.integers(0, 3, (60, 2)).astype(float),  # a coarse grid: ties everywhere
        rng.integers(0, 2, (50, 1)).astype(float),  # one column, two values
        dup,
        zeros,
        inf,
        rng.standard_normal((200, 16)),
    ]


@pytest.mark.parametrize("case", range(len(_knn_fixtures())))
@pytest.mark.parametrize("metric", ["cosine", "correlation", "spearman", "euclidean"])
@pytest.mark.parametrize("chunk", [1, 7, 1 << 23])
def test_knn_indices_matches_the_stable_argsort(case, metric, chunk, monkeypatch):
    """Same neighbours, same tie order, same dtype as a full stable argsort, for any block size."""
    from psytwill import compare

    monkeypatch.setattr(compare, "_KNN_CHUNK_ENTRIES", chunk)
    X = _knn_fixtures()[case]
    n = X.shape[0]
    with np.errstate(invalid="ignore"):
        for k in (1, 2, 5, n - 1, n + 4):
            got, want = knn_indices(X, k=k, metric=metric), _knn_reference(X, k, metric)
            assert got.dtype == want.dtype and got.shape == want.shape
            np.testing.assert_array_equal(got, want)


def test_knn_indices_takes_the_lowest_index_among_tied_neighbours():
    # row 0 sits at distance 1 from rows 1..4 alike; a stable sort lists them in index order
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [5.0, 5.0]])
    assert knn_indices(X, k=2, metric="euclidean")[0].tolist() == [1, 2]
    assert knn_indices(X, k=4, metric="euclidean")[0].tolist() == [1, 2, 3, 4]


# --- split-half reliability: one grouping pass, centring per split ------------


def _split_half_reference(X, groups, *, n_splits=50, random_state=0):
    """The earlier per-label scan and per-dimension _pearson, for equivalence."""
    import pandas as pd

    from psytwill import compare

    A = compare._as_2d(X, "X")
    g = np.asarray(groups)
    finite = ~np.isnan(A).any(axis=1)
    A, g = A[finite], g[finite]
    order = {lab: i for i, lab in enumerate(pd.unique(g))}
    members = {lab: np.flatnonzero(g == lab) for lab in order}
    singletons = [lab for lab, idx in members.items() if len(idx) < 2]
    usable = [lab for lab in order if len(members[lab]) >= 2]
    rng = np.random.RandomState(random_state)
    per_split = []
    for _ in range(n_splits):
        left = np.empty((len(usable), A.shape[1]))
        right = np.empty_like(left)
        for row, lab in enumerate(usable):
            idx = members[lab].copy()
            rng.shuffle(idx)
            half = len(idx) // 2
            left[row] = A[idx[:half]].mean(axis=0)
            right[row] = A[idx[half:]].mean(axis=0)
        rs = [compare._pearson(left[:, d], right[:, d]) for d in range(A.shape[1])]
        per_split.append(float(np.mean(rs)))
    return per_split, len(usable), len(singletons)


def _reliability_fixtures():
    import pandas as pd

    rng = np.random.default_rng(13)
    out = []
    # shuffled integer labels, uneven replicate counts, singletons
    g = np.concatenate([np.repeat(np.arange(30), rng.integers(1, 7, 30)), [99, 98]])
    rng.shuffle(g)
    X = rng.standard_normal((len(g), 6)) + 0.3 * (g[:, None] % 5)
    out.append((X, g))
    # string labels in an object array, first-appearance order differing from sorted
    gs = np.array([f"stim-{v:02d}" for v in g], dtype=object)
    out.append((X, gs))
    # a NaN replicate row, a constant dimension (Pearson 0), one dimension
    X2 = X.copy()
    X2[3, 2] = np.nan
    X2[:, 4] = 7.0
    out.append((X2, g))
    out.append((X[:, :1], g))
    # a float label column with a NaN label: never equal to itself, so its rows are a singleton
    gf = g.astype(float)
    gf[gf == g[0]] = np.nan
    out.append((X, gf))
    # None as a label (equal to itself under ==) and a mixed-type object column
    go = g.astype(object)
    go[go == g[1]] = None
    out.append((X, go))
    gm = np.array([v if v % 2 else str(v) for v in g], dtype=object)
    out.append((X, gm))
    # from pandas: a categorical and an Int64 column, as callers pass them
    out.append((X, pd.Categorical(gs)))
    out.append((X, pd.array(g, dtype="Int64")))
    # many replicates per group (pairwise-summed half means), wide space
    gw = np.repeat(np.arange(8), 40)
    out.append((rng.standard_normal((320, 40)) + rng.standard_normal((8, 40)).repeat(40, axis=0), gw))
    return out


@pytest.mark.parametrize("case", range(len(_reliability_fixtures())))
def test_split_half_reliability_matches_the_label_scan(case):
    from psytwill.compare import split_half_reliability

    X, g = _reliability_fixtures()[case]
    for seed in (0, 5):
        res = split_half_reliability(X, g, n_splits=7, random_state=seed)
        per_split, n_groups, n_singleton = _split_half_reference(X, g, n_splits=7, random_state=seed)
        assert res.per_split == per_split  # bit-identical: same RNG draws, same reductions
        assert (res.n_groups, res.n_singleton, res.n_splits) == (n_groups, n_singleton, 7)


def test_split_half_reliability_refuses_a_pandas_na_label_as_before(rng):
    """Pinned for equivalence with the label scan, not as a designed refusal."""
    import pandas as pd

    from psytwill.compare import split_half_reliability

    g = np.array(["a", "a", "b", "b", "c", "c", pd.NA, pd.NA], dtype=object)
    with pytest.raises(TypeError, match="ambiguous"):
        split_half_reliability(rng.randn(8, 3), g, n_splits=2)
