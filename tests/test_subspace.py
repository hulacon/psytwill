"""Variance-matched random subspaces (the bottleneck-share control)."""

import numpy as np
import pytest

from psytwill.exceptions import SpaceError
from psytwill.subspace import captured_share, matched_subspaces, route_share

D, K, N = 24, 4, 600


@pytest.fixture
def X():
    rng = np.random.default_rng(0)
    scales = np.geomspace(5.0, 0.2, D)  # a steep spectrum: uniform k-subspaces sit near k/d
    return rng.normal(size=(N, D)) * scales @ np.linalg.qr(rng.normal(size=(D, D)))[0]


def _top_pcs(X, k):
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:k].T


def test_route_share_of_the_top_pcs_is_their_eigenvalue_share(X):
    Xc = X - X.mean(0)
    ev = np.linalg.eigvalsh(np.cov(Xc, rowvar=False))[::-1]
    Q = _top_pcs(X, K)
    want = ev[:K].sum() / ev.sum()
    assert route_share(X, Xc @ Q) == pytest.approx(want, abs=1e-10)
    # coordinates given in any invertible mix of the route measure the same span
    mix = np.random.default_rng(1).normal(size=(K, K))
    assert route_share(X, Xc @ Q @ mix + 3.0) == pytest.approx(want, abs=1e-10)
    assert captured_share(X, Q) == pytest.approx(want, abs=1e-10)


@pytest.mark.parametrize("which", ["high", "low"])
def test_matches_shares_uniform_draws_cannot_reach(X, which):
    uniform = [captured_share(X, np.linalg.qr(np.random.default_rng(s).normal(size=(D, K)))[0]) for s in range(200)]
    # halfway between the uniform draws' reach and the extreme (top or bottom k PCs, which no draw attains)
    if which == "high":
        target = (max(uniform) + captured_share(X, _top_pcs(X, K))) / 2
    else:
        target = (min(uniform) + captured_share(X, _top_pcs(X, D)[:, -K:])) / 2
    assert not (min(uniform) <= target <= max(uniform)), "fixture should put the target outside uniform reach"
    m = matched_subspaces(X, K, target, n=50, n_pool=2000, tol=0.02, random_state=0)
    assert len(m.bases) == 50 and np.all(np.abs(m.shares - target) <= 0.02)
    for B in m.bases[:5]:
        assert B.shape == (D, K)
        np.testing.assert_allclose(B.T @ B, np.eye(K), atol=1e-10)


def test_same_seed_same_draws_and_a_shared_rng_is_consumed(X):
    a = matched_subspaces(X, K, 0.3, n=10, n_pool=500, tol=0.05, random_state=7)
    b = matched_subspaces(X, K, 0.3, n=10, n_pool=500, tol=0.05, random_state=np.random.RandomState(7))
    np.testing.assert_array_equal(a.shares, b.shares)
    rng = np.random.RandomState(7)
    matched_subspaces(X, K, 0.3, n=10, n_pool=500, tol=0.05, random_state=rng)
    assert rng.standard_normal() != np.random.RandomState(7).standard_normal()


def test_route_carrying_the_signal_beats_matched_random(X):
    """The use it exists for: a route that holds the target's direction stands out from matched draws."""
    rng = np.random.default_rng(2)
    Xc = X - X.mean(0)
    Q = _top_pcs(X, D)[:, 8:8 + K]  # mid-spectrum route
    y = Xc @ Q[:, 0] + 0.1 * rng.normal(size=N)

    def r2_through(B):
        Z = Xc @ B
        beta, *_ = np.linalg.lstsq(Z, y - y.mean(), rcond=None)
        return 1 - ((y - y.mean() - Z @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    m = matched_subspaces(X, K, captured_share(X, Q), n=100, n_pool=3000, tol=0.02, random_state=0)
    rand = np.array([r2_through(B) for B in m.bases])
    assert r2_through(Q) > np.quantile(rand, 0.99)


def test_refuses_what_it_cannot_match(X):
    with pytest.raises(SpaceError, match="brackets"):
        matched_subspaces(X, K, 0.999, n=5, n_pool=50, random_state=0)
    with pytest.raises(SpaceError, match="matching failed"):
        matched_subspaces(X, K, 0.3, n=50, n_pool=50, tol=1e-9, random_state=0)
    with pytest.raises(SpaceError, match="strictly between"):
        matched_subspaces(X, D, 0.5, random_state=0)


def test_route_share_counts_the_route_span_not_its_column_count(X):
    Xc = X - X.mean(0)
    q = _top_pcs(X, 1)
    one = route_share(X, Xc @ q)
    # a route repeating one direction spans one dimension, however many columns
    assert route_share(X, np.hstack([Xc @ q, 2 * (Xc @ q)])) == pytest.approx(one, abs=1e-10)
    # a constant route spans nothing, at zero or at any other level
    assert route_share(X, np.zeros((N, K))) == 0.0
    assert route_share(X, np.full((N, K), 0.7)) == 0.0
    # the span does not depend on how each coordinate is scaled
    two = route_share(X, Xc[:, :2])
    for s in (1e3, 1e5, 1e6):
        assert route_share(X, np.c_[Xc[:, 0] * s, Xc[:, 1] / s]) == pytest.approx(two, abs=1e-10)
    # one coordinate given as a vector is a one-column route
    assert route_share(X, (Xc @ q).ravel()) == pytest.approx(one, abs=1e-10)


@pytest.fixture
def X_deficient():
    """Rank 6 in d = 12 (a steep spectrum): half of X's dimensions carry no variance."""
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(N, 6)) * np.geomspace(5.0, 0.2, 6)
    return Z @ np.linalg.qr(rng.normal(size=(12, 12)))[0][:6]


def test_draws_on_a_rank_deficient_x_stay_in_its_column_space(X_deficient):
    # a low target is met by choosing X's low-variance directions, never by
    # retreating into directions X does not vary in
    X = X_deficient
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    span = Vt[:6].T
    target = captured_share(X, span[:, -K:])
    target = target + 0.5 * (K / 6 - target)  # between the bottom-k PCs and a uniform draw in the span
    m = matched_subspaces(X, K, target, n=50, n_pool=2000, tol=0.02, random_state=0)
    for B in m.bases:
        np.testing.assert_allclose(np.linalg.norm(span.T @ B) ** 2, K, atol=1e-8)


@pytest.mark.parametrize("n", [0, -3, 2.5, 10.0, True, "10", None])
def test_n_must_be_an_integer_of_at_least_one(X, n):
    with pytest.raises(SpaceError, match=r"n=.* must be an integer >= 1"):
        matched_subspaces(X, K, 0.3, n=n, n_pool=500, tol=0.05, random_state=0)


def test_n_accepts_numpy_integers(X):
    a = matched_subspaces(X, K, 0.3, n=np.int64(10), n_pool=500, tol=0.05, random_state=7)
    assert len(a.bases) == 10


def test_k_must_lie_below_x_rank(X_deficient):
    with pytest.raises(SpaceError, match="rank 6"):
        matched_subspaces(X_deficient, 6, 0.5, random_state=0)


def _ref_matched_subspaces(X, k, target_share, *, n=1000, n_pool=20000, tol=0.01, gamma_grid=None,
                           sweep_reps=10, random_state=0):
    """matched_subspaces as it was when the whole pool was kept and sorted, each share read as ||Xc Q||^2.

    The result also carries ``pool_dist``, every draw's distance from the target, sorted, so a
    test can check that its fixture has no near-tie at or above the cut.
    """
    from psytwill.subspace import NULL_REL_TOL, MatchedSubspaces, _rng

    if not 0 < k < X.shape[1]:
        raise SpaceError(f"k={k} must lie strictly between 0 and X's {X.shape[1]} columns")
    if n > n_pool:
        raise SpaceError(f"n={n} nearest cannot exceed the pool of {n_pool} draws")
    rng = _rng(random_state)
    Xc = X - X.mean(0)
    tot = (Xc ** 2).sum()
    evals, evecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
    live = evals > evals.max() * NULL_REL_TOL if evals.max() > 0 else np.zeros(evals.shape, dtype=bool)
    evals, evecs = evals[live] / evals.max(), evecs[:, live]
    d = int(evals.size)
    if k >= d:
        raise SpaceError(f"k={k} must lie below X's rank {d} (random k-subspaces are drawn in X's "
                         "column space)")

    def draw(g):
        G = rng.standard_normal((d, k)) * (evals ** (g / 2))[:, None]
        Q, _ = np.linalg.qr(evecs @ G)
        return Q

    grid = np.linspace(-4, 4, 81) if gamma_grid is None else np.asarray(gamma_grid, dtype=float)
    mean_share = np.array([np.mean([((Xc @ draw(g)) ** 2).sum() / tot for _ in range(sweep_reps)])
                           for g in grid])
    below, above = grid[mean_share <= target_share], grid[mean_share >= target_share]
    if not len(below) or not len(above):
        raise SpaceError(
            f"no gamma in [{grid.min():g}, {grid.max():g}] brackets the target share {target_share:.4f} "
            f"(sweep spans {mean_share.min():.4f}-{mean_share.max():.4f}); widen gamma_grid")
    g_lo, g_hi = below.max() - 0.1, above.min() + 0.1
    lo, hi = min(g_lo, g_hi), max(g_lo, g_hi)
    cand = []
    for _ in range(n_pool):
        g = rng.uniform(lo, hi)
        G = rng.standard_normal((d, k)) * (evals ** (g / 2))[:, None]
        Q, _ = np.linalg.qr(evecs @ G)
        cand.append((abs(float(((Xc @ Q) ** 2).sum() / tot) - target_share), Q))
    cand.sort(key=lambda c: c[0])
    if cand[n - 1][0] > tol:
        raise SpaceError(
            f"variance matching failed: the {n}-th nearest random subspace is {cand[n - 1][0]:.4f} from the "
            f"target share {target_share:.4f} (tol {tol}); enlarge n_pool or lower n")
    bases = [Q for _, Q in cand[:n]]
    shares = np.array([float(((Xc @ Q) ** 2).sum() / tot) for Q in bases])
    out = MatchedSubspaces(bases=bases, shares=shares, target_share=float(target_share),
                           gamma_bracket=(float(lo), float(hi)))
    out.pool_dist = np.array([c[0] for c in cand])
    return out


def _outcome(fn, X, k, share, **kw):
    rs = np.random.RandomState(kw.pop("seed", 0))
    try:
        ms = fn(X, k, share, random_state=rs, **kw)
    except (SpaceError, IndexError) as e:
        return ("raised", type(e), str(e), rs.randint(1 << 30))
    return ("ok", ms, rs.randint(1 << 30))  # the draw after: the stream was consumed identically


def _isotropic():
    """Rows of every +-1 sign pattern: an exactly isotropic covariance, so draws' shares tie to the ulp."""
    import itertools

    return np.array(list(itertools.product((-1.0, 1.0), repeat=4)))


def _assert_orthonormal(B):
    np.testing.assert_allclose(B.T @ B, np.eye(B.shape[1]), atol=1e-12)


def _min_principal_cos(A, B):
    return float(np.linalg.svd(A.T @ B, compute_uv=False).min())


@pytest.mark.parametrize("case", [
    dict(k=K, share=0.35, n=40, n_pool=400),
    dict(k=K, share=0.35, n=1, n_pool=50),
    dict(k=K, share=0.35, n=50, n_pool=50),  # the whole pool
    dict(k=1, share=0.02, n=30, n_pool=300, sweep_reps=3),
    dict(k=K, share=0.1, n=30, n_pool=300, deficient=True),  # null directions; low-variance eigenvalues
    dict(k=K, share=0.35, n=40, n_pool=400, tol=1e-6),  # refused: the n-th nearest is too far
    dict(k=K, share=0.99, n=10, n_pool=50),  # refused: no gamma brackets the share
    dict(k=K, share=0.35, n=60, n_pool=50),  # refused: n > pool
    dict(k=D, share=0.35, n=10, n_pool=50),  # refused: k not below the columns
])
def test_matched_subspaces_keeps_the_draws_the_full_sort_on_the_data_share_kept(X, X_deficient, case):
    # the share is read in X's eigenbasis and bases are formed for the kept draws only: on fixtures
    # with no near-tie at or above the cut, the same draws are kept in the same order, their shares
    # agree with ||Xc Q||^2 to rounding, and each basis spans the same subspace (rotated within it)
    case = dict(case)
    k, share = case.pop("k"), case.pop("share")
    Xi = X_deficient if case.pop("deficient", False) else X
    got = _outcome(matched_subspaces, Xi, k, share, **case)
    want = _outcome(_ref_matched_subspaces, Xi, k, share, **case)
    assert got[0] == want[0]
    if got[0] == "raised":
        assert got[1:] == want[1:]
        return
    g, w = got[1], want[1]
    n = case["n"]
    gaps = np.diff(w.pool_dist[:n + 1])
    assert gaps.size == 0 or gaps.min() > 1e-9  # no near-tie: the order is determined
    assert len(g.bases) == len(w.bases) == n
    for a, b in zip(g.bases, w.bases):
        assert a.shape == b.shape
        _assert_orthonormal(a)
        assert _min_principal_cos(a, b) >= 1 - 1e-10
    np.testing.assert_allclose(g.shares, w.shares, rtol=1e-12, atol=0)
    np.testing.assert_allclose(g.shares, [captured_share(Xi, B) for B in g.bases], rtol=1e-12, atol=0)
    assert g.gamma_bracket == w.gamma_bracket and g.target_share == w.target_share
    assert got[2] == want[2]  # the draw after: the stream was consumed identically


def test_matched_subspaces_on_exact_ties_keeps_valid_draws_from_the_same_stream():
    # an isotropic X ties every draw's share to the ulp, so which tied draw is kept may differ
    # from the full sort; what is kept is still a valid match from the same stream of draws
    Xi = _isotropic()
    kw = dict(n=25, n_pool=300, gamma_grid=np.linspace(-1, 1, 5))
    got = _outcome(matched_subspaces, Xi, 2, 0.5, **kw)
    want = _outcome(_ref_matched_subspaces, Xi, 2, 0.5, **kw)
    assert got[0] == want[0] == "ok"
    g, w = got[1], want[1]
    assert len(g.bases) == 25 and g.gamma_bracket == w.gamma_bracket
    for B in g.bases:
        _assert_orthonormal(B)
    np.testing.assert_allclose(g.shares, 0.5, rtol=1e-12, atol=0)
    np.testing.assert_allclose(g.shares, [captured_share(Xi, B) for B in g.bases], rtol=1e-12, atol=0)
    assert got[2] == want[2]


def test_isotropic_fixture_draws_do_tie():
    # the tie case above is only a tie case if equal distances occur among the pool's draws
    Xi = _isotropic()
    rng = np.random.default_rng(0)
    Xc = Xi - Xi.mean(0)
    vals = [float(((Xc @ np.linalg.qr(rng.normal(size=(4, 2)))[0]) ** 2).sum() / (Xc ** 2).sum()) for _ in range(300)]
    assert len(set(vals)) < 100
