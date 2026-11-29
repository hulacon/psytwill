"""Metric functions: known values, NaN propagation, registry."""

import numpy as np
import pytest

from psytwill.exceptions import MetricError
from psytwill.metrics import (
    correlation,
    cosine,
    euclidean,
    get_metric,
    spearman,
)


def test_cosine_identity_and_orthogonal():
    X = np.eye(3)
    M = cosine(X, X)
    assert np.allclose(M, np.eye(3))


def test_cosine_renormalizes():
    X = np.array([[2.0, 0.0]])
    Y = np.array([[0.5, 0.0]])
    assert cosine(X, Y)[0, 0] == pytest.approx(1.0)


def test_cosine_zero_row_convention():
    # crossmodal.py convention: zero vector -> similarity 0, not NaN
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    M = cosine(X, X)
    assert M[0, 1] == pytest.approx(0.0)


def test_correlation_known_value():
    X = np.array([[1.0, 2.0, 3.0]])
    Y = np.array([[2.0, 4.0, 6.0], [3.0, 2.0, 1.0]])
    M = correlation(X, Y)
    assert M[0, 0] == pytest.approx(1.0)
    assert M[0, 1] == pytest.approx(-1.0)


def test_correlation_is_scale_and_shift_invariant():
    rng = np.random.RandomState(0)
    X = rng.randn(3, 5)
    assert np.allclose(correlation(X, X), correlation(X * 3 + 7, X))


def test_spearman_monotone_invariance():
    X = np.array([[1.0, 2.0, 3.0, 4.0]])
    Y = np.array([[1.0, 10.0, 100.0, 1000.0]])  # monotone transform of X
    assert spearman(X, Y)[0, 0] == pytest.approx(1.0)


def test_euclidean_known_values():
    X = np.array([[0.0, 0.0], [3.0, 4.0]])
    M = euclidean(X, X)
    assert M[0, 0] == pytest.approx(0.0)
    assert M[0, 1] == pytest.approx(5.0)
    assert M[1, 0] == pytest.approx(5.0)


@pytest.mark.parametrize("func", [cosine, correlation, spearman, euclidean])
def test_nan_row_propagates(func):
    X = np.array([[1.0, 2.0], [np.nan, 1.0], [0.5, 0.5]])
    M = func(X, X)
    assert np.isnan(M[1, :]).all()
    assert np.isnan(M[:, 1]).all()
    assert not np.isnan(M[0, 0]) and not np.isnan(M[2, 0])


def test_registry_forms():
    assert get_metric("cosine").form == "similarity"
    assert get_metric("euclidean").form == "distance"


def test_unknown_metric_raises():
    with pytest.raises(MetricError, match="Unknown metric"):
        get_metric("manhattan")


def test_correlation_constant_rows_are_zero_not_unit():
    # 0.1 is not exact in binary: centring leaves ~1e-17 residuals, which
    # normalising would blow up into a unit vector (r = +-1).
    X = np.array([[0.1, 0.1, 0.1], [0.7, 0.7, 0.7], [1.0, 2.0, 3.0]])
    M = correlation(X, X)
    assert M[0, 1] == 0.0 and M[0, 2] == 0.0 and M[1, 2] == 0.0
    assert M[0, 0] == 0.0  # the constant-row convention, as for a zero-norm row
    assert M[2, 2] == pytest.approx(1.0)


def test_euclidean_is_exact_far_from_the_origin():
    rng = np.random.default_rng(0)
    X = rng.normal(1000.0, 1.0, size=(20, 50))
    Y = rng.normal(1000.0, 1.0, size=(7, 50))
    exact = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
    np.testing.assert_allclose(euclidean(X, Y), exact, rtol=1e-9)
    D = euclidean(X, X)
    assert np.all(np.diag(D) == 0.0)
    exact_self = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.testing.assert_allclose(D, exact_self, rtol=1e-9, atol=1e-9)


def test_euclidean_self_keeps_nan_rows_nan():
    X = np.array([[1000.0, 1.0], [np.nan, 2.0], [1001.0, 3.0]])
    D = euclidean(X, X)
    assert np.isnan(D[1]).all() and np.isnan(D[:, 1]).all()
    assert D[0, 0] == 0.0 and D[0, 2] == pytest.approx(np.sqrt(5.0))


def test_correlation_infinite_constant_row_stays_nan():
    # inf == inf, but an all-inf row is not a constant one: it must propagate
    # NaN as before, not be zeroed into r = 0.
    X = np.array([[np.inf, np.inf, np.inf], [-np.inf, -np.inf, -np.inf], [1.0, 2.0, 3.0]])
    M = correlation(X, X)
    assert np.isnan(M[0]).all() and np.isnan(M[1]).all()
    assert M[2, 2] == pytest.approx(1.0)
