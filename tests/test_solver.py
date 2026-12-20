import numpy as np
import pytest
from lab5 import solve_fd, fin_solve, bessel_fd, bessel_exact, convergence, fit_beta2
from lab5.fin import fin_theta, theta_exact, fin_exact


def test_thomas_vs_scipy():
    from scipy.linalg import solve_banded
    from lab5.solver import thomas
    n = 30
    rng = np.random.default_rng(0)
    lo, up = rng.random(n), rng.random(n)
    di = 3 + rng.random(n)
    lo[0] = up[-1] = 0
    rhs = rng.random(n)
    y, _ = thomas(lo, di, up, rhs)
    ab = np.vstack([np.r_[0, up[:-1]], di, np.r_[lo[1:], 0]])
    assert np.allclose(y, solve_banded((1, 1), ab, rhs))


def test_second_order_fin():
    b2 = 0.7
    errs = []
    for n in (20, 40, 80):
        x, y = fin_theta(b2, n)[:2]
        errs.append(np.max(np.abs(y - theta_exact(b2, x))))
    assert np.log2(errs[0] / errs[1]) == pytest.approx(2, abs=0.1)
    assert np.log2(errs[1] / errs[2]) == pytest.approx(2, abs=0.1)


def test_notebook_values():
    x, y = fin_theta(22 * 0.01, 20)[:2]
    assert 290 + 130 * y[-1] == pytest.approx(406.9037, abs=1e-3)
    x, y = fin_theta(70 * 0.01, 20)[:2]
    assert 290 + 130 * y[-1] == pytest.approx(384.8322, abs=1e-3)


def test_bessel_order():
    rows = convergence(lambda n: bessel_fd(1, 1, 10, n),
                       lambda x: bessel_exact(1, 1, 10, x), [40, 80, 160, 320])
    assert rows[-1][2] == pytest.approx(2, abs=0.1)


def test_fin_solve_accuracy_and_flux():
    r = fin_solve(22.0, 0.1, 420, 290, kA=1.0, tol=1e-4)
    assert r.err_true < 1e-4
    assert r.err_true < 5 * r.est + 1e-12
    m = np.sqrt(22.0)
    assert r.Q == pytest.approx(m * 130 * np.tanh(m * 0.1), rel=1e-6)
    assert np.max(np.abs(r.T_rich - fin_exact(22.0, 0.1, 420, 290, r.x_c))) < r.err_true


def test_fit():
    x = np.linspace(0, 0.1, 8)
    T = fin_exact(70.0, 0.1, 420, 290, x) + np.random.default_rng(1).normal(0, 0.05, 8)
    m2, rms = fit_beta2(x, T, 0.1, 420, 290)
    assert m2 == pytest.approx(70, rel=0.05)
