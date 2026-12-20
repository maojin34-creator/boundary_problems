"""Пластина-ребро: T'' - m^2 (T - T_inf) = 0, T(0)=T_b, T'(L)=0 (торец изолирован).

m^2 = hP/(kA) [1/м^2]. Безразмерно: th'' - beta^2 th = 0, th(0)=1, th'(1)=0,
th = (T - T_inf)/(T_b - T_inf), xi = x/L, beta^2 = m^2 L^2.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from .solver import solve_fd
from .convergence import refine


def theta_exact(beta2, xi):
    b = np.sqrt(beta2)
    return np.cosh(b * (1 - xi)) / np.cosh(b)


def fin_theta(beta2, n):
    """Схема O(h^2) с условием th'(1)=0 порядка O(h^2)."""
    zero = lambda x: np.zeros_like(x)
    return solve_fd(lambda x: np.ones_like(x), lambda x: beta2 * np.ones_like(x), zero,
                    0.0, 1.0, n, ('D', 1.0), ('R', 0.0, 0.0))


def m2_from_setup(h, P, k, A):
    """m^2 = hP/(kA); h - коэфф. теплоотдачи, P - периметр, k - теплопроводность, A - площадь сечения."""
    return h * P / (k * A)


@dataclass
class FinResult:
    x: np.ndarray          # м
    T: np.ndarray          # К (сетка 2n)
    T_rich: np.ndarray     # К, Ричардсон в узлах грубой сетки
    x_c: np.ndarray
    n: int
    est: float             # оценка погрешности по Рунге, К
    T_exact: np.ndarray
    err_true: float        # max|T - T_exact|, К
    T_tip: float
    Q: float               # тепловой поток через основание, Вт (если известны k, A)
    efficiency: float
    m2: float
    L: float


def fin_exact(m2, L, Tb, Tinf, x):
    return Tinf + (Tb - Tinf) * theta_exact(m2 * L**2, x / L)


def fin_solve(m2, L, Tb, Tinf, kA=None, tol=1e-6):
    """Лучший метод: схема O(h^2) + автоматическое сгущение по Рунге + экстраполяция Ричардсона.
    kA - произведение k*A (Вт*м/К) для расчёта теплового потока; если None, Q = nan."""
    beta2 = m2 * L**2
    r = refine(lambda n: fin_theta(beta2, n), n0=10, tol=tol / abs(Tb - Tinf))
    dT = Tb - Tinf
    x = r['x'] * L
    T = Tinf + dT * r['y']
    T_rich = Tinf + dT * r['y_rich']
    T_ex = fin_exact(m2, L, Tb, Tinf, x)
    m = np.sqrt(m2)
    Q = kA * m * dT * np.tanh(m * L) if kA else np.nan
    eff = np.tanh(m * L) / (m * L)
    return FinResult(x, T, T_rich, r['x_c'] * L, r['n'], r['est'] * dT, T_ex,
                     float(np.max(np.abs(T - T_ex))), float(T[-1]), Q, eff, m2, L)


def fit_beta2(x_meas, T_meas, L, Tb, Tinf, m2_guess=50.0):
    """Подбор m^2 = hP/(kA) по измеренным точкам (x, T) методом наименьших квадратов.
    Возвращает m2 и RMS остатков (К)."""
    x_meas, T_meas = np.asarray(x_meas, float), np.asarray(T_meas, float)
    res = lambda p: fin_exact(p[0] ** 2, L, Tb, Tinf, x_meas) - T_meas
    s = least_squares(res, [np.sqrt(m2_guess)])
    return s.x[0] ** 2, float(np.sqrt(np.mean(s.fun**2)))
