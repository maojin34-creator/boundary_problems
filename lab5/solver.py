"""Разностная схема O(h^2) для -(k u')' + q u = f и метод прогонки."""
import numpy as np


def thomas(lo, di, up, rhs):
    """Метод прогонки. lo, di, up - нижняя/главная/верхняя диагонали (длина n+1).
    Возвращает решение и ведущие элементы."""
    n = len(di)
    c = np.zeros(n)
    d = np.zeros(n)
    piv = np.zeros(n)
    piv[0] = di[0]
    c[0] = up[0] / di[0]
    d[0] = rhs[0] / di[0]
    for i in range(1, n):
        m = di[i] - lo[i] * c[i - 1]
        piv[i] = m
        c[i] = up[i] / m
        d[i] = (rhs[i] - lo[i] * d[i - 1]) / m
    y = np.zeros(n)
    y[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        y[i] = d[i] - c[i] * y[i + 1]
    return y, piv


def solve_fd(k, q, f, a, b, n, left, right):
    """Решает -(k u')' + q u = f на [a, b], n интервалов.

    left/right: ('D', mu) - u = mu;  ('R', alpha, mu) - k u' (знак внешней нормали) + alpha u = mu,
    аппроксимация O(h^2) (через полуячейку).
    Возвращает x, y, ведущие элементы, запас диагонального преобладания.
    """
    x = np.linspace(a, b, n + 1)
    h = (b - a) / n
    ak = k(x[1:] - 0.5 * h)          # a_i = k(x_i - h/2), i = 1..n
    qq = q(x)
    ff = f(x)
    lo = np.zeros(n + 1)
    di = np.zeros(n + 1)
    up = np.zeros(n + 1)
    rhs = np.zeros(n + 1)
    for i in range(1, n):
        lo[i] = -ak[i - 1] / h**2
        up[i] = -ak[i] / h**2
        di[i] = (ak[i - 1] + ak[i]) / h**2 + qq[i]
        rhs[i] = ff[i]
    if left[0] == 'D':
        di[0], rhs[0] = 1.0, left[1]
    else:
        _, alpha, mu = left
        di[0] = ak[0] / h + alpha + 0.5 * h * qq[0]
        up[0] = -ak[0] / h
        rhs[0] = mu + 0.5 * h * ff[0]
    if right[0] == 'D':
        di[n], rhs[n] = 1.0, right[1]
    else:
        _, alpha, mu = right
        lo[n] = -ak[n - 1] / h
        di[n] = ak[n - 1] / h + alpha + 0.5 * h * qq[n]
        rhs[n] = mu + 0.5 * h * ff[n]
    y, piv = thomas(lo, di, up, rhs)
    dom = np.min(np.abs(di[1:n]) - np.abs(lo[1:n]) - np.abs(up[1:n])) if n > 1 else np.nan
    return x, y, piv[1:n], dom
