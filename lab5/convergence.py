"""Сгущение сетки: порядок сходимости, оценка по Рунге, экстраполяция Ричардсона."""
import numpy as np


def convergence(solve, exact, ns):
    """solve(n)->(x,y,...), exact(x)->точное. Возвращает список (n, err, p, runge)."""
    rows, prev_err, prev_y = [], None, None
    for n in ns:
        x, y = solve(n)[:2]
        err = np.max(np.abs(y - exact(x)))
        p = np.log2(prev_err / err) if prev_err else np.nan
        runge = np.max(np.abs(y[::2] - prev_y)) / 3 if prev_y is not None else np.nan
        rows.append((n, err, p, runge))
        prev_err, prev_y = err, y
    return rows


def refine(solve, n0=10, tol=1e-8, nmax=20000):
    """Удваивает n, пока оценка Рунге max|y_2n - y_n|/3 не станет меньше tol.
    Останавливается также, когда оценка перестаёт убывать (упёрлись в ошибку округления)
    или n достигает nmax. Возвращает словарь: x, y (сетка 2n), x_c, y_rich (Ричардсон в узлах
    грубой сетки, порядок 4), n (число интервалов), est (оценка погрешности y)."""
    n = n0
    x, y = solve(n)[:2]
    prev_est = np.inf
    while True:
        x2, y2 = solve(2 * n)[:2]
        est = np.max(np.abs(y2[::2] - y)) / 3
        if est > prev_est:                   # округление начало расти - берём предыдущую сетку
            return dict(x=x, y=y, x_c=xp, y_rich=yp_rich, n=n, est=prev_est)
        if est < tol or 2 * n >= nmax:
            return dict(x=x2, y=y2, x_c=x, y_rich=(4 * y2[::2] - y) / 3, n=2 * n, est=est)
        xp, yp_rich, prev_est = x, (4 * y2[::2] - y) / 3, est
        n, x, y = 2 * n, x2, y2
