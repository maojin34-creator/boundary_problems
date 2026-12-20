"""Разминка: уравнение Бесселя x^2 u'' + x u' + (x^2 - nu^2) u = 0."""
import numpy as np
from scipy.special import jv, yv
from .solver import solve_fd


def bessel_exact(nu, a, b, x):
    """Точное решение с u(a)=1, u(b)=0."""
    return (jv(nu, x) * yv(nu, b) - yv(nu, x) * jv(nu, b)) / (
        jv(nu, a) * yv(nu, b) - yv(nu, a) * jv(nu, b))


def bessel_fd(nu, a, b, n):
    """Дивергентная форма: k=x, q=nu^2/x - x, f=0."""
    return solve_fd(lambda x: x, lambda x: nu**2 / x - x, lambda x: np.zeros_like(x),
                    a, b, n, ('D', 1.0), ('D', 0.0))
