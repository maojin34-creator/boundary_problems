"""Лабораторная 5: краевые задачи для ОДУ (метод конечных разностей, прогонка)."""
from .solver import thomas, solve_fd
from .fin import fin_solve, fin_exact, FinResult, fit_beta2
from .bessel import bessel_fd, bessel_exact
from .convergence import convergence, refine
