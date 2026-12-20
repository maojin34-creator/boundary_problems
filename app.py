"""Интерфейс к лабе 5: вводим величины с установки -> считаем уравнение и решаем лучшим методом.

Запуск:  python app.py
Вкладка «Ребро»: T'' - (hP/kA)(T - T_inf) = 0, T(0)=T_b, T'(L)=0.
Вкладка «Бессель»: x^2 u'' + x u' + (x^2 - nu^2) u = 0, u(a)=1, u(b)=0.
"""
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from lab5 import fin_solve, fit_beta2, bessel_fd, bessel_exact, convergence
from lab5.fin import m2_from_setup
from lab5.convergence import refine


class Form(ttk.Frame):
    """Столбик полей ввода: fields = [(ключ, подпись, значение по умолчанию), ...]."""
    def __init__(self, master, fields):
        super().__init__(master)
        self.vars = {}
        for r, (key, label, default) in enumerate(fields):
            ttk.Label(self, text=label).grid(row=r, column=0, sticky='w', pady=2)
            v = tk.StringVar(value=str(default))
            ttk.Entry(self, textvariable=v, width=14).grid(row=r, column=1, padx=6)
            self.vars[key] = v

    def get(self, key):
        return float(self.vars[key].get().replace(',', '.'))


class Tab(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.left = ttk.Frame(self)
        self.left.pack(side='left', fill='y', padx=8, pady=8)
        self.fig = Figure(figsize=(6.4, 4.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side='right', fill='both', expand=True)
        self.out = tk.Text(self.left, width=44, height=14, state='disabled')

    def show(self, text):
        self.out.config(state='normal')
        self.out.delete('1.0', 'end')
        self.out.insert('end', text)
        self.out.config(state='disabled')

    def safe(self, fn):
        try:
            fn()
        except Exception as e:                      # ошибки ввода показываем окном
            messagebox.showerror('Ошибка', str(e))


class FinTab(Tab):
    def __init__(self, master):
        super().__init__(master)
        ttk.Label(self.left, text='Данные установки', font=('', 11, 'bold')).pack(anchor='w')
        self.mode = tk.StringVar(value='setup')
        ttk.Radiobutton(self.left, text='h, P, k, A', variable=self.mode, value='setup').pack(anchor='w')
        ttk.Radiobutton(self.left, text='задать hP/kA сразу', variable=self.mode, value='m2').pack(anchor='w')
        self.form = Form(self.left, [
            ('h', 'h, Вт/(м²·К)', 25), ('P', 'P, м', 0.04), ('k', 'k, Вт/(м·К)', 200),
            ('A', 'A, м²', 1e-4), ('m2', 'hP/kA, 1/м²', 22), ('L', 'L, м', 0.1),
            ('Tb', 'T_b, К', 420), ('Tinf', 'T_inf, К', 290), ('tol', 'точность, К', 1e-6)])
        self.form.pack(anchor='w', pady=4)
        ttk.Label(self.left, text='Измеренные точки «x, T» (по строке; по желанию):').pack(anchor='w')
        self.pts = tk.Text(self.left, width=30, height=5)
        self.pts.pack(anchor='w')
        ttk.Button(self.left, text='Посчитать', command=lambda: self.safe(self.run)).pack(pady=6, anchor='w')
        self.out.pack(anchor='w')

    def run(self):
        f = self.form
        L, Tb, Tinf, tol = f.get('L'), f.get('Tb'), f.get('Tinf'), f.get('tol')
        kA = None
        if self.mode.get() == 'setup':
            kA = f.get('k') * f.get('A')
            m2 = m2_from_setup(f.get('h'), f.get('P'), f.get('k'), f.get('A'))
        else:
            m2 = f.get('m2')
        if L <= 0 or m2 <= 0 or Tb == Tinf:
            raise ValueError('Нужно L>0, hP/kA>0 и T_b ≠ T_inf')
        pts = []
        for line in self.pts.get('1.0', 'end').splitlines():
            line = line.replace(',', ' ').replace(';', ' ').split()
            if len(line) == 2:
                pts.append((float(line[0]), float(line[1])))
        info = ''
        if len(pts) >= 2:
            xs, Ts = zip(*pts)
            m2_fit, rms = fit_beta2(xs, Ts, L, Tb, Tinf, m2)
            info = f'Подбор по точкам: hP/kA = {m2_fit:.4g} 1/м² (RMS {rms:.3g} К)\n'
            m2 = m2_fit
        r = fin_solve(m2, L, Tb, Tinf, kA, tol)
        ax = self.ax
        ax.clear()
        ax.plot(r.x * 100, r.T, label=f'схема O(h²), n={r.n}')
        ax.plot(r.x * 100, r.T_exact, '--', label='аналитика')
        if pts:
            ax.plot([p[0] * 100 for p in pts], [p[1] for p in pts], 'ko', label='измерения')
        ax.set_xlabel('x, см'); ax.set_ylabel('T, К'); ax.grid(alpha=.3); ax.legend()
        self.canvas.draw()
        Q = f'{r.Q:.4g} Вт' if np.isfinite(r.Q) else '— (нужны k, A)'
        self.show(info +
                  f'hP/kA = {r.m2:.4g} 1/м²,  β² = {r.m2 * r.L**2:.4g}\n'
                  f'Метод: схема O(h²) + прогонка,\nсгущение по Рунге + Ричардсон\n'
                  f'n = {r.n},  оценка погрешности {r.est:.2e} К\n'
                  f'Факт. погрешность {r.err_true:.2e} К\n'
                  f'T(L) = {r.T_tip:.4f} К\n'
                  f'Поток через основание Q = {Q}\n'
                  f'КПД ребра = {r.efficiency:.4f}')


class BesselTab(Tab):
    def __init__(self, master):
        super().__init__(master)
        ttk.Label(self.left, text='x²u″ + xu′ + (x² − ν²)u = 0', font=('', 11, 'bold')).pack(anchor='w')
        self.form = Form(self.left, [('nu', 'ν', 1), ('a', 'a  (u(a)=1)', 1), ('b', 'b  (u(b)=0)', 10),
                                     ('tol', 'точность', 1e-6)])
        self.form.pack(anchor='w', pady=4)
        ttk.Button(self.left, text='Посчитать', command=lambda: self.safe(self.run)).pack(pady=6, anchor='w')
        self.out.pack(anchor='w')

    def run(self):
        nu, a, b, tol = (self.form.get(k) for k in ('nu', 'a', 'b', 'tol'))
        if not 0 < a < b:
            raise ValueError('Нужно 0 < a < b (при a=0 задача некорректна)')
        r = refine(lambda n: bessel_fd(nu, a, b, n), tol=tol)
        ex = bessel_exact(nu, a, b, r['x'])
        err = np.max(np.abs(r['y'] - ex))
        rows = convergence(lambda n: bessel_fd(nu, a, b, n), lambda x: bessel_exact(nu, a, b, x),
                           [20, 40, 80, 160])
        self.ax.clear()
        self.ax.plot(r['x'], r['y'], label=f'схема, n={r["n"]}')
        self.ax.plot(r['x'], ex, '--', label='J, Y (scipy)')
        self.ax.set_xlabel('x'); self.ax.set_ylabel('u'); self.ax.grid(alpha=.3); self.ax.legend()
        self.canvas.draw()
        self.show(f'n = {r["n"]}, оценка по Рунге {r["est"]:.2e}\nфакт. погрешность {err:.2e}\n'
                  f'порядок сходимости p ≈ {rows[-1][2]:.2f}')


def main():
    root = tk.Tk()
    root.title('Лаб. 5 — краевые задачи для ОДУ')
    nb = ttk.Notebook(root)
    nb.add(FinTab(nb), text='Ребро (пластина)')
    nb.add(BesselTab(nb), text='Бессель')
    nb.pack(fill='both', expand=True)
    root.mainloop()


if __name__ == '__main__':
    main()
