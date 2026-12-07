"""Стохастическая модель эпидемии SIR, алгоритм Гиллеспи, сравнение с ОДУ."""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sir_gillespie(n, alpha, beta, i0, t_max, rng):
    """Одна реализация. Возвращает времена, S, I, R и список событий (0 - заражение, 1 - выздоровление)."""
    t, s, i, r = 0.0, n - i0, i0, 0
    ts, ss, ii, rr, events = [t], [s], [i], [r], []
    while t < t_max and i > 0:
        w1 = alpha * s * i / n      # интенсивность заражения
        w2 = beta * i               # интенсивность выздоровления
        w = w1 + w2
        t += rng.exponential(1.0 / w)   # время до следующего события
        if rng.random() < w1 / w:
            s -= 1
            i += 1
            events.append(0)
        else:
            i -= 1
            r += 1
            events.append(1)
        ts.append(t)
        ss.append(s)
        ii.append(i)
        rr.append(r)
    return np.array(ts), np.array(ss), np.array(ii), np.array(rr), events


def on_grid(ts, values, grid):
    """Ступенчатая функция состояния на общей сетке времени."""
    idx = np.searchsorted(ts, grid, side="right") - 1
    return values[idx]


def sir_ode(n, alpha, beta, i0, t_max, steps):
    """Детерминированная модель SIR, метод Рунге-Кутты 4 порядка."""
    def f(y):
        s, i, r = y
        inf = alpha * s * i / n
        return np.array([-inf, inf - beta * i, beta * i])

    h = t_max / steps
    y = np.array([n - i0, i0, 0.0], dtype=float)
    out = [y.copy()]
    for _ in range(steps):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y.copy())
    out = np.array(out)
    return np.linspace(0, t_max, steps + 1), out[:, 0], out[:, 1], out[:, 2]


def final_fraction(r0):
    """Доля переболевших при R0 > 1: решение r = 1 - exp(-R0 r) методом простой итерации."""
    if r0 <= 1:
        return 0.0
    r = 0.5
    for _ in range(200):
        r = 1 - np.exp(-r0 * r)
    return r


def run_many(n, alpha, beta, i0, t_max, runs, grid, rng):
    """Много реализаций: массивы S, I, R на общей сетке и конечные размеры эпидемии."""
    S = np.zeros((runs, len(grid)))
    I = np.zeros_like(S)
    R = np.zeros_like(S)
    for k in range(runs):
        ts, s, i, r, _ = sir_gillespie(n, alpha, beta, i0, t_max, rng)
        S[k] = on_grid(ts, s, grid)
        I[k] = on_grid(ts, i, grid)
        R[k] = on_grid(ts, r, grid)
    return S, I, R


def make_gif(n, alpha, beta, i0, t_max, seed, path, frames=70):
    """Анимация: поле из n точек и кривые внизу. Берём реализацию, где эпидемия пошла."""
    from matplotlib.animation import PillowWriter
    rng = np.random.default_rng(seed)
    for _ in range(200):
        ts, s, i, r, events = sir_gillespie(n, alpha, beta, i0, t_max, rng)
        if r[-1] + i[-1] > 0.3 * n:
            break
    # у каждого человека своя клетка, порядок состояний восстанавливаем по событиям
    side = int(np.ceil(np.sqrt(n)))
    xs = np.arange(n) % side
    ys = np.arange(n) // side
    state = np.zeros(n, dtype=int)
    order = list(rng.permutation(n))
    infected = [order.pop() for _ in range(i0)]
    healthy = order
    for p in infected:
        state[p] = 1
    t_end = ts[-1]
    grid = np.linspace(0, t_end, frames)
    snapshots = []
    pos = 0
    for tt in grid:
        while pos < len(events) and ts[pos + 1] <= tt:
            if events[pos] == 0:
                p = healthy.pop()
                state[p] = 1
                infected.append(p)
            else:
                k = rng.integers(len(infected))
                infected[k], infected[-1] = infected[-1], infected[k]
                state[infected.pop()] = 2
            pos += 1
        snapshots.append(state.copy())
    cs = on_grid(ts, s, grid)
    ci = on_grid(ts, i, grid)
    cr = on_grid(ts, r, grid)
    ode_t, _, ode_i, _ = sir_ode(n, alpha, beta, i0, t_end, 400)
    colors = np.array(["#3b7dd8", "#d93b3b", "#8a8a8a"])
    fig = plt.figure(figsize=(5, 6))
    ax1 = fig.add_axes([0.05, 0.40, 0.9, 0.52])
    ax2 = fig.add_axes([0.13, 0.08, 0.82, 0.25])
    ax1.set_xlim(-1, side)
    ax1.set_ylim(-1, side)
    ax1.axis("off")
    sc = ax1.scatter(xs, ys, s=18, c=colors[snapshots[0]])
    title = ax1.set_title("", fontsize=10)
    ax2.set_xlim(0, t_end)
    ax2.set_ylim(0, n)
    ax2.set_xlabel("время")
    ax2.set_ylabel("человек")
    ax2.plot(ode_t, ode_i, "k--", lw=1, label="I (ОДУ)")
    ls, = ax2.plot([], [], color="#3b7dd8", label="S")
    li, = ax2.plot([], [], color="#d93b3b", label="I")
    lr, = ax2.plot([], [], color="#8a8a8a", label="R")
    ax2.legend(loc="center right", fontsize=7)
    writer = PillowWriter(fps=10)
    with writer.saving(fig, path, 70):
        for k in range(frames):
            sc.set_color(colors[snapshots[k]])
            title.set_text(f"t = {grid[k]:.1f}    S = {cs[k]}   I = {ci[k]}   R = {cr[k]}")
            ls.set_data(grid[:k + 1], cs[:k + 1])
            li.set_data(grid[:k + 1], ci[:k + 1])
            lr.set_data(grid[:k + 1], cr[:k + 1])
            writer.grab_frame()
    plt.close(fig)


def parse_args(argv):
    p = argparse.ArgumentParser(description="Модель эпидемии SIR: метод Монте-Карло (алгоритм Гиллеспи) и сравнение с ОДУ")
    p.add_argument("--n", type=int, default=500, help="размер популяции (по умолчанию 500)")
    p.add_argument("--alpha", type=float, default=0.5, help="коэффициент заражения (по умолчанию 0.5)")
    p.add_argument("--beta", type=float, default=0.2, help="коэффициент выздоровления (по умолчанию 0.2)")
    p.add_argument("--i0", type=int, default=5, help="начальное число больных (по умолчанию 5)")
    p.add_argument("--tmax", type=float, default=60.0, help="время моделирования (по умолчанию 60)")
    p.add_argument("--runs", type=int, default=300, help="число реализаций для усреднения (по умолчанию 300)")
    p.add_argument("--seed", type=int, default=1, help="начальное значение генератора (по умолчанию 1)")
    p.add_argument("--out", default="results", help="папка для графиков (по умолчанию results)")
    p.add_argument("--gif", action="store_true", help="создать анимацию images/animation.gif")
    a = p.parse_args(argv)
    if a.n < 2:
        p.error("n должно быть не меньше 2")
    if a.alpha <= 0 or a.beta <= 0:
        p.error("alpha и beta должны быть положительными")
    if not 1 <= a.i0 < a.n:
        p.error("i0 должно быть от 1 до n-1")
    if a.tmax <= 0:
        p.error("tmax должно быть положительным")
    if a.runs < 2:
        p.error("runs должно быть не меньше 2")
    return a


def main(argv=None):
    a = parse_args(argv)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    r0 = a.alpha / a.beta
    grid = np.linspace(0, a.tmax, 301)
    ode_t, ode_s, ode_i, ode_r = sir_ode(a.n, a.alpha, a.beta, a.i0, a.tmax, 3000)
    ode_s, ode_i, ode_r = ode_s[::10], ode_i[::10], ode_r[::10]

    S, I, R = run_many(a.n, a.alpha, a.beta, a.i0, a.tmax, a.runs, grid, rng)
    final = R[:, -1]
    big = final > 0.2 * a.n           # эпидемия пошла, а не заглохла сразу
    print(f"R0 = alpha/beta = {r0:.2f}")
    print(f"Реализаций: {a.runs}, из них с развитой эпидемией: {big.sum()} ({100 * big.mean():.1f} %)")
    if big.any():
        print(f"Среднее число переболевших (развитая эпидемия): {final[big].mean():.1f} из {a.n}")
        print(f"Пик числа больных: Монте-Карло {I[big].max(axis=1).mean():.1f}, ОДУ {ode_i.max():.1f}")
    print(f"Число переболевших по ОДУ: {ode_r[-1]:.1f}; по формуле r = 1 - exp(-R0 r): {a.n * final_fraction(r0):.1f}")

    # 1. одна реализация и ОДУ
    ts, s, i, r, _ = sir_gillespie(a.n, a.alpha, a.beta, a.i0, a.tmax, np.random.default_rng(a.seed + 1))
    plt.figure(figsize=(7, 4))
    plt.step(ts, s, where="post", label="S")
    plt.step(ts, i, where="post", label="I")
    plt.step(ts, r, where="post", label="R")
    plt.plot(grid, ode_i, "k--", lw=1, label="I (ОДУ)")
    plt.xlabel("время")
    plt.ylabel("человек")
    plt.title("Одна реализация алгоритма Гиллеспи")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "one_run.png"), dpi=130)
    plt.close()

    # 2. среднее по реализациям и ОДУ
    plt.figure(figsize=(7, 4))
    for name, M, ode, c in (("S", S, ode_s, "C0"), ("I", I, ode_i, "C1"), ("R", R, ode_r, "C2")):
        if big.any():
            m = M[big].mean(axis=0)
            sd = M[big].std(axis=0)
            plt.plot(grid, m, color=c, label=name + " (среднее по Монте-Карло)")
            plt.fill_between(grid, m - sd, m + sd, color=c, alpha=0.2)
        plt.plot(grid, ode, "--", color=c, lw=1)
    plt.xlabel("время")
    plt.ylabel("человек")
    plt.title("Среднее по реализациям (полоса: плюс-минус СКО), пунктир: ОДУ")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "mean_vs_ode.png"), dpi=130)
    plt.close()

    # 3. распределение конечного размера эпидемии
    plt.figure(figsize=(7, 4))
    plt.hist(final, bins=30, ec="k")
    plt.xlabel("число переболевших к концу")
    plt.ylabel("число реализаций")
    plt.title("Распределение итогового размера эпидемии")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "final_size.png"), dpi=130)
    plt.close()

    # 4. доля переболевших от R0 (развитая эпидемия) и формула
    r0_list = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0])
    means = []
    print("R0   Монте-Карло   формула")
    for x in r0_list:
        runs_r = 100
        res = []
        for _ in range(runs_r):
            res.append(sir_gillespie(a.n, x * a.beta, a.beta, a.i0, 200.0, rng)[3][-1])
        res = np.array(res)
        good = res > 0.2 * a.n
        m = res[good].mean() / a.n if good.any() else 0.0
        means.append(m)
        print(f"{x:.1f}  {m:.3f}         {final_fraction(x):.3f}")
    plt.figure(figsize=(7, 4))
    xx = np.linspace(1.0, 5.2, 100)
    plt.plot(xx, [final_fraction(x) for x in xx], "k-", label="формула")
    plt.plot(r0_list, means, "o", label="Монте-Карло")
    plt.xlabel("R0")
    plt.ylabel("доля переболевших")
    plt.title("Итоговый размер эпидемии в зависимости от R0")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "final_vs_r0.png"), dpi=130)
    plt.close()

    if a.gif:
        os.makedirs("images", exist_ok=True)
        make_gif(a.n, a.alpha, a.beta, a.i0, a.tmax, a.seed, os.path.join("images", "animation.gif"))
        print("Анимация: images/animation.gif")
    print("Графики в папке", a.out)


if __name__ == "__main__":
    main()
