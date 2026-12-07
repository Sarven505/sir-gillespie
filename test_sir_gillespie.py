import numpy as np
import pytest

import sir_gillespie as sg


def test_population_conserved():
    # S + I + R всегда равно n
    rng = np.random.default_rng(0)
    ts, s, i, r, _ = sg.sir_gillespie(200, 0.5, 0.2, 3, 50, rng)
    assert np.all(s + i + r == 200)
    assert np.all(np.diff(ts) > 0)


def test_monotonic():
    # S не растёт, R не убывает
    rng = np.random.default_rng(1)
    _, s, i, r, _ = sg.sir_gillespie(200, 0.5, 0.2, 3, 50, rng)
    assert np.all(np.diff(s) <= 0)
    assert np.all(np.diff(r) >= 0)
    assert i.min() >= 0


def test_ode_conserves_sum():
    t, s, i, r = sg.sir_ode(1000, 0.5, 0.2, 10, 40, 400)
    assert np.allclose(s + i + r, 1000)


def test_rk4_order():
    # при уменьшении шага вдвое ошибка должна падать примерно в 16 раз
    ref = sg.sir_ode(100, 0.5, 0.2, 5, 10, 1600)[2][-1]
    e1 = abs(sg.sir_ode(100, 0.5, 0.2, 5, 10, 20)[2][-1] - ref)
    e2 = abs(sg.sir_ode(100, 0.5, 0.2, 5, 10, 40)[2][-1] - ref)
    assert 8 < e1 / e2 < 32


def test_final_size_formula():
    # конечный размер по ОДУ совпадает с решением уравнения для доли переболевших
    n = 100000
    r_end = sg.sir_ode(n, 0.5, 0.2, 1, 200, 4000)[3][-1] / n
    assert r_end == pytest.approx(sg.final_fraction(2.5), abs=1e-3)
    assert sg.final_fraction(0.9) == 0.0


def test_monte_carlo_close_to_ode():
    # среднее конечное число переболевших близко к ОДУ
    rng = np.random.default_rng(2)
    n = 500
    res = [sg.sir_gillespie(n, 0.5, 0.2, 5, 200, rng)[3][-1] for _ in range(150)]
    res = np.array([x for x in res if x > 0.2 * n])
    expected = n * sg.final_fraction(2.5)
    assert abs(res.mean() - expected) < 0.03 * n


def test_no_infection_when_alpha_tiny():
    # без заражений число больных только убывает
    rng = np.random.default_rng(3)
    _, s, i, r, events = sg.sir_gillespie(100, 1e-9, 1.0, 5, 100, rng)
    assert set(events) == {1}
    assert r[-1] == 5


@pytest.mark.parametrize("args", [["--n", "1"], ["--alpha", "-1"], ["--i0", "0"], ["--tmax", "0"], ["--runs", "1"]])
def test_bad_args(args):
    with pytest.raises(SystemExit):
        sg.main(args)
