"""Quick checks of the three properties the paper relies on. Runs in under a minute without any data."""
import numpy as np
from core import audit_probs, run, GRID

rng = np.random.default_rng(0)

def test_range_and_unbiasedness(n=2000):
    worst = 0.0
    for _ in range(n):
        m = int(rng.integers(2, 15)); h = rng.beta(.5, 1.5, m); y = rng.beta(.5, 1.5, m); hb = h.mean()
        L = float(rng.uniform(.02, 1)); U = hb * (1 - hb) / L * 1.0001 + 1e-9
        p = audit_probs(h, .03 + np.sqrt(h * (1 - h)), L, U, .2)
        assert abs(p.sum() - 1) < 1e-9 and p.min() >= 0
        z0, z1 = hb - h / (m * p), hb + (1 - h) / (m * p)          # masks all healthy / all diseased
        assert z0.min() >= -L - 1e-9 and z1.max() <= 1 + U + 1e-9
        worst = max(worst, abs((p * (hb + (y - h) / (m * p))).sum() - y.mean()))
    assert worst < 1e-9
    print('range and unbiasedness: ok')

def test_error_control(R=4000, J=200, m=10, tau=.2):
    """synthetic fields exactly at the threshold, predictions unrelated to the truth"""
    T = np.zeros((0, 6)); d = np.zeros(R)
    for r in range(R):
        s = rng.beta(.5, 2., (J, 1)); Y = np.clip(s + 0 * rng.random((J, m)), 0, 1); G = rng.random((J, m))
        d[r] = run(Y, G, tau, .05, m, 1, r, 2., True, True, True, True, False, .5, 10., GRID, T)[0]
    print('wrong spray %.4f, missed spray %.4f (level 0.05)' % ((d == 1).mean(), (d == -1).mean()))
    assert (d == 1).mean() <= .06 and (d == -1).mean() <= .06

if __name__ == '__main__':
    test_range_and_unbiasedness(); test_error_control()
