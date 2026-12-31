"""QUORUM core: stop-balanced range-budgeted audits and two one-sided e-processes."""
import numpy as np
from numba import njit

GRID = np.array([0.04, 0.08, 0.14, 0.22, 0.32, 0.45, 0.62, 0.85])

@njit(cache=True)
def audit_probs(h, r, L, u, eps):
    """floors that keep the stop score in [-L, 1+u]; spare mass follows r (expected |residual|)"""
    m = h.size; hb = h.mean(); p = np.empty(m); s = 0.0
    for i in range(m):
        lo = h[i] / (m * (hb + L)); hi = (1 - h[i]) / (m * (1 + u - hb))
        p[i] = max(lo, hi); s += p[i]
    spare = 1.0 - s
    rs = 0.0
    for i in range(m): rs += r[i]
    for i in range(m):
        p[i] += spare * ((1 - eps) * r[i] / rs + eps / m)
    return p

@njit(cache=True)
def run(Y, G, tau, alpha, m, k, seed, v_max, adapt_range, resid_audit, recal, use_model, mixture, L0, kappa0, grid, trace):
    """Y,G: (J, m) true and predicted severity in random stop order.
    returns decision (1 treat,-1 no,0 undecided), stops, masks, zbar, and optional trace"""
    np.random.seed(seed)
    J = Y.shape[0]; K = grid.size
    lT = np.zeros(K); lN = np.zeros(K)
    # running sums for recalibration (ridge toward identity) and moments
    Sw = kappa0; Sg = kappa0 * 0.2; Sgg = kappa0 * (0.2**2 + 0.03); Sy = Sg; Sgy = Sgg
    n = 0; zs = 0.0; zz = 0.0; hh = 0.16 * 3; hn = 3.0
    masks = 0; h = np.empty(m); r = np.empty(m)
    dec = 0; stop = J; pmT = 0.0; pmN = 0.0; logT = 0.0; logN = 0.0
    for j in range(J):
        # ---- predictable quantities (use only stops < j)
        a = 0.0; b = 1.0
        if recal:
            mg = Sg / Sw; my = Sy / Sw
            b = (Sgy / Sw - mg * my) / (Sgg / Sw - mg * mg)
            b = min(3.0, max(0.0, b)); a = my - b * mg
        mu = (zs + 2 * tau) / (n + 2.0)
        var = (zz + 2 * (0.02 + tau * tau)) / (n + 2.0) - mu * mu
        var = max(var, 1e-3)
        v = min(0.25, max(0.03, v_max * hh / hn)) if adapt_range else 0.25
        L = L0; u = v / L0
        if adapt_range:
            best = -1e9
            for c in range(13):
                Lc = 0.02 * 2.0 ** (0.6 * c); uc = v / Lc
                if mu >= tau: cap = 0.8 / (tau + Lc); d = mu - tau
                else: cap = 0.8 / (1 + uc - tau); d = tau - mu
                d = max(d, 0.03)
                vv = var
                e = min(cap, d / (vv + d * d)); gr = e * d - 0.5 * e * e * (vv + d * d)
                # keep the opposite side alive
                oc = (0.8 / (1 + uc - tau)) if mu >= tau else (0.8 / (tau + Lc))
                gr += 0.1 * min(oc, d / (vv + d * d)) * d
                if gr > best: best = gr; L = Lc; u = uc
        # ---- photographs of the stop
        for i in range(m):
            g = G[j, i] if use_model else 0.0
            h[i] = min(1.0, max(0.0, a + b * g)) if use_model else 0.0
            r[i] = 0.03 + (h[i] * (1 - h[i])) ** 0.5 if resid_audit else 1.0
        hb = h.mean(); hh += hb * (1 - hb); hn += 1
        if hb * (1 - hb) > u * L:       # shrink predictions until the range budget is feasible
            t = 0.5 * (1 - np.sqrt(max(0.0, 1 - 4 * u * L)))
            s = t / hb
            for i in range(m): h[i] *= s
            hb = h.mean()
        p = audit_probs(h, r, L, u, 0.2)
        z = 0.0
        for q in range(k):
            x = np.random.random(); c = 0.0; i = m - 1
            for ii in range(m):
                c += p[ii]
                if x < c: i = ii; break
            z += hb + (Y[j, i] - h[i]) / (m * p[i])
            g = G[j, i]; y = Y[j, i]
            Sw += 1; Sg += g; Sgg += g * g; Sy += y; Sgy += g * y
        z /= k; masks += k
        cT = 1.0 / (tau + L); cN = 1.0 / (1 + u - tau)
        # ---- wealth
        if mixture:
            for c in range(K):
                lT[c] += np.log1p(grid[c] * cT * (z - tau)); lN[c] += np.log1p(-grid[c] * cN * (z - tau))
            mx = lT.max(); logT = mx + np.log(np.exp(lT - mx).mean())
            mx = lN.max(); logN = mx + np.log(np.exp(lN - mx).mean())
        else:
            d = mu - tau; e = d / (var + d * d)
            eT = min(0.8 * cT, max(0.0, e)); eN = min(0.8 * cN, max(0.0, -e))
            logT += np.log1p(eT * (z - tau)); logN += np.log1p(-eN * (z - tau))
        n += 1; zs += z; zz += z * z
        if trace.shape[0] > j: trace[j, 0] = logT; trace[j, 1] = logN; trace[j, 2] = z; trace[j, 3] = L; trace[j, 4] = u; trace[j, 5] = b
        if dec == 0:
            if logT >= np.log(1 / alpha): dec = 1; stop = j + 1
            elif logN >= np.log(1 / alpha): dec = -1; stop = j + 1
            if dec != 0 and trace.shape[0] == 0: break
    return dec, stop, stop * k, zs / n
