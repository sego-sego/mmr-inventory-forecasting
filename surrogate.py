"""Surrogate (synthetic) model of the medical-supply assortment of a multidisciplinary hospital.

Generates monthly demand for N = 500 items over T = 72 months, linked to an external
driver (monthly surgical / hospitalisation volume of five departments), together with
unit prices, VEN criticality, cost parameters and ABC/XYZ/SBC segmentation.
All random draws come from one numpy Generator; the same Generator is returned so that
downstream steps (ESN weights, subsampling) continue the same reproducible stream.
"""
import numpy as np


def generate(seed=2026):
    rng = np.random.default_rng(seed)
    T, TR = 72, 48                  # months; training window
    TE = T - TR
    t = np.arange(T)

    # ---------------- departments & external driver (surgical/hospitalisation volume) ----------------
    NDEP = 5
    dep_base = rng.uniform(150, 450, NDEP)
    season = 1 + 0.12 * np.sin(2 * np.pi * (t % 12) / 12 - 1.0) - 0.15 * ((t % 12) == 0)   # January dip
    shock = np.ones(T); shock[14:18] = [0.55, 0.65, 0.8, 0.9]          # temporary disruption
    trend = 1 + 0.004 * t
    D = np.array([b * season * shock * trend * rng.lognormal(0, 0.05, T) for b in dep_base])  # NDEP x T
    Dn = D / D[:, :TR].mean(1, keepdims=True)

    # ---------------- nomenclature ----------------
    groups = ([('implant', 40), ('onco', 80), ('drug', 180), ('cons', 200)])
    items = []
    for g, n in groups:
        for _ in range(n):
            items.append(g)
    N = len(items)
    grp = np.array(items)
    dep = rng.integers(0, NDEP, N)
    price = np.where(grp == 'implant', rng.lognormal(np.log(120000), 0.5, N),
            np.where(grp == 'onco', rng.lognormal(np.log(40000), 0.7, N),
            np.where(grp == 'drug', rng.lognormal(np.log(800), 1.0, N), rng.lognormal(np.log(300), 1.0, N))))
    driver_link = np.where(grp == 'drug', rng.random(N) < 0.3, True)   # most drugs weakly linked

    Y = np.zeros((N, T), dtype=int)
    kind = np.empty(N, dtype=object)
    for i in range(N):
        x = Dn[dep[i]] if driver_link[i] else season * trend
        g = grp[i]
        if g == 'implant':
            p = rng.uniform(0.08, 0.45)
            pr = np.clip(p * x ** 1.5, 0, 0.95)
            occ = rng.random(T) < pr
            size = 1 + (rng.random(T) < 0.12)
            Y[i] = occ * size; kind[i] = 'implant'
        elif g == 'onco':
            p = rng.uniform(0.15, 0.7); m = rng.uniform(1.5, 8)
            pr = np.clip(p * x, 0, 0.98)
            occ = rng.random(T) < pr
            size = 1 + rng.negative_binomial(2, 2 / (2 + m - 1), T)
            Y[i] = occ * size; kind[i] = 'intermittent'
        else:
            if g == 'drug':
                mu0 = rng.lognormal(np.log(25), 1.0)
            else:
                mu0 = rng.lognormal(np.log(60), 1.0)
            r = rng.choice([30, 6, 1.5], p=[0.45, 0.35, 0.20])         # dispersion
            if rng.random() < 0.18:                                     # sparse consumables / rare drugs
                p = rng.uniform(0.2, 0.6); m = rng.uniform(2, 20)
                occ = rng.random(T) < np.clip(p * x, 0, 0.98)
                Y[i] = occ * (1 + rng.negative_binomial(1.5, 1.5 / (1.5 + m - 1), T)); kind[i] = 'intermittent'
            else:
                mu = mu0 * x
                Y[i] = rng.negative_binomial(r, r / (r + mu)); kind[i] = 'regular'

    # criticality V/E/N
    crit = np.empty(N, dtype=object)
    for i in range(N):
        g = grp[i]
        pv = {'implant': [0.85, 0.15, 0.0], 'onco': [0.75, 0.25, 0.0], 'drug': [0.25, 0.45, 0.30], 'cons': [0.15, 0.45, 0.40]}[g]
        crit[i] = rng.choice(['V', 'E', 'N'], p=pv)

    # costs (rubles per unit): holding per month incl. capital (25%/yr) and storage; expiry risk for drugs
    expiry = np.where(np.isin(grp, ['onco', 'drug']), 0.03, 0.0)
    h = price * (0.25 / 12 + 0.005 + expiry)
    kappa = {'V': 2.0, 'E': 0.6, 'N': 0.2}
    KAPPA_SENS = {'low': {'V': 1.0, 'E': 0.3, 'N': 0.1}, 'base': kappa, 'high': {'V': 4.0, 'E': 1.2, 'N': 0.4}}
    def shortage_cost(kp):
        return price * np.array([kp[c] for c in crit])
    s = shortage_cost(kappa)
    tau = s / (s + h)

    # ---------------- segmentation on training data ----------------
    ytr = Y[:, :TR]
    val = ytr.sum(1) / 4 * price           # annual consumption value
    order = np.argsort(-val); cum = np.cumsum(val[order]) / val.sum()
    abc = np.empty(N, dtype=object)
    abc[order] = np.where(cum <= 0.80, 'A', np.where(cum <= 0.95, 'B', 'C'))
    mean_tr = ytr.mean(1); cv = ytr.std(1) / np.maximum(mean_tr, 1e-9)
    xyz = np.where(cv <= 0.25, 'X', np.where(cv <= 0.5, 'Y', 'Z'))
    nz = [np.flatnonzero(ytr[i]) for i in range(N)]
    adi = np.array([TR / max(len(z), 1) for z in nz])
    cv2 = np.array([(ytr[i][z].std() / ytr[i][z].mean()) ** 2 if len(z) > 1 else 0 for i, z in enumerate(nz)])
    sbc = np.where(adi <= 1.32, np.where(cv2 <= 0.49, 'smooth', 'erratic'), np.where(cv2 <= 0.49, 'intermittent', 'lumpy'))

    loc = locals()
    return {k: loc[k] for k in NAMES}


NAMES = ['rng', 'T', 'TR', 'TE', 't', 'NDEP', 'dep_base', 'season', 'shock', 'trend', 'D', 'Dn', 'groups', 'N', 'grp', 'dep', 'price', 'driver_link', 'Y', 'kind', 'crit', 'expiry', 'h', 'kappa', 'KAPPA_SENS', 'shortage_cost', 's', 'tau', 'ytr', 'val', 'abc', 'xyz', 'adi', 'cv2', 'sbc']
