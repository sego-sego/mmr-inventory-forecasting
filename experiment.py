"""Computational experiment for the article
"An economic-mathematical model for selecting probabilistic forecasting methods and managing
inventories of medical supplies in a multidisciplinary medical center" (Business Informatics, draft).

Usage:   python experiment.py [results_dir]
Outputs: results/results.json (all numbers reported in the article), results/data.npz,
         results/mc.npy, data/*.csv (synthetic dataset in long format).
Runtime: about 5-6 minutes on a laptop CPU (the ESN quantile readout dominates).
"""
import json, sys, time, os
import numpy as np
from scipy import stats
from sklearn.linear_model import PoissonRegressor, QuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from surrogate import generate

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
os.makedirs(OUT, exist_ok=True)
G = generate(2026)
(rng, T, TR, TE, t, NDEP, dep_base, season, shock, trend, D, Dn, groups, N, grp, dep, price, driver_link, Y, kind,
 crit, expiry, h, kappa, KAPPA_SENS, shortage_cost, s, tau, ytr, val, abc, xyz, adi, cv2, sbc) = (G[k] for k in
    ['rng', 'T', 'TR', 'TE', 't', 'NDEP', 'dep_base', 'season', 'shock', 'trend', 'D', 'Dn', 'groups', 'N', 'grp', 'dep',
     'price', 'driver_link', 'Y', 'kind', 'crit', 'expiry', 'h', 'kappa', 'KAPPA_SENS', 'shortage_cost', 's', 'tau',
     'ytr', 'val', 'abc', 'xyz', 'adi', 'cv2', 'sbc'])

# ---------------- export synthetic dataset (long format) ----------------
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(DATA, exist_ok=True)
with open(os.path.join(DATA, 'items.csv'), 'w') as f:
    f.write('item_id,group,department,driver_linked,price_rub,ven,abc,xyz,sbc,holding_rub_month,shortage_rub,tau_star\n')
    for i in range(N):
        f.write(f'{i},{grp[i]},{dep[i]},{int(driver_link[i])},{price[i]:.2f},{crit[i]},{abc[i]},{xyz[i]},{sbc[i]},'
                f'{h[i]:.4f},{s[i]:.4f},{tau[i]:.6f}\n')
with open(os.path.join(DATA, 'demand.csv'), 'w') as f:
    f.write('item_id,month,demand,split\n')
    for i in range(N):
        for k in range(T):
            f.write(f'{i},{k + 1},{Y[i, k]},{"train" if k < TR else "test"}\n')
with open(os.path.join(DATA, 'driver.csv'), 'w') as f:
    f.write('department,month,volume,volume_normalised\n')
    for dd in range(NDEP):
        for k in range(T):
            f.write(f'{dd},{k + 1},{D[dd, k]:.3f},{Dn[dd, k]:.5f}\n')

# ---------------- forecasting methods ----------------
QG = np.round(np.r_[np.arange(0.05, 0.951, 0.05)], 3)          # grid for CRPS approximation
TAUS = np.unique(np.round(tau, 3))
QALL = np.unique(np.r_[QG, TAUS])

def nb_ppf(q, m, v):
    m = np.maximum(m, 1e-6); v = np.maximum(v, m * 1.0001)
    r = m * m / (v - m); p = r / (r + m)
    return stats.nbinom.ppf(q, r, p)

def recursive(y, kind, a=0.1, b=0.1):
    """one-step-ahead point forecasts for all t (index t uses data < t)."""
    n = len(y); f = np.full(n, np.nan)
    if kind == 'ses':
        l = y[:12].mean()
        for k in range(n):
            f[k] = l; l = l + a * (y[k] - l)
        return f
    nzv = y[:TR][y[:TR] > 0]
    z0 = nzv.mean() if len(nzv) else 1.0
    if kind in ('croston', 'sba'):
        z, p, q = z0, TR / max(len(nzv), 1), 1
        for k in range(n):
            f[k] = (z / p) * ((1 - a / 2) if kind == 'sba' else 1)
            if y[k] > 0:
                z += a * (y[k] - z); p += a * (q - p); q = 1
            else:
                q += 1
        return f
    if kind == 'tsb':
        z, pi = z0, (y[:TR] > 0).mean()
        for k in range(n):
            f[k] = pi * z
            if y[k] > 0:
                z += a * (y[k] - z); pi += b * (1 - pi)
            else:
                pi += b * (0 - pi)
        return f

def dist_from_point(y, f):
    """predictive NB around point forecast; variance from expanding window of past squared errors."""
    n = len(y); var = np.full(n, np.nan)
    e2 = (y - f) ** 2
    for k in range(TR, n):
        w = e2[12:k]
        var[k] = max(np.nanmean(w), f[k] * 1.0001 + 1e-6)
    return var

Q = {}      # method -> array N x TE x len(QALL)
P = {}      # point forecasts N x TE
idx = {q: j for j, q in enumerate(QALL)}
def store(name, qarr, point):
    Q[name] = qarr; P[name] = point

# Methods 1-2 (Table 4): static norm S = ceil(1.2 x 12-month mean); same mean with NB distribution and tau* quantile
for name in ['norm']:
    qa = np.zeros((N, TE, len(QALL))); pt = np.zeros((N, TE))
    for i in range(N):
        for k in range(TE):
            m = Y[i, TR + k - 12:TR + k].mean()
            pt[i, k] = m
            qa[i, k, :] = nb_ppf(QALL, m, max(Y[i, TR + k - 12:TR + k].var(), m * 1.0001))
    store(name, qa, pt)
NORM_S = np.ceil(1.2 * P['norm'])
store('normq', Q['norm'], P['norm'])

# Methods 3-6: SES, Croston, SBA, TSB with NB predictive distribution (variance from past errors)
for name in ['ses', 'croston', 'sba', 'tsb']:
    qa = np.zeros((N, TE, len(QALL))); pt = np.zeros((N, TE))
    for i in range(N):
        f = recursive(Y[i].astype(float), name)
        v = dist_from_point(Y[i].astype(float), f)
        pt[i] = f[TR:]
        for k in range(TE):
            qa[i, k, :] = nb_ppf(QALL, f[TR + k], v[TR + k])
    store(name, qa, pt)

# Method 7: count regression (Poisson GLM + NB dispersion) with driver and seasonality, per item
def xfeat(i):
    x = Dn[dep[i]]
    return np.c_[np.log(x), np.sin(2 * np.pi * t / 12), np.cos(2 * np.pi * t / 12)]
qa = np.zeros((N, TE, len(QALL))); pt = np.zeros((N, TE))
for i in range(N):
    X = xfeat(i)
    m = PoissonRegressor(alpha=1e-2, max_iter=300).fit(X[:TR], Y[i, :TR])
    mu = m.predict(X)
    res = Y[i, :TR] - mu[:TR]
    phi = max(np.mean(res ** 2 / np.maximum(mu[:TR], 1e-6)), 1.0001)
    pt[i] = mu[TR:]
    for k in range(TE):
        qa[i, k, :] = nb_ppf(QALL, mu[TR + k], phi * mu[TR + k])
store('glm', qa, pt)

# shared features for global ML models (scaled by item level)
scale = np.maximum(Y[:, :TR].mean(1), 0.05)
def feats(i, k):
    y = Y[i] / scale[i]
    lag = y[k - 12:k][::-1]
    return np.r_[lag, y[k - 3:k].mean(), (Y[i, k - 12:k] > 0).mean(), Dn[dep[i], k],
                 np.sin(2 * np.pi * k / 12), np.cos(2 * np.pi * k / 12), np.log(scale[i]), adi[i], cv2[i]]
rows_tr = [(i, k) for i in range(N) for k in range(12, TR)]
rows_te = [(i, k) for i in range(N) for k in range(TR, T)]
Xtr = np.array([feats(i, k) for i, k in rows_tr]); ytr_s = np.array([Y[i, k] / scale[i] for i, k in rows_tr])
Xte = np.array([feats(i, k) for i, k in rows_te])

# Method 8: global gradient boosting, quantile loss
t0 = time.time()
qa = np.zeros((N, TE, len(QALL)))
for j, q in enumerate(QALL):
    m = HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=200, learning_rate=0.05,
                                      max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(Xtr, ytr_s)
    qa[:, :, j] = np.maximum(m.predict(Xte), 0).reshape(N, TE) * scale[:, None]
qa = np.sort(qa, axis=2)
mm = HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                   min_samples_leaf=40, random_state=0).fit(Xtr, ytr_s)
store('gbm', qa, np.maximum(mm.predict(Xte), 0).reshape(N, TE) * scale[:, None])
print('gbm', round(time.time() - t0, 1), 's')

# Method 9: global echo state network with linear quantile readout
t0 = time.time()
R = 100; leak = 0.5; rho = 0.9
Wr = rng.normal(0, 1, (R, R)) * (rng.random((R, R)) < 0.1)
Wr *= rho / max(abs(np.linalg.eigvals(Wr)))
Win = rng.uniform(-0.5, 0.5, (R, 4))
STATES = np.zeros((N, T, R))
for i in range(N):
    x = np.zeros(R)
    y = Y[i] / scale[i]
    for k in range(T):
        u = np.r_[y[k - 1] if k > 0 else 0, Dn[dep[i], k] - 1, np.sin(2 * np.pi * k / 12), np.cos(2 * np.pi * k / 12)]
        x = (1 - leak) * x + leak * np.tanh(Win @ u + Wr @ x)
        STATES[i, k] = x          # state uses y up to k-1 and driver at k
def esn_X(rows):
    return np.array([np.r_[STATES[i, k], Y[i, k - 1] / scale[i], (Y[i, k - 12:k] > 0).mean(), np.log(scale[i])] for i, k in rows])
Etr, Ete = esn_X(rows_tr), esn_X(rows_te)
mu_, sd_ = Etr.mean(0), Etr.std(0) + 1e-9
Etr, Ete = (Etr - mu_) / sd_, (Ete - mu_) / sd_
sub = rng.choice(len(Etr), 6000, replace=False)
qa = np.zeros((N, TE, len(QALL)))
for j, q in enumerate(QALL):
    m = QuantileRegressor(quantile=q, alpha=1e-4, solver='highs').fit(Etr[sub], ytr_s[sub])
    qa[:, :, j] = np.maximum(m.predict(Ete), 0).reshape(N, TE) * scale[:, None]
qa = np.sort(qa, axis=2)
store('esn', qa, qa[:, :, idx[0.5]])
print('esn', round(time.time() - t0, 1), 's')

# Method 10: zero forecast (reference point for accuracy metrics)
store('zero', np.zeros((N, TE, len(QALL))), np.zeros((N, TE)))

METHODS = ['norm', 'normq', 'ses', 'croston', 'sba', 'tsb', 'glm', 'gbm', 'esn', 'zero']
yte = Y[:, TR:].astype(float)

# ---------------- evaluation ----------------
def pinball(y, q, tau_):
    return np.where(y >= q, tau_ * (y - q), (1 - tau_) * (q - y))
qg_idx = [idx[q] for q in QG]
def crps(name):
    qa = Q[name][:, :, qg_idx]
    return 2 * np.mean([pinball(yte, qa[:, :, j], QG[j]) for j in range(len(QG))], axis=0)  # N x TE

def simulate(S):
    """order-up-to S_t each month, zero lead time; inventory carries over."""
    inv = S[:, 0].copy()
    hold = np.zeros(N); short = np.zeros(N); unmet = np.zeros(N); invval = np.zeros(N)
    for k in range(TE):
        lvl = np.maximum(inv, S[:, k])
        sold = np.minimum(lvl, yte[:, k])
        unmet_k = yte[:, k] - sold
        end = lvl - sold
        hold += h * end; short += s_cur * unmet_k; unmet += unmet_k; invval += price * end
        inv = end
    return hold, short, unmet, invval / TE

def S_for(name, taus=None):
    if name == 'norm':
        return NORM_S
    taus = tau if taus is None else taus
    qa = Q[name]
    out = np.zeros((N, TE))
    for i in range(N):
        out[i] = np.array([np.interp(taus[i], QALL, qa[i, k]) for k in range(TE)])
    return np.ceil(out - 1e-9)

s_cur = s
res = {}
scale_mae = np.maximum(np.abs(np.diff(Y[:, :TR], axis=1)).mean(1), 0.1)   # MASE denominator
for mname in METHODS:
    mae = np.abs(yte - P[mname]).mean(1)
    mase = mae / scale_mae
    rmsse = np.sqrt(((yte - P[mname]) ** 2).mean(1)) / np.maximum(np.sqrt((np.diff(Y[:, :TR], axis=1) ** 2).mean(1)), 0.1)
    cr = crps(mname).mean(1) / scale
    S_ = S_for(mname)
    hold, short, unmet, iv = simulate(S_)
    fill = 1 - unmet / np.maximum(yte.sum(1), 1e-9)
    res[mname] = dict(mase=mase, rmsse=rmsse, crps=cr, hold=hold, short=short, cost=hold + short, fill=fill,
                      invval=iv)

segs = {'all': np.ones(N, bool)}
for c in ['A', 'B', 'C']: segs[c] = abc == c
for c in ['X', 'Y', 'Z']: segs[c] = xyz == c
for c in ['V', 'E', 'N']: segs[c] = crit == c
for c in ['implant', 'onco', 'drug', 'cons']: segs['g_' + c] = grp == c
for c in ['smooth', 'erratic', 'intermittent', 'lumpy']: segs['sbc_' + c] = sbc == c

def rank(v):  # lower is better -> rank 1
    return stats.rankdata(v, method='min').astype(int)

summary = {}
for sg, mask in segs.items():
    if mask.sum() == 0: continue
    row = {}
    for mname in METHODS:
        r = res[mname]
        row[mname] = dict(mase=float(np.mean(r['mase'][mask])), rmsse=float(np.mean(r['rmsse'][mask])),
                          crps=float(np.mean(r['crps'][mask])),
                          cost=float(r['cost'][mask].sum() / TE * 12 / 1e6),    # mln rub per year
                          hold=float(r['hold'][mask].sum() / TE * 12 / 1e6),
                          short=float(r['short'][mask].sum() / TE * 12 / 1e6),
                          fill=float(np.mean(r['fill'][mask])),
                          inv=float(r['invval'][mask].sum() / 1e6))
    ms = [m for m in METHODS]
    row['_rank_mase'] = dict(zip(ms, rank([row[m]['mase'] for m in ms]).tolist()))
    row['_rank_crps'] = dict(zip(ms, rank([row[m]['crps'] for m in ms]).tolist()))
    row['_rank_cost'] = dict(zip(ms, rank([row[m]['cost'] for m in ms]).tolist()))
    kt = stats.kendalltau([row['_rank_mase'][m] for m in ms], [row['_rank_cost'][m] for m in ms])
    kt2 = stats.kendalltau([row['_rank_crps'][m] for m in ms], [row['_rank_cost'][m] for m in ms])
    row['_kendall_mase_cost'] = float(kt.statistic); row['_kendall_crps_cost'] = float(kt2.statistic)
    row['_n'] = int(mask.sum())
    summary[sg] = row

# per-item best method by MASE vs by cost (excluding zero)
cand = [m for m in METHODS if m != 'zero']
best_mase = np.array([cand[np.argmin([res[m]['mase'][i] for m in cand])] for i in range(N)])
best_cost = np.array([cand[np.argmin([res[m]['cost'][i] for m in cand])] for i in range(N)])
agree = float(np.mean(best_mase == best_cost))

# statistical tests: Wilcoxon on per-item annual cost, best vs others; DM on aggregate monthly cost
def monthly_cost(S_):
    inv = S_[:, 0].copy(); mc = np.zeros(TE)
    for k in range(TE):
        lvl = np.maximum(inv, S_[:, k]); sold = np.minimum(lvl, yte[:, k]); end = lvl - sold
        mc[k] = (h * end + s_cur * (yte[:, k] - sold)).sum(); inv = end
    return mc
MC = {m: monthly_cost(S_for(m)) for m in cand}
best = min(cand, key=lambda m: summary['all'][m]['cost'])
np.save(OUT + '/mc.npy', np.array([MC[m] for m in cand])); json.dump(cand, open(OUT + '/mc_names.json', 'w'))
tests = {}
for m in cand:
    if m == best: continue
    d_item = res[m]['cost'] - res[best]['cost']
    w = stats.wilcoxon(d_item, alternative='greater')
    dm = MC[m] - MC[best]
    dm_stat = dm.mean() / (dm.std(ddof=1) / np.sqrt(TE))
    tests[m] = dict(wilcoxon_p=float(w.pvalue), dm=float(dm_stat), dm_p=float(1 - stats.t.cdf(dm_stat, TE - 1)),
                    share_items_worse=float(np.mean(d_item > 0)))

# sensitivity to shortage cost multipliers
sens = {}
for lab, kp in KAPPA_SENS.items():
    s_cur = shortage_cost(kp); tau_k = s_cur / (s_cur + h)
    sens[lab] = {}
    for m in cand:
        S_ = NORM_S if m == 'norm' else S_for(m, tau_k)
        hold, short, unmet, iv = simulate(S_)
        sens[lab][m] = float((hold + short).sum() / TE * 12 / 1e6)
s_cur = s

# ---------------- experiment 2: budget-constrained order-up-to (Lagrangian) ----------------
# predictive NB from GLM (parametric, gives F^-1 at any level)
def glm_params():
    mus = np.zeros((N, TE)); phis = np.zeros(N)
    for i in range(N):
        X = xfeat(i)
        m = PoissonRegressor(alpha=1e-2, max_iter=300).fit(X[:TR], Y[i, :TR])
        mu = m.predict(X); res_ = Y[i, :TR] - mu[:TR]
        phis[i] = max(np.mean(res_ ** 2 / np.maximum(mu[:TR], 1e-6)), 1.0001); mus[i] = mu[TR:]
    return mus, phis
MU, PHI = glm_params()
def S_tau_matrix(taus):
    taus = np.clip(taus, 1e-4, 1 - 1e-6)
    return np.ceil(nb_ppf(taus[:, None], MU, PHI[:, None] * MU) - 1e-9)
S_unc = S_tau_matrix(tau)
inv_unc = (price[:, None] * S_unc).sum(0).mean()        # average target stock value per month
def lagr_S(lam):
    return S_tau_matrix((s - lam * price) / (s + h))
def find_lambda(B):
    lo, hi = 0.0, float(np.max(s / price))
    for _ in range(60):
        mid = (lo + hi) / 2
        if (price[:, None] * lagr_S(mid)).sum(0).mean() > B: lo = mid
        else: hi = mid
    return hi
budget = {}
for frac in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]:
    B = frac * inv_unc
    lam = find_lambda(B) if frac < 1 else 0.0
    S_l = lagr_S(lam)
    # heuristic: proportional cut of all targets
    S_p = np.floor(S_unc * frac)
    # heuristic 2: uniform service level for all items meeting budget
    lo, hi = 0.0, 0.999
    for _ in range(40):
        mid = (lo + hi) / 2
        if (price[:, None] * S_tau_matrix(np.full(N, mid))).sum(0).mean() > B: hi = mid
        else: lo = mid
    S_u = S_tau_matrix(np.full(N, lo))
    out = {}
    for lab, S_ in [('lagrange', S_l), ('proportional', S_p), ('uniform', S_u)]:
        hold, short, unmet, iv = simulate(S_)
        fillc = {c: float(1 - unmet[crit == c].sum() / yte[crit == c].sum()) for c in ['V', 'E', 'N']}
        out[lab] = dict(cost=float((hold + short).sum() / TE * 12 / 1e6), short=float(short.sum() / TE * 12 / 1e6),
                        hold=float(hold.sum() / TE * 12 / 1e6), fill=fillc,
                        stock=float((price[:, None] * S_).sum(0).mean() / 1e6))
    out['lambda'] = float(lam); out['uniform_tau'] = float(lo)
    out['tau_mean'] = {c: float(np.mean(np.clip((s - lam * price) / (s + h), 0, 1)[crit == c])) for c in ['V', 'E', 'N']}
    budget[str(frac)] = out

# ---------------- dump ----------------
seg_counts = {
    'abc': {c: int((abc == c).sum()) for c in 'ABC'},
    'abc_value_share': {c: float(val[abc == c].sum() / val.sum()) for c in 'ABC'},
    'xyz': {c: int((xyz == c).sum()) for c in 'XYZ'},
    'crit': {c: int((crit == c).sum()) for c in 'VEN'},
    'sbc': {c: int((sbc == c).sum()) for c in ['smooth', 'erratic', 'intermittent', 'lumpy']},
    'grp': {g: int((grp == g).sum()) for g, _ in groups},
    'zero_share': float((ytr == 0).mean()),
    'tau': {c: [float(tau[crit == c].min()), float(tau[crit == c].max())] for c in 'VEN'},
    'annual_value_mln': float(val.sum() / 1e6),
}
json.dump(dict(summary=summary, tests=tests, best=best, agree=agree, sens=sens, budget=budget, seg=seg_counts,
               inv_unc_mln=float(inv_unc / 1e6),
               best_cost_counts={m: int((best_cost == m).sum()) for m in cand},
               best_mase_counts={m: int((best_mase == m).sum()) for m in cand}),
          open(OUT + '/results.json', 'w'), ensure_ascii=False, indent=1)
np.savez_compressed(OUT + '/data.npz', Y=Y, D=D, dep=dep, price=price, grp=grp.astype(str), crit=crit.astype(str),
                    abc=abc.astype(str), xyz=xyz.astype(str), sbc=sbc.astype(str), adi=adi, cv2=cv2, tau=tau,
                    **{f'cost_{m}': res[m]['cost'] for m in METHODS}, **{f'mase_{m}': res[m]['mase'] for m in METHODS},
                    Qesn=Q['esn'][:, :, :], Qtsb=Q['tsb'], Qgbm=Q['gbm'], QALL=QALL, Pesn=P['esn'], Ptsb=P['tsb'])
print('done; best', best)
