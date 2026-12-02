import sys, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
RES, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 8.5, 'axes.edgecolor': '#8a8986', 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.06,
    'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#0b0b0b'})
BLUE, ORANGE, AQUA, YEL, INK, INK2, MUTED, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#0b0b0b', '#52514e', '#8a8986', '#e4e3df'
r = json.load(open(f'{RES}/results.json')); d = np.load(f'{RES}/data.npz', allow_pickle=True)
NAMES = {'norm': 'Норматив (1,2×ср.)', 'normq': 'Ср. 12 мес. + τ*', 'ses': 'SES', 'croston': 'Кростон', 'sba': 'SBA',
         'tsb': 'TSB', 'glm': 'Счетная регрессия', 'gbm': 'Град. бустинг', 'esn': 'ESN', 'zero': 'Нулевой прогноз'}
ru = lambda fmt: FuncFormatter(lambda v, p: fmt.format(v).replace('.', ','))

# F2: nomenclature map
fig, ax = plt.subplots(figsize=(7.0, 3.9))
grp, adi, cv2, price, Y = d['grp'], d['adi'], d['cv2'], d['price'], d['Y']
val = Y[:, :48].sum(1) / 4 * price
gl = [('cons', 'Расходные материалы', AQUA), ('drug', 'Прочие ЛП', YEL), ('onco', 'Онкологические ЛП', ORANGE), ('implant', 'Имплантаты', BLUE)]
rng = np.random.default_rng(1)
for g, lab, col in gl:
    m = grp == g
    x = adi[m] * np.exp(rng.normal(0, 0.03, m.sum()))
    ax.scatter(x, cv2[m] + 0.005, s=6 + 120 * np.sqrt(val[m] / val.max()), color=col, alpha=0.6, edgecolor='white', lw=0.5, label=lab)
ax.axvline(1.32, color=MUTED, lw=1, ls='--'); ax.axhline(0.49, color=MUTED, lw=1, ls='--')
ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=0.1)
ax.set_xlabel('ADI — средний интервал между ненулевыми значениями, мес. (лог. шкала)'); ax.set_ylabel('CV² размера ненулевого спроса')
for x, y, t in [(0.75, 3.0, 'неустойчивый (erratic)'), (0.75, -0.06, 'регулярный (smooth)'), (6.0, -0.06, 'прерывистый (intermittent)'), (6.0, 3.0, 'комковатый (lumpy)')]:
    ax.text(x, y, t, fontsize=7.2, color=INK2, va='center')
ax.xaxis.set_major_formatter(ru('{:g}')); ax.yaxis.set_major_formatter(ru('{:g}'))
ax.set_ylim(-0.1, 4); ax.set_xlim(0.7, 20)
lg = ax.legend(frameon=False, fontsize=7.4, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4, markerscale=1.2)
fig.savefig(f'{OUT}/f2_nomenclature.png'); plt.close(fig)

# F5: rank slope chart
S = r['summary']['all']; M = list(NAMES)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for m in M:
    a, b = S['_rank_mase'][m], S['_rank_cost'][m]
    col = ORANGE if m in ('gbm', 'esn') else (BLUE if m in ('tsb', 'ses') else '#b9b7b1')
    lw = 2 if col != '#b9b7b1' else 1.2
    ax.plot([0, 1], [a, b], color=col, lw=lw, marker='o', ms=5, mec='white', mew=1)
    if m != 'normq':
        lab = 'Норматив; Ср. 12 мес. + τ*' if m == 'norm' else NAMES[m]
        ax.text(-0.04, a, lab + '  ' + f'{S[m]["mase"]:.3f}'.replace('.', ','), ha='right', va='center', fontsize=7.6)
    ax.text(1.04, b, f'{S[m]["cost"]:.1f}'.replace('.', ',') + '  ' + NAMES[m], ha='left', va='center', fontsize=7.6)
ax.set_xlim(-1.0, 1.9); ax.set_ylim(len(M) + 0.6, 0.4); ax.axis('off')
ax.text(0, 0.0, 'Ранг по точности\n(средний MASE)', ha='center', fontsize=8.3, fontweight='bold')
ax.text(1, 0.0, 'Ранг по издержкам\n(млн руб./год)', ha='center', fontsize=8.3, fontweight='bold')
fig.savefig(f'{OUT}/f5_ranks.png'); plt.close(fig)

# F6: heatmap cost relative to best in segment
segs = [('all', 'Вся номенклатура'), ('A', 'A'), ('B', 'B'), ('C', 'C'), ('X', 'X'), ('Y', 'Y'), ('Z', 'Z'), ('V', 'V'), ('E', 'E'), ('N', 'N'),
        ('g_implant', 'Имплантаты'), ('g_onco', 'Онкологические ЛП'), ('g_drug', 'Прочие ЛП'), ('g_cons', 'Расходные материалы')]
MM = ['normq', 'ses', 'croston', 'sba', 'tsb', 'glm', 'gbm', 'esn']
Z = np.array([[100 * (r['summary'][s][m]['cost'] / min(r['summary'][s][k]['cost'] for k in MM) - 1) for m in MM] for s, _ in segs])
fig, ax = plt.subplots(figsize=(7.2, 4.8))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab'])
vmax = 30
ax.imshow(np.minimum(Z, vmax), cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        v = Z[i, j]
        txt = '★' if v < 1e-9 else (f'+{v:.0f}' if v >= 9.5 else f'+{v:.1f}'.replace('.', ','))
        ax.text(j, i, txt, ha='center', va='center', fontsize=7.2, color='white' if v > 18 else INK)
ax.set_xticks(range(len(MM))); ax.set_xticklabels([NAMES[m] for m in MM], rotation=30, ha='right')
ax.set_yticks(range(len(segs))); ax.set_yticklabels([f'{l} (n={r["summary"][s]["_n"]})' for s, l in segs])
for y in [0.5, 3.5, 6.5, 9.5]: ax.axhline(y, color='white', lw=3)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
ax.set_title('Превышение годовых издержек над лучшим методом сегмента, % (★ — лучший; шкала цвета обрезана на +30%)', fontsize=8, loc='left')
fig.savefig(f'{OUT}/f6_heatmap.png'); plt.close(fig)

# F7: decomposition norm -> normq -> best
best = r['best']
fig, ax = plt.subplots(figsize=(6.2, 3.0))
cats = [('norm', 'Норматив:\n1,2 × среднее за 12 мес.'), ('normq', 'То же среднее,\nуровень запаса τ*'), (best, f'Лучший метод\n({NAMES[best]}), τ*')]
x = np.arange(len(cats))
hold = [S[m]['hold'] for m, _ in cats]; short = [S[m]['short'] for m, _ in cats]
ax.bar(x, hold, width=0.55, color='#86b6ef', label='хранение, капитал, списание')
ax.bar(x, short, bottom=hold, width=0.55, color=ORANGE, label='дефицит')
for k in range(3):
    ax.text(x[k], hold[k] + short[k] + 2, f'{hold[k] + short[k]:.1f}'.replace('.', ','), ha='center', fontsize=8.3, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cats]); ax.set_ylabel('Издержки, млн руб./год')
ax.legend(frameon=False, fontsize=7.6, loc='upper right'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.yaxis.set_major_formatter(ru('{:g}'))
fig.savefig(f'{OUT}/f7_decomp.png'); plt.close(fig)

# F8: budget
B = r['budget']; fr = sorted([float(k) for k in B], reverse=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={'wspace': 0.32})
st = [('lagrange', 'Множитель Лагранжа', BLUE, '-'), ('uniform', 'Единый уровень сервиса', AQUA, '--'), ('proportional', 'Пропорциональное сокращение', ORANGE, ':')]
for k, lab, col, ls in st:
    a1.plot([100 * f for f in fr], [B[str(f)][k]['cost'] for f in fr], color=col, lw=2, ls=ls, marker='o', ms=3.5, label=lab)
    a2.plot([100 * f for f in fr], [100 * B[str(f)][k]['fill']['V'] for f in fr], color=col, lw=2, ls=ls, marker='o', ms=3.5)
a1.set_xlabel('Бюджет запаса, % от безусловного оптимума'); a1.set_ylabel('Издержки, млн руб./год'); a1.invert_xaxis()
a2.set_xlabel('Бюджет запаса, % от безусловного оптимума'); a2.set_ylabel('Уровень обслуживания V-позиций, %'); a2.invert_xaxis()
a1.set_title('а) Годовые издержки', loc='left', fontsize=9); a2.set_title('б) Обеспеченность жизненно важных позиций', loc='left', fontsize=9)
for a in (a1, a2): a.grid(color=GRID, lw=0.6); a.set_axisbelow(True); a.yaxis.set_major_formatter(ru('{:g}'))
a1.legend(frameon=False, fontsize=7.2, loc='upper left')
fig.savefig(f'{OUT}/f8_budget.png'); plt.close(fig)

# F9: example series
QALL = d['QALL']; tau = d['tau']; crit = d['crit']; grpa = d['grp']
def pick(g):
    c = [i for i in range(len(grpa)) if grpa[i] == g and crit[i] == 'V' and (Y[i, 48:] > 0).sum() >= 6]
    return c[len(c) // 2]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={'wspace': 0.25})
for a, g, title in [(axs[0], 'onco', 'а) Онкологический препарат (V)'), (axs[1], 'implant', 'б) Имплантат (V)')]:
    i = pick(g); tt = np.arange(36, 72)
    a.bar(tt, Y[i, 36:72], color='#c9c7c1', width=0.7, label='фактический расход')
    for key, col, lab in [('Qtsb', BLUE, 'TSB'), ('Qesn', ORANGE, 'ESN'), ('Qgbm', AQUA, 'Град. бустинг')]:
        q = np.array([np.interp(tau[i], QALL, d[key][i, k]) for k in range(24)])
        a.step(np.arange(48, 72), np.ceil(q - 1e-9), where='mid', color=col, lw=1.8, label=f'{lab}: уровень запаса S*')
    a.axvline(47.5, color=MUTED, lw=0.8, ls='--'); a.text(47.2, a.get_ylim()[1] * 0.95, 'обучение | тест', ha='center', fontsize=6.8, color=INK2)
    a.set_title(title + f', τ* = {tau[i]:.3f}'.replace('.', ','), loc='left', fontsize=8.5); a.set_xlabel('Месяц')
    a.yaxis.get_major_locator().set_params(integer=True)
axs[0].set_ylabel('Единиц в месяц')
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=7.2, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1))
fig.savefig(f'{OUT}/f9_examples.png'); plt.close(fig)
print('ok')
