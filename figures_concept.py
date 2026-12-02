import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': '#8a8986', 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.06,
    'xtick.color': '#52514e', 'ytick.color': '#52514e'})
BLUE, ORANGE, AQUA, INK, INK2, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#52514e', '#8a8986'
BT, OT, AT, GT = '#e3eefb', '#fde8df', '#dff5ec', '#f3f2ef'

def box(ax, x, y, w, h, text, fc=GT, ec=MUTED, fs=8, bold=False, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.012', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, fontweight='bold' if bold else 'normal', linespacing=1.25)
def arrow(ax, p, q, color=MUTED, lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=10, color=color, lw=lw, connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))

# Fig 1: three-level decision problem
fig, ax = plt.subplots(figsize=(7.4, 4.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
box(ax, 0.00, 0.40, 0.19, 0.24, 'Данные:\nпотребление,\nрасписание\nопераций,\nцены, тарифы', fs=7.4)
lv = [(0.80, 'Уровень 1. Выбор метода прогнозирования', r'$m^{*}=\arg\min_m\, \mathbb{E}\,[\,C(q(F_m),Y)\,]$' + '\nпо сегментам ABC × XYZ × VEN', BT, BLUE),
      (0.44, 'Уровень 2. Решение о запасе (заявке)', r'$S_i=F_i^{-1}(\tau_i),\ \ \tau_i=(s_i-\lambda c_i)/(s_i+h_i)$' + '\nпри бюджетных ограничениях ' + r'$\Sigma\, c_i S_i \leq B_k$', BT, BLUE),
      (0.08, 'Уровень 3. Оценка системы', 'ожидаемые издержки, TCO, NPV\nс учетом тарифов и лагов поступления средств', OT, ORANGE)]
for y, t1, t2, fc, ec in lv:
    box(ax, 0.25, y, 0.50, 0.17, '', fc=fc, ec=ec, lw=1.2)
    ax.text(0.265, y + 0.135, t1, fontsize=7.9, fontweight='bold', va='center')
    l1, l2 = t2.split('\n', 1)
    ax.text(0.27, y + 0.085, l1, fontsize=7.6, color=INK2, va='center')
    ax.text(0.27, y + 0.028, l2, fontsize=7.6, color=INK2, va='center')
arrow(ax, (0.19, 0.58), (0.25, 0.88)); arrow(ax, (0.19, 0.52), (0.25, 0.52))
arrow(ax, (0.50, 0.80), (0.50, 0.61), color=BLUE); arrow(ax, (0.50, 0.44), (0.50, 0.25), color=BLUE)
ax.text(0.515, 0.705, r'распределение $F_i$', fontsize=7.2, color=INK2)
ax.text(0.515, 0.345, r'уровни запаса $S_i$, закупки', fontsize=7.2, color=INK2)
box(ax, 0.785, 0.60, 0.21, 0.30, 'Параметры издержек\n' + r'$h_i$' + ' – хранение,\nкапитал, списание\n' + r'$s_i$' + ' – дефицит:\nпотеря тарифа,\nсрочная закупка', fs=7, fc=GT)
box(ax, 0.785, 0.28, 0.21, 0.24, 'Ограничения\nбюджеты ОМС,\nВМП, госзадания,\nпредельные цены,\nсроки закупок', fs=7, fc=GT)
arrow(ax, (0.785, 0.80), (0.75, 0.88)); arrow(ax, (0.785, 0.70), (0.75, 0.55)); arrow(ax, (0.785, 0.40), (0.75, 0.50))
arrow(ax, (0.25, 0.165), (0.095, 0.40), color=ORANGE, rad=-0.3)
ax.text(0.0, 0.10, 'обратная связь:\nпересмотр\nпараметров', fontsize=7, color=INK2)
fig.savefig(f'{OUT}/f1_problem.png'); plt.close(fig)

# Fig: ESN quantile scheme (redrawn, economic framing)
fig, ax = plt.subplots(figsize=(7.4, 3.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ins = ['Расход позиции\nв прошлом месяце', 'Объем операций\n(драйвер спроса)', 'Сезонность']
for k, s_ in enumerate(ins):
    box(ax, 0.0, 0.72 - k * 0.30, 0.20, 0.20, s_, fs=7.2)
ASP = 7.4 / 3.2
cx, cy, R = 0.46, 0.52, 0.16
ax.add_patch(Ellipse((cx, cy), 2 * R, 2 * R * ASP, fc=AT, ec=AQUA, lw=1.2))
rr = np.random.default_rng(5); pts = []
while len(pts) < 24:
    p = rr.uniform(-1, 1, 2)
    if np.hypot(*p) < 0.8: pts.append(p)
pts = np.array(pts) * [R, R * ASP] + [cx, cy]
for i in range(len(pts)):
    for j in rr.choice(len(pts), 2, replace=False):
        if i != j: ax.plot(*zip(pts[i], pts[j]), color=AQUA, lw=0.5, alpha=0.6)
ax.plot(pts[:, 0], pts[:, 1], 'o', ms=5, color='white', mec=AQUA, mew=1.2)
ax.text(cx, cy + R * ASP + 0.03, 'Резервуар W (случайный, не обучается)', ha='center', fontsize=8.3, fontweight='bold')
for k in range(3): arrow(ax, (0.20, 0.82 - k * 0.30), (cx - R + 0.005, cy + 0.15 - k * 0.15), lw=0.9)
box(ax, 0.72, 0.36, 0.14, 0.32, 'Линейный\nвыход ' + r'$W_{out}$' + '\n(обучается)', fc=BT, ec=BLUE, fs=7.2)
arrow(ax, (cx + R, cy), (0.72, 0.52), color=BLUE, lw=1.4)
for lab, y in [(r'$q(\tau_V)$', 0.72), (r'$q(0{,}5)$', 0.52), (r'$q(\tau_N)$', 0.32)]:
    arrow(ax, (0.86, 0.52), (0.91, y), color=BLUE, lw=1.0); ax.text(0.915, y, lab, va='center', fontsize=8.5)
ax.text(0.6, 0.02, 'обучение выхода — квантильная регрессия (pinball loss); квантиль τ задается экономикой позиции', ha='center', va='bottom', fontsize=7.4, color=INK2)
fig.savefig(f'{OUT}/f3_esn.png'); plt.close(fig)

# Fig: newsvendor in rubles
from scipy import stats
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={'width_ratios': [1.3, 1], 'wspace': 0.35})
price, hrate = 40000, 0.051
k = np.arange(0, 16); nb = stats.nbinom(2.5, 2.5 / (2.5 + 4.0))
S = np.arange(0, 16)
def ec(Sv, s):
    hold = sum(nb.pmf(y) * max(Sv - y, 0) for y in range(0, 80)) * price * hrate
    sh = sum(nb.pmf(y) * max(y - Sv, 0) for y in range(0, 80)) * s
    return hold, sh
for kap, col, lab in [(2.0, ORANGE, 'V: s = 2c'), (0.2, AQUA, 'N: s = 0,2c')]:
    tot = np.array([sum(ec(v, kap * price)) for v in S]) / 1000
    a1.plot(S, tot, color=col, lw=2, marker='o', ms=3.5)
    j = int(np.argmin(tot)); a1.plot(S[j], tot[j], 'o', ms=8, mfc='white', mec=col, mew=2)
    a1.annotate(f'{lab}\n' + r'$S^{*}$' + f' = {S[j]}', (S[j], tot[j]), xytext=((S[j] - 1.5) if kap > 1 else (S[j] + 1.5), tot[j] + (70 if kap > 1 else 35)), fontsize=7.4,
                arrowprops=dict(arrowstyle='-', color=col, lw=0.8))
a1.set_xlabel('Уровень запаса S, ед.'); a1.set_ylabel('Ожидаемые издержки, тыс. руб./мес.')
a1.set_xlim(0, 15.5); a1.set_xticks(range(0, 16, 3)); a1.set_title('а) Ожидаемые издержки и оптимальный запас', loc='left', fontsize=9)
e = np.linspace(-6, 6, 200)
for tau_, col in [(0.975, ORANGE), (0.80, AQUA)]:
    L = np.where(e >= 0, tau_ * e, (tau_ - 1) * e); a2.plot(e, L, color=col, lw=2)
    a2.text(6.2, L[-1], f'τ = {tau_:.3f}'.replace('.', ',').rstrip('0'), fontsize=7.4, va='center')
a2.set_xlabel('Ошибка: факт − прогноз'); a2.set_ylabel('Потери'); a2.set_xlim(-6.3, 8.8); a2.set_ylim(0, 6.3)
a2.text(-5.8, 5.9, 'избыток:\nхранение,\nсписание', fontsize=7, color=INK2, va='top')
a2.text(5.8, 0.25, 'дефицит:\nпотеря\nтарифа', fontsize=7, color=INK2, ha='right', va='bottom')
a2.set_title('б) Квантильная функция потерь', loc='left', fontsize=9)
fig.savefig(f'{OUT}/f4_newsvendor.png'); plt.close(fig)
print('ok')
