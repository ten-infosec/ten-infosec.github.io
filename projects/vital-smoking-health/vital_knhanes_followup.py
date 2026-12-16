"""Vital follow-up: hemoglobin and smoking in KNHANES 2024 (sex, smoking amount), and hemoglobin's contribution to smoking prediction."""
import json, numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib.pyplot as plt, matplotlib as mpl
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

mpl.rcParams.update({"font.family": "Noto Sans CJK KR", "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#BDBDB8", "text.color": "#333", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555",
                     "axes.titleweight": "bold", "axes.titlesize": 13, "font.size": 11, "savefig.dpi": 150, "savefig.bbox": "tight"})
ACC, GREY, LIGHT = "#B3261E", "#8C8C87", "#E3B5B1"
R = {}

d = pd.read_parquet('/home/claude/knhanes/hn24_sub.parquet')
d = d[(d.age >= 19) & d.HE_HB.notna() & d.HE_ht.notna() & d.BS3_1.isin([1, 2, 3, 8])].copy()
d['grp'] = np.select([d.BS3_1.isin([1, 2]), d.BS3_1 == 3, d.BS1_1 == 3], ['현재 흡연', '과거 흡연', '비흡연'], 'other')
d = d[d.grp != 'other'].copy()
d['male'] = (d.sex == 1).astype(int)
d['cur'] = (d.grp == '현재 흡연').astype(int)
d['w'] = d.wt_itvex / d.wt_itvex.mean()
R['n'] = int(len(d)); R['groups'] = d.grp.value_counts().to_dict()
R['smoke_rate_by_sex'] = {('남성' if k == 1 else '여성'): round(float(v), 4) for k, v in d.groupby('sex').cur.apply(lambda s: np.average(s, weights=d.loc[s.index, 'w'])).items()}

# 1) Regression ladder: current vs never only (same comparison as the Vital data)
cn = d[d.grp.isin(['현재 흡연', '비흡연'])].copy()
R['n_cn'] = int(len(cn)); R['raw_diff'] = round(float(cn[cn.cur == 1].HE_HB.mean() - cn[cn.cur == 0].HE_HB.mean()), 3)
R['raw_means'] = {'cur': round(float(cn[cn.cur == 1].HE_HB.mean()), 2), 'never': round(float(cn[cn.cur == 0].HE_HB.mean()), 2)}
models = [('흡연 + 나이', 'HE_HB ~ cur + age'), ('+ 키', 'HE_HB ~ cur + age + HE_ht'), ('+ 성별', 'HE_HB ~ cur + age + male'),
          ('+ 성별 + 키 + BMI', 'HE_HB ~ cur + age + male + HE_ht + HE_BMI')]
ladder = []
for name, f in models:
    m = smf.wls(f, cn, weights=cn.w).fit(cov_type='cluster', cov_kwds={'groups': cn.psu})
    ci = m.conf_int().loc['cur']
    ladder.append([name, round(m.params['cur'], 3), round(ci[0], 3), round(ci[1], 3), float(m.pvalues['cur'])])
R['ladder'] = ladder

# 2) Sex-stratified
strat = {}
for s, lab in [(1, '남성'), (2, '여성')]:
    sub = cn[cn.sex == s]
    m = smf.wls('HE_HB ~ cur + age + HE_ht', sub, weights=sub.w).fit(cov_type='cluster', cov_kwds={'groups': sub.psu})
    ci = m.conf_int().loc['cur']
    strat[lab] = {'n_cur': int(sub.cur.sum()), 'n_never': int((1 - sub.cur).sum()), 'coef': round(m.params['cur'], 3),
                  'lo': round(ci[0], 3), 'hi': round(ci[1], 3), 'p': float(m.pvalues['cur']),
                  'mean_cur': round(float(sub[sub.cur == 1].HE_HB.mean()), 2), 'mean_never': round(float(sub[sub.cur == 0].HE_HB.mean()), 2)}
R['by_sex'] = strat

# 3) Dose-response in men: daily smokers by cigarettes/day vs never
men = d[(d.sex == 1)].copy()
men['dose'] = np.where(men.grp == '비흡연', '비흡연', np.where(men.grp == '과거 흡연', '과거 흡연', None))
daily = (men.BS3_1 == 1) & men.BS3_2.between(1, 80)
men.loc[daily & (men.BS3_2 < 10), 'dose'] = '하루 1~9개비'
men.loc[daily & men.BS3_2.between(10, 19), 'dose'] = '10~19개비'
men.loc[daily & (men.BS3_2 >= 20), 'dose'] = '20개비 이상'
men = men[men.dose.notna()]
order = ['비흡연', '과거 흡연', '하루 1~9개비', '10~19개비', '20개비 이상']
men['dose'] = pd.Categorical(men.dose, order)
md = smf.wls('HE_HB ~ C(dose, Treatment("비흡연")) + age + HE_ht', men, weights=men.w).fit(cov_type='cluster', cov_kwds={'groups': men.psu})
dose = []
for o in order:
    sub = men[men.dose == o]
    key = f'C(dose, Treatment("비흡연"))[T.{o}]'
    dose.append([o, int(len(sub)), round(float(sub.HE_HB.mean()), 2), round(float(md.params.get(key, 0.0)), 3),
                 round(float(md.conf_int().loc[key][0]), 3) if key in md.params else 0.0, round(float(md.conf_int().loc[key][1]), 3) if key in md.params else 0.0])
R['dose_men'] = dose
mt = men[men.dose.isin(order[2:])].copy(); mt['cig'] = mt.BS3_2
mtrend = smf.wls('HE_HB ~ cig + age + HE_ht', mt, weights=mt.w).fit(cov_type='cluster', cov_kwds={'groups': mt.psu})
R['dose_trend_per10'] = [round(float(mtrend.params['cig'] * 10), 3), round(float(mtrend.conf_int().loc['cig'][0] * 10), 3), round(float(mtrend.conf_int().loc['cig'][1] * 10), 3), float(mtrend.pvalues['cig'])]

# 4) Prediction: how much does hemoglobin add to telling smokers from never-smokers?
skf = StratifiedKFold(5, shuffle=True, random_state=42)
def cv_auc(df, cols, y):
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), df[cols], df[y], cv=skf, method='predict_proba')[:, 1]
    return round(roc_auc_score(df[y], p), 4)
pred_k = [[name, cv_auc(cn, cols, 'cur')] for name, cols in
          [('나이', ['age']), ('나이 + 헤모글로빈', ['age', 'HE_HB']), ('나이 + 키', ['age', 'HE_ht']), ('나이 + 성별', ['age', 'male']),
           ('나이 + 성별 + 키', ['age', 'male', 'HE_ht']), ('나이 + 성별 + 키 + 헤모글로빈', ['age', 'male', 'HE_ht', 'HE_HB'])]]
R['pred_knhanes'] = pred_k
v = pd.read_csv('/home/claude/vital/data.csv')
v = v.rename(columns={'헤모글로빈': 'hb', '나이': 'age', '키(cm)': 'height'})
lab = [c for c in v.columns if c in ('label', '흡연여부', 'smoking')][0]
v['y'] = v[lab].astype(str).str.contains('1|흡연자|Y|yes', regex=True) & ~v[lab].astype(str).str.contains('비', regex=False)
v['y'] = v['y'].astype(int)
num = [c for c in v.select_dtypes('number').columns if c not in ('y', lab)]
v[num] = v[num].fillna(v[num].median())
R['vital_cols'] = num
others = [c for c in num if c != 'hb']
pred_v = [[name, cv_auc(v, cols, 'y')] for name, cols in [('나이', ['age']), ('나이 + 헤모글로빈', ['age', 'hb']), ('나이 + 키', ['age', 'height']),
          ('헤모글로빈 뺀 전체 수치', others), ('전체 수치 + 헤모글로빈', num)]]
R['pred_vital'] = pred_v; R['vital_rate'] = round(float(v.y.mean()), 4)
json.dump(R, open('/home/claude/knhanes/results.json', 'w'), ensure_ascii=False, indent=1, default=float)

# ---------- figures ----------
F = '/home/claude/knhanes/'
fig, ax = plt.subplots(figsize=(8.6, 4.4))
names = ['Vital: 흡연 + 나이', 'Vital: + 키'] + [f'국건영: {n}' for n, *_ in ladder]
vals = [1.167, 0.728] + [l[1] for l in ladder]; lo = [1.167 - 1.96 * .035, 0.728 - 1.96 * .034] + [l[2] for l in ladder]; hi = [1.167 + 1.96 * .035, 0.728 + 1.96 * .034] + [l[3] for l in ladder]
y = np.arange(len(names))[::-1]
cols = [GREY, GREY, GREY, GREY, ACC, ACC]
ax.errorbar(vals, y, xerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt='none', ecolor='#888', capsize=3, lw=1)
ax.scatter(vals, y, c=cols, s=60, zorder=3)
for yy, vv in zip(y, vals): ax.text(vv + 0.04, yy + 0.18, f'{vv:+.2f}', fontsize=9.5)
ax.axvline(0, color='#333', lw=0.8, ls=':'); ax.set_yticks(y); ax.set_yticklabels(names)
ax.set_xlabel('흡연의 헤모글로빈 효과 (g/dL, 회귀계수와 95% 신뢰구간)')
ax.set_title('무엇을 고정하느냐에 따라 줄어드는 흡연 효과', loc='left')
fig.savefig(F + 'k_ladder.png'); plt.close()

fig, ax = plt.subplots(figsize=(7.6, 4.2))
x = np.arange(2); wd = 0.36
mn = [strat['남성']['mean_never'], strat['여성']['mean_never']]; mc = [strat['남성']['mean_cur'], strat['여성']['mean_cur']]
ax.bar(x - wd / 2, mn, wd, color=GREY, label='비흡연'); ax.bar(x + wd / 2, mc, wd, color=ACC, label='현재 흡연')
for i in range(2):
    ax.text(x[i] - wd / 2, mn[i] + 0.1, f'{mn[i]:.2f}', ha='center', fontsize=9.5); ax.text(x[i] + wd / 2, mc[i] + 0.1, f'{mc[i]:.2f}', ha='center', fontsize=9.5, color=ACC)
ns = [f"남성\n흡연 {strat['남성']['n_cur']}명 · 비흡연 {strat['남성']['n_never']}명", f"여성\n흡연 {strat['여성']['n_cur']}명 · 비흡연 {strat['여성']['n_never']}명"]
ax.set_xticks(x); ax.set_xticklabels(ns); ax.set_ylim(11, 16.5); ax.set_ylabel('헤모글로빈 평균 (g/dL)')
ax.set_title('성별로 나눠 본 흡연자와 비흡연자의 헤모글로빈', loc='left'); ax.legend(frameon=False, ncol=2, loc='upper right')
fig.savefig(F + 'k_sex.png'); plt.close()

fig, ax = plt.subplots(figsize=(8.2, 4.2))
lab_ = [r[0] for r in dose]; coef = [r[3] for r in dose]; lo_ = [r[4] for r in dose]; hi_ = [r[5] for r in dose]; n_ = [r[1] for r in dose]
cl = [GREY, GREY, LIGHT, '#D06A63', ACC]
ax.bar(range(5), coef, color=cl, width=0.65, yerr=[np.array(coef) - np.array(lo_), np.array(hi_) - np.array(coef)], error_kw=dict(ecolor='#555', capsize=3, lw=1))
for i, (c_, n0) in enumerate(zip(coef, n_)): ax.text(i + 0.22, max(c_, 0) + 0.02, f'{c_:+.2f}', ha='center', fontsize=9.5)
ax.axhline(0, color='#333', lw=0.8); ax.set_xticks(range(5)); ax.set_xticklabels([f'{a}\n{n0}명' for a, n0 in zip(lab_, n_)], fontsize=9.5)
ax.set_ylabel('비흡연 대비 헤모글로빈 차이 (g/dL)'); ax.set_title('남성: 하루 흡연량이 많을수록 헤모글로빈이 높을까', loc='left')
fig.savefig(F + 'k_dose.png'); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharex=True)
for ax, (title, rows) in zip(axs, [('국민건강영양조사 2024', pred_k), ('Vital 데이터 (성별 없음)', pred_v)]):
    nm = [r[0] for r in rows]; av = [r[1] for r in rows]
    cc = [ACC if '헤모글로빈' in n and '뺀' not in n else GREY for n in nm]
    ax.barh(range(len(nm))[::-1], av, color=cc, height=0.6)
    for i, a in zip(range(len(nm))[::-1], av): ax.text(a + 0.005, i, f'{a:.3f}', va='center', fontsize=9.5)
    ax.set_yticks(range(len(nm))[::-1]); ax.set_yticklabels(nm); ax.set_xlim(0.5, 1.0); ax.axvline(0.5, color='#333', lw=0.6, ls=':')
    ax.set_title(title, loc='left'); ax.set_xlabel('흡연자 vs 비흡연자 구분 AUC (5겹 교차검증, 로지스틱 회귀)')
fig.tight_layout(); fig.savefig(F + 'k_pred.png'); plt.close()
print(json.dumps(R, ensure_ascii=False, indent=1, default=float))
