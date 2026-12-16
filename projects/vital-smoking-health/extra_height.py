"""After-the-presentation check: how much of the smoker hemoglobin gap follows height (a proxy for sex, which the data lacks)?"""
import pandas as pd, statsmodels.formula.api as smf, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Noto Sans CJK KR'; plt.rcParams['axes.unicode_minus'] = False
d = pd.read_csv('smoking_health_data.csv').rename(columns={'키(cm)': 'height', '헤모글로빈': 'hb', '나이': 'age'})
for f in ['hb ~ label + age', 'hb ~ label + age + height']:
    m = smf.ols(f, d).fit(); print(f, round(m.params['label'], 3), round(m.bse['label'], 3))
d['band'] = pd.cut(d.height, [0, 155, 160, 165, 170, 175, 999], right=False,
                   labels=['<155', '155~159', '160~164', '165~169', '170~174', '175+'])
g = d.groupby(['band', 'label'], observed=True).hb.agg(['mean', 'count']).unstack()
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=130)
x = range(len(g))
ax.plot(x, g['mean'][0], 'o-', c='#E0B400', label='비흡연'); ax.plot(x, g['mean'][1], 'o-', c='#D62728', label='흡연')
for i, (n0, n1) in enumerate(zip(g['count'][0], g['count'][1])):
    ax.text(i, 12.75, f'{n0}/{n1}', ha='center', fontsize=8, color='#666')
ax.set_xticks(list(x)); ax.set_xticklabels(g.index); ax.set_ylim(12.6, 16)
ax.set_xlabel('키 구간 (cm)  · 아래 숫자 = 비흡연/흡연 인원'); ax.set_ylabel('헤모글로빈 평균 (g/dL)')
ax.set_title('키 구간별 헤모글로빈 평균 · 키가 클수록 두 선이 붙는다'); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('fig_height.png')
print(g.round(2))
