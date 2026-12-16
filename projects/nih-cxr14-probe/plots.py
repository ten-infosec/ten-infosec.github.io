"""Plot NIH linear-probe results straight from results.json (no extra processing)."""
import json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK KR'
r=json.load(open('results.json'))
a=sorted(r['test_auroc'].items(), key=lambda x:x[1])
fig,ax=plt.subplots(figsize=(8,5.2),dpi=130)
ax.barh([k for k,_ in a],[v for _,v in a],color=['#B3261E' if k=='Pneumonia' else '#55554F' for k,_ in a])
ax.axvline(0.5,ls=':',c='#999'); ax.set_xlim(0.4,0.9); ax.set_xlabel('AUROC (official test, 5,120 images)')
for i,(k,v) in enumerate(a): ax.text(v+0.004,i,f'{v:.3f}',va='center',fontsize=8)
ax.set_title(f"NIH ChestX-ray14 · DenseNet121 linear probe · mean {r['test_mean']:.3f}",fontsize=10)
fig.tight_layout(); fig.savefig('fig_auroc.png')
fig,ax=plt.subplots(figsize=(7,3.6),dpi=130)
x=range(1,6); ax.plot(x,r['H1']['image'],'o-',c='#B3261E',label='image-level split (same patient in both)')
ax.plot(x,r['H1']['patient'],'o-',c='#55554F',label='patient-level split'); ax.set_xticks(list(x)); ax.set_xlabel('fold'); ax.set_ylabel('mean AUROC')
ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig('fig_h1.png')
