import numpy as np, glob, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, GroupKFold
NAMES=['Atelectasis','Cardiomegaly','Consolidation','Edema','Effusion','Emphysema','Fibrosis','Hernia','Infiltration','Mass','Nodule','Pleural_Thickening','Pneumonia','Pneumothorax']
def load(pat):
    zs=[np.load(f,allow_pickle=True) for f in sorted(glob.glob(pat))]
    g=lambda k: np.concatenate([z[k] for z in zs])
    return g('X').astype(np.float32), g('Y')[:,:14], g('patient_id'), g('patient_age'), g('patient_sex'), g('view_position')
Xd,Yd,Pd,Ad,Sd,Vd=load('/home/claude/nih/feat/train-*.npz'); Xt,Yt,Pt,At,St,Vt=load('/home/claude/nih/feat/test-*.npz')
print(Xd.shape,Xt.shape,len(set(Pd)),len(set(Pt)),len(set(Pd)&set(Pt)))
def fit_pred(Xa,Ya,Xb):
    sc=StandardScaler().fit(Xa); A=sc.transform(Xa); B=sc.transform(Xb); P=np.zeros((len(Xb),14))
    for j in range(14):
        if Ya[:,j].sum()<5: P[:,j]=np.nan; continue
        m=LogisticRegression(C=0.02,max_iter=2000,class_weight='balanced').fit(A,Ya[:,j]); P[:,j]=m.predict_proba(B)[:,1]
    return P
def aucs(Y,P,mask=None):
    out={}
    for j,n in enumerate(NAMES):
        y=Y[:,j] if mask is None else Y[mask,j]; p=P[:,j] if mask is None else P[mask,j]
        if y.sum()>=5 and (len(y)-y.sum())>=5 and not np.isnan(p).any(): out[n]=float(roc_auc_score(y,p))
    return out
R={'n_dev':int(len(Xd)),'n_test':int(len(Xt)),'patients_dev':int(len(set(Pd))),'patients_test':int(len(set(Pt))),'overlap_patients':int(len(set(Pd)&set(Pt)))}
R['prev_test']={n:float(Yt[:,j].mean()) for j,n in enumerate(NAMES)}
R['prev_dev']={n:float(Yd[:,j].mean()) for j,n in enumerate(NAMES)}
P=fit_pred(Xd,Yd,Xt); a=aucs(Yt,P); R['test_auroc']=a; R['test_mean']=float(np.mean(list(a.values())))
print('test mean',R['test_mean'])
# H1: leakage, 5-fold within dev, image-level vs patient-level
h1={}
for nm,cv in [('image',KFold(5,shuffle=True,random_state=42).split(Xd)),('patient',GroupKFold(5).split(Xd,groups=Pd))]:
    fold=[]
    for tr,va in cv:
        p=fit_pred(Xd[tr],Yd[tr],Xd[va]); fold.append(np.mean(list(aucs(Yd[va],p).values())))
    h1[nm]=[float(x) for x in fold]
R['H1']=h1; print('H1',{k:np.mean(v) for k,v in h1.items()})
# subgroups on test (mean AUROC over labels)
def sub(mask): v=aucs(Yt,P,mask); return {'n':int(mask.sum()),'mean_auroc':float(np.mean(list(v.values()))),'per':v}
R['sub']={'sex_M':sub(St=='M'),'sex_F':sub(St=='F'),'age<40':sub(At<40),'age40-59':sub((At>=40)&(At<60)),'age>=60':sub(At>=60),'view_PA':sub(Vt=='PA'),'view_AP':sub(Vt=='AP')}
# calibration for Effusion
j=NAMES.index('Effusion'); p=P[:,j]; y=Yt[:,j]; bins=np.linspace(0,1,11); cal=[]
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(p>=lo)&(p<hi)
    if m.sum()>=20: cal.append([float(p[m].mean()),float(y[m].mean()),int(m.sum())])
R['cal_effusion']=cal
# threshold for Effusion: sensitivity 0.9 operating point
order=np.sort(p[y==1]); thr=order[int(0.1*len(order))]; pred=p>=thr
R['effusion_sens90']={'thr':float(thr),'sens':float((pred&(y==1)).sum()/(y==1).sum()),'spec':float((~pred&(y==0)).sum()/(y==0).sum()),'ppv':float((pred&(y==1)).sum()/pred.sum())}
json.dump(R,open('/home/claude/nih/results.json','w'),indent=1,ensure_ascii=False)
print(json.dumps({k:R[k] for k in ['test_mean','H1','effusion_sens90']},indent=0)); print({k:(v['n'],round(v['mean_auroc'],3)) for k,v in R['sub'].items()}); print({k:round(v,3) for k,v in sorted(a.items(),key=lambda x:x[1])})
