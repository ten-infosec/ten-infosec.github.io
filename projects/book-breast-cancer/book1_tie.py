import numpy as np, json
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
d=load_breast_cancer(); X=d.data; y=1-d.target   # notebook: M=1
Xs=StandardScaler().fit_transform(SelectKBest(f_classif,k=9).fit_transform(X,y))
Xtr,Xte,ytr,yte=train_test_split(Xs,y,test_size=0.3,random_state=42)
ms=[('ExtraTrees',ExtraTreesClassifier(random_state=42)),('LightGBM',LGBMClassifier(random_state=42,verbose=-1)),('Ridge',RidgeClassifier()),('LDA',LinearDiscriminantAnalysis())]
v=VotingClassifier(ms,voting='hard').fit(Xtr,ytr)
out={}
votes=np.column_stack([m.predict(Xte) for m in v.estimators_]); vs=votes.mean(1)
for name,m in zip([n for n,_ in ms],v.estimators_):
    out[name]=confusion_matrix(yte,m.predict(Xte)).ravel().tolist()
out['ensemble(sklearn)']=confusion_matrix(yte,v.predict(Xte)).ravel().tolist()
for k in [1,2,3,4]:
    out[f'vote>={k}/4']=confusion_matrix(yte,(vs>=k/4).astype(int)).ravel().tolist()
print(json.dumps(out)); json.dump(out,open('/home/claude/projpages/extra/book1_tie.json','w'))
