import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import Literal

class Experiment(BaseModel):
    target: str
    features: list[str] = Field(min_length=1, max_length=20)
    task: Literal["regression", "classification"]

def train(df, req):
    if req.target in req.features or len(set(req.features)) != len(req.features) or not set([req.target]+req.features).issubset(df.columns):
        raise HTTPException(422, "Invalid target or features")
    df = df[req.features+[req.target]].replace([np.inf,-np.inf],np.nan).dropna(subset=[req.target])
    if not 40 <= len(df) <= 20000:
        raise HTTPException(422, "Training requires 40–20000 complete-target rows")
    X,y = df[req.features],df[req.target]
    if y.nunique()<2:
        raise HTTPException(422,"Constant target")
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X if c not in numeric]
    if any(X[c].nunique()>100 for c in categorical):
        raise HTTPException(422,"Categorical cardinality exceeds 100")
    for c in categorical:
        X = X.copy()
        X[c] = X[c].astype(object).where(X[c].notna(),np.nan)
    classification = req.task=="classification"
    if classification:
        y=y.astype(str)
        if y.nunique()>20 or y.value_counts().min()<8:
            raise HTTPException(422,"Classification requires 2–20 classes and at least 8 observations per class")
    elif not np.issubdtype(y.dtype,np.number):
        raise HTTPException(422,"Regression requires numeric target")
    pre=ColumnTransformer([("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric),("categorical",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),categorical)])
    a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42,stratify=y if classification else None)
    cv=StratifiedKFold(3,shuffle=True,random_state=42) if classification else KFold(3,shuffle=True,random_state=42)
    models={"baseline":DummyClassifier(strategy="most_frequent"),"logistic":LogisticRegression(max_iter=1000),"forest":RandomForestClassifier(n_estimators=50,max_depth=8,random_state=42,n_jobs=1)} if classification else {"baseline":DummyRegressor(),"ridge":Ridge(solver="lsqr"),"forest":RandomForestRegressor(n_estimators=50,max_depth=8,random_state=42,n_jobs=1)}
    scores={}
    for name,model in models.items():
        pipe=make_pipeline(pre,model)
        scores[name]=float(cross_val_score(pipe,a,c,cv=cv,scoring="f1_weighted" if classification else "neg_mean_absolute_error",error_score="raise").mean())
    winner=max((n for n in scores if n!="baseline"),key=scores.get)
    results={}
    for name in ("baseline",winner):
        pipe=make_pipeline(pre,models[name]).fit(a,c)
        p=pipe.predict(b)
        if classification:
            precision,recall,f1,_=precision_recall_fscore_support(d,p,average="weighted",zero_division=0)
            labels=sorted(y.unique())
            metrics=dict(accuracy=accuracy_score(d,p),precision=precision,recall=recall,f1=f1,labels=labels,confusion=confusion_matrix(d,p,labels=labels).tolist())
        else:
            metrics=dict(mae=mean_absolute_error(d,p),rmse=float(np.sqrt(mean_squared_error(d,p))),r2=r2_score(d,p))
        results[name]={"metrics":metrics,"predictions":[{"actual":v,"predicted":w} for v,w in zip(d.tolist(),p.tolist())]}
    return {"selected":winner,"cv_scores":scores,"cv_metric":"weighted F1" if classification else "negative MAE","train_rows":len(a),"test_rows":len(b),"results":results}
