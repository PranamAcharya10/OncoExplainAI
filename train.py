"""Reproducible model training and evaluation. Run: python train.py"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, brier_score_loss)
from sklearn import __version__ as sklearn_version
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from sklearn.calibration import CalibrationDisplay

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
SEED = 42

def measurements(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(roc_auc=float(roc_auc_score(y,p)), average_precision=float(average_precision_score(y,p)),
        accuracy=float(accuracy_score(y,pred)), precision=float(precision_score(y,pred,zero_division=0)),
        sensitivity=float(recall_score(y,pred)), specificity=float(tn/(tn+fp)), f1=float(f1_score(y,pred)),
        brier=float(brier_score_loss(y,p)), confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]])

def train():
    OUT.mkdir(exist_ok=True)
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, (data.target == 0).astype(int)  # positive = malignant
    # 70% training; 15% threshold validation; 15% untouched final test.
    X_train, X_rest,y_train,y_rest = train_test_split(X,y,test_size=.30,stratify=y,random_state=SEED)
    X_val,X_test,y_val,y_test = train_test_split(X_rest,y_rest,test_size=.50,stratify=y_rest,random_state=SEED)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    candidates={
        "Logistic regression": make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=200,min_samples_leaf=2,random_state=SEED,n_jobs=1),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=100,random_state=SEED),
    }
    rows=[]
    for name,model in candidates.items():
        scores=cross_validate(model,X_train,y_train,cv=cv,scoring=["roc_auc","average_precision","recall","f1"])
        rows.append({"model":name,**{k:float(np.mean(scores["test_"+k])) for k in ["roc_auc","average_precision","recall","f1"]},
                     "roc_auc_std":float(np.std(scores["test_roc_auc"]))})
    rows.sort(key=lambda v:v["roc_auc"],reverse=True)
    best=rows[0]["model"]
    # Calibration uses only the training split via internal CV.
    model=CalibratedClassifierCV(candidates[best],method="sigmoid",cv=cv)
    model.fit(X_train,y_train)
    val_p=model.predict_proba(X_val)[:,1]
    # Research policy: among thresholds with validation sensitivity >=95%, maximize specificity.
    options=[]
    for t in np.linspace(.01,.99,99):
        m=measurements(y_val,val_p,float(t))
        if m["sensitivity"]>=.95:
            options.append((m["specificity"],m["sensitivity"],float(t)))
    threshold=max(options)[2] if options else .01
    test_p=model.predict_proba(X_test)[:,1]
    test_metrics=measurements(y_test,test_p,threshold)
    band=.10
    low=max(0,threshold-band); high=min(1,threshold+band)
    # Independent range check: identical rule used in inference.
    min_train=X_train.min(); max_train=X_train.max()
    range_flag=((X_test<min_train)|(X_test>max_train)).any(axis=1).to_numpy()
    defer=((test_p>=low)&(test_p<=high))|range_flag
    auto=~defer
    selective={"deferred":int(defer.sum()),"coverage":float(auto.mean()),
               "covered_accuracy":float(accuracy_score(y_test.to_numpy()[auto],(test_p[auto]>=threshold).astype(int))) if auto.any() else None}
    metrics={"dataset":{"total":len(X),"features":X.shape[1],"malignant":int(y.sum()),"benign":int((1-y).sum()),
                        "train":len(X_train),"validation":len(X_val),"test":len(X_test)},
             "selected_model":best,"candidate_cv":rows,"threshold":float(threshold),"review_band":[float(low),float(high)],
             "validation":measurements(y_val,val_p,threshold),"test":test_metrics,
             "test_default_threshold":measurements(y_test,test_p,.5),"selective_test":selective,"seed":SEED,
             "sklearn_version":sklearn_version}
    bundle={"model":model,"features":list(X.columns),"medians":X_train.median().to_dict(),
            "minimum":min_train.to_dict(),"maximum":max_train.to_dict(),
            "threshold":float(threshold),"review_band":[float(low),float(high)],"metrics":metrics}
    joblib.dump(bundle,OUT/"model.joblib",compress=3)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    pd.DataFrame(rows).to_csv(OUT/"model_comparison.csv",index=False)
    # Three held-out examples: clear benign, clear malignant and closest to decision threshold.
    # For demonstration only; these are selected examples, not independent evaluation.
    idxs=[int(np.argmin(test_p)),int(np.argmax(test_p)),int(np.argmin(np.abs(test_p-threshold)))]
    cases=[]
    for label,i in zip(["Low-score example","High-score example","Borderline example"],idxs):
        cases.append({"name":label,"features":X_test.iloc[i].to_dict(),
                      "actual_label":"Malignant" if y_test.iloc[i] else "Benign"})
    (OUT/"demo_cases.json").write_text(json.dumps(cases,indent=2))
    fig,ax=plt.subplots(2,2,figsize=(10,8))
    RocCurveDisplay.from_predictions(y_test,test_p,ax=ax[0,0],name=best)
    PrecisionRecallDisplay.from_predictions(y_test,test_p,ax=ax[0,1],name=best)
    ConfusionMatrixDisplay.from_predictions(y_test,test_p>=threshold,display_labels=["Benign","Malignant"],ax=ax[1,0],colorbar=False,cmap="Blues")
    CalibrationDisplay.from_predictions(y_test,test_p,n_bins=5,ax=ax[1,1],name=best)
    fig.suptitle("OncoExplain AI | Held-out benchmark evaluation",fontsize=15)
    fig.tight_layout(); fig.savefig(OUT/"evaluation.png",dpi=140); plt.close(fig)
    print(json.dumps(metrics,indent=2))

if __name__=="__main__":
    train()
