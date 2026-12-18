"""Reusable prediction and transparent local sensitivity explanation."""
from pathlib import Path
import math
import joblib
import pandas as pd

ROOT=Path(__file__).resolve().parent

def load_bundle():
    return joblib.load(ROOT/"artifacts"/"model.joblib")

def predict(bundle, features):
    expected=bundle["features"]
    missing=sorted(set(expected)-set(features))
    extra=sorted(set(features)-set(expected))
    if missing or extra:
        raise ValueError(f"Feature mismatch. Missing: {missing}; unexpected: {extra}")
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in features.values()):
        raise ValueError("All measurements must be finite numeric values.")
    x=pd.DataFrame([{k:float(features[k]) for k in expected}],columns=expected)
    out_of_range=[f for f in expected if not bundle["minimum"][f]<=features[f]<=bundle["maximum"][f]]
    model=bundle["model"]
    p=float(model.predict_proba(x)[0,1])
    low,high=bundle["review_band"]
    reasons=[]
    if low<=p<=high: reasons.append("Score is near the experimental decision threshold.")
    if out_of_range: reasons.append("At least one input is outside its observed training range.")
    # Replace each measurement separately with its training median; difference in prediction score.
    # This is a one-variable perturbation, not SHAP or a causal effect.
    perturb=pd.concat([x]*len(expected),ignore_index=True)
    for i,f in enumerate(expected): perturb.loc[i,f]=bundle["medians"][f]
    perturbed=model.predict_proba(perturb)[:,1]
    factors=sorted([{"feature":f,"value":float(features[f]),"training_median":float(bundle["medians"][f]),
                     "score_delta":float(p-q)} for f,q in zip(expected,perturbed)],key=lambda d:abs(d["score_delta"]),reverse=True)
    return {"malignant_score":p,"threshold":bundle["threshold"],
        "benchmark_prediction":"Malignant" if p>=bundle["threshold"] else "Benign",
        "status":"Review suggested" if reasons else "Within demo policy",
        "review_reasons":reasons,"out_of_range":out_of_range,"factors":factors[:8]}
