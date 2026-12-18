# OncoExplain AI
### Explainable machine-learning classification and inference service

OncoExplain AI is an educational end-to-end ML engineering project that classifies historical breast tumour samples from the Wisconsin Diagnostic Breast Cancer dataset. It compares candidate classifiers, calibrates predicted scores, tunes a benchmark-specific classification threshold, exposes inference through FastAPI, and explains individual predictions in a browser interface.

**This is a research benchmark demonstration, not a medical device, clinical decision-support tool or personal health service. Do not enter personal medical data.**

## Quick start (Windows, PowerShell or VS Code terminal)

Install Python 3.11 or 3.12, extract this ZIP and open the extracted `OncoExplainAI` folder in VS Code. Open a terminal there:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

If Python 3.11 is installed instead, substitute `py -3.11`. If the Python launcher is unavailable, try `python -m venv .venv`.
Open **http://127.0.0.1:8000** in a browser. Interactive API docs: **http://127.0.0.1:8000/docs**.
Stop the server with Ctrl+C. Re-running training creates the model and metrics locally (no dataset download or API key needed).

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Architecture

```mermaid
flowchart LR
 A[WDBC dataset] --> B[Stratified train / validation / test]
 B --> C[5-fold CV on training]
 C --> D[Select by ROC-AUC]
 D --> E[CV sigmoid calibration on training]
 E --> F[Threshold selection on validation]
 F --> G[Final held-out test evaluation]
 G --> H[Serialized model + metadata]
 H --> I[FastAPI inference]
 I --> J[Browser demo]
 I --> K[Local perturbation explanation + review flags]
```

- **ML:** Logistic Regression (scaled), Random Forest, Gradient Boosting; stratified five-fold CV.
- **Calibration:** Sigmoid calibration using training-only CV. Calibration aims to improve score reliability, not discrimination; clinical calibration cannot be inferred from this dataset.
- **Threshold:** On the separate validation split, maximize specificity subject to sensitivity ≥95% over a 0.01-step grid. This is an experimental policy, not clinical guidance.
- **Review rules:** Flag scores within ±0.10 of the chosen threshold or any measurement outside the observed training range. This heuristic is not a formal uncertainty estimate or validated out-of-distribution detector.
- **Explanation:** Replace one measurement at a time with its training median and recompute the score. The signed difference is local model sensitivity, not SHAP, causality, or attribution proof. Correlation can make perturbations unrealistic.
- **Serving:** Validated JSON prediction requests, health endpoint, model metadata and interactive example UI.
- **Reproducibility:** Fixed seed 42; train-only preprocessing and calibration; held-out test excluded from model/threshold selection.

## Data

The WDBC dataset is bundled with scikit-learn. It has 569 samples (357 benign, 212 malignant), 30 continuous diagnostic measurements and no missing values. Measurements describe cell nuclei in digitized FNA images. Positive class = malignant (1); benign = 0. The original scikit-learn label encoding is reversed explicitly in train.py.

Split: 398 training, 85 validation, 86 test. Dataset citation:
Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. DOI: [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). CC BY 4.0.

## Results from the included run

| Candidate | Training CV mean ROC-AUC |
|---|---:|
| Logistic Regression | 0.9926 |
| Gradient Boosting | 0.9864 |
| Random Forest | 0.9849 |

The selected Logistic Regression model was calibrated, with a separate validation-selected decision threshold of 0.34. Test-set results (positive class = malignant):

| Metric | Default threshold 0.50 | Validation-selected threshold 0.34 |
|---|---:|---:|
| Accuracy | 97.67% | 98.84% |
| Sensitivity | 93.75% | 100.00% |
| Specificity | 100.00% | 98.15% |
| Precision | 100.00% | 96.97% |
| F1 | 0.9677 | 0.9846 |
| ROC-AUC | 0.9988 | 0.9988 |

ROC-AUC is independent of the decision threshold. Confusion matrix at 0.34: 53 TN, 1 FP, 0 FN, 32 TP. The heuristic review policy flagged 7/86 held-out samples; coverage was 79/86 (91.86%), with no errors among those 79 samples in this particular split. This result is descriptive and statistically uncertain, not evidence that the policy is safe.

![Held-out evaluation](artifacts/evaluation.png)

## API

| Endpoint | Method | Purpose |
|---|---|---|
| / | GET | Interactive demo |
| /health | GET | Model loading/status |
| /api/metrics | GET | Training comparison, thresholds and held-out metrics |
| /api/examples | GET | Three selected benchmark examples |
| /api/predict | POST | Input validation, prediction, local explanation, review flags |
| /docs | GET | OpenAPI documentation |

Python API example (server must be running; only standard library):
```python
import json
import urllib.request

base = "http://127.0.0.1:8000"
with urllib.request.urlopen(base + "/api/examples") as r:
    sample = json.load(r)[0]["features"]
req = urllib.request.Request(
    base + "/api/predict",
    data=json.dumps({"features": sample}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as r:
    print(json.load(r))
```

## Code structure

```
OncoExplainAI/
  train.py          # preprocessing, model comparison, calibration, evaluation
  inference.py      # model reuse, data validation, local explanations, review flags
  app.py            # REST API
  static/index.html # browser UI
  artifacts/        # trained model, metrics, charts and benchmark demo examples
  tests/            # five automated inference checks
  requirements.txt  # tested dependency versions
  README.md
  INTERVIEW_GUIDE.md
```

Never load joblib artifacts from an untrusted source. If versions differ, retrain using train.py rather than relying on serialized model compatibility.

## Limitations and next steps

- Small historical, single-benchmark dataset; no prospective or external validation, fairness assessment, patient-level demographics or deployment on real patients.
- Input measurements are already extracted; this is not breast-image analysis or deep learning.
- Selection and threshold estimates depend on a single fixed split; report bootstrap confidence intervals and nested CV in future work.
- Calibration curve uses only 86 test cases and five bins; do not overinterpret.
- The model is served locally only. Production deployment would require authentication, monitoring, audit logs, artifact security, infrastructure testing, governance and independent clinical validation.
