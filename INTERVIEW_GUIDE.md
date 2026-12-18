# Interview guide: OncoExplain AI

## Before adding to your résumé
Run the project yourself; inspect train.py and inference.py; try every demo example, edit an input, open the API docs, rerun the tests. Be honest about AI assistance and do not claim clinical deployment or invent additional metrics.

Suggested project summary once you have reproduced and understood it:
"OncoExplain AI | Python, scikit-learn, FastAPI
- Developed and validated an explainable ML classification pipeline comparing Logistic Regression, Random Forest and Gradient Boosting on 569 WDBC samples; achieved 98.84% test accuracy and 0.9988 ROC-AUC on an 86-sample held-out split.
- Implemented calibrated inference, validation-based threshold tuning, per-feature perturbation explanations, and a FastAPI service with an interactive demo and input-range review flags."

## 60-second pitch
I wanted to go beyond building a classifier in a notebook and create a reproducible ML system. I used the WDBC dataset with 30 numerical features. I used stratified splitting to separate training, threshold validation and testing. I compared three models through five-fold cross-validation; Logistic Regression performed best by ROC-AUC. I calibrated its scores using training-only cross-validation and selected a decision threshold on a separate validation set. On 86 held-out samples I observed 98.84% accuracy and ROC-AUC 0.9988. I served predictions through FastAPI, provided per-sample sensitivity explanations and flagged ambiguous or out-of-range inputs. It is an educational benchmark, not a clinical diagnostic system.

## Questions
1. **Why Logistic Regression?** It had the highest average ROC-AUC in CV. On small, reasonably separable tabular datasets, a regularized linear boundary can generalize well. We did not prove why it won; outcomes depend on model tuning and data.
2. **Why separate validation and test sets?** Validation tunes the threshold, while test estimates generalization without influencing model decisions.
3. **Why standardization?** Features differ greatly in units and scale. Scaling supports stable optimization and regularization for Logistic Regression. It is inside the pipeline to avoid data leakage. Tree ensembles do not require scaling.
4. **ROC-AUC?** It measures how well the model ranks malignant examples above benign ones across thresholds. Accuracy is threshold-dependent.
5. **Sensitivity and specificity?** TP/(TP+FN) and TN/(TN+FP). At 0.34, the test matrix was 53 TN, 1 FP, 0 FN, 32 TP.
6. **Why change threshold?** An illustrative validation policy favored sensitivity while seeking high specificity. Lowering a threshold can increase positives, trading false negatives against false positives. It has not been clinically validated.
7. **What is score calibration?** A calibration mapping fitted through training CV makes probabilities more interpretable on similar data. Sigmoid fits a logistic mapping from uncalibrated scores. Brier score is mean squared probability error.
8. **How does local explanation work?** Replace each feature one at a time with its train median and calculate the score difference; rank absolute changes. This is an explainable perturbation, not SHAP or a causal relationship. Correlation makes some perturbations unrealistic.
9. **How are uncertain predictions handled?** A heuristic score band around the threshold and a marginal train-range check send a review flag. It is not Bayesian uncertainty or a guarantee of safety.
10. **What is FastAPI?** A Python web framework that exposes model inference via HTTP POST and automatically documents the contract with OpenAPI.
11. **What is overfitting/leakage?** The model may learn noise; leakage occurs when unavailable target-related information or data from validation/test influences training. We split first, scale inside CV, calibrate on training only and tune the threshold on validation only.
12. **Limitations?** 569 historical samples, one benchmark, no external evaluation, no fairness assessment, no clinical deployment. The model learns from precomputed measurements, not raw medical images.
13. **Next steps?** External validation, confidence intervals and nested CV; stronger shift detection; monitoring and secure deployment; clinical governance if ever pursued for real use.

## Demo order (2 minutes)
- Open the homepage and point out the dataset and research-only notice.
- Show the 3-model table and held-out evaluation plots.
- Select low-score and high-score benchmark examples; inspect the output and sensitivity factors.
- Select the borderline example; show the decision threshold and review policy.
- Open /docs, expand POST /api/predict, explain the 30-feature JSON.
- Show the reproducible training script and tests.
