# How certain is a diabetes risk estimate?

A comparison of Bayesian logistic regression in PyMC and L2-regularized logistic regression in scikit-learn. Both models classified **110 of 154 held-out cases correctly**. Their probability estimates scored almost identically, but individual risk intervals varied substantially.

![Bootstrap and posterior intervals for five held-out profiles](outputs/figures/intervalles.png)

## Findings

| Held-out metric | Classical | Bayesian |
| --- | ---: | ---: |
| ROC-AUC | 0.806 | 0.805 |
| Brier score | 0.1797 | 0.1796 |
| Negative log-likelihood | 0.5276 | 0.5264 |

The paired bootstrap interval for the Brier difference included zero. A selective prediction rule retained 124 cases and reduced the error rate from 28.6% to 24.2%. Under a simulated glucose measurement bias of +30 mg/dL, empirical coverage of the nominal 95% conformal sets fell from 93.5% to 87.7%.

## Experiment

- Stratified training, calibration and test partitions of 460, 154 and 154 participants. Imputation and scaling are fitted on training data.
- 500 bootstrap refits versus four NUTS chains and 4,000 retained posterior draws. Maximum R-hat was 1.0038, with zero divergences.
- Temperature scaling, class-conditional split conformal prediction and controlled measurement shifts are evaluated on a held-out test set.

[Scientific notebook](notebooks/diabetes_uncertainty.ipynb) · [Technical report in French](report/Rapport_Diabetes_Uncertainty.pdf) · [Evaluation tables](outputs/metrics) · [Model implementation](src/bayesian_model.py)

## Reproduce

Tested on Windows with Python 3.12 and CPU inference. From the repository directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe main.py --mode full --stage fit
.\.venv\Scripts\python.exe main.py --mode full --stage evaluate
.\.venv\Scripts\python.exe -m pytest -q
```

The first run retrieves the versioned OpenML dataset and checks its SHA-256 digest. After evaluation, launch the interactive explorer with `.venv\Scripts\python.exe -m streamlit run demo.py`. Use `--mode quick` with the training and evaluation commands for a smoke test.

## Scope and provenance

This academic study uses a historical cohort of women of Pima heritage and a single held-out split. Its results support a methodological comparison; clinical use would require independent validation. The repository provides aggregate findings and a [data provenance note](data/README.md), including the documented concerns about consent for redistribution of the historical dataset.
