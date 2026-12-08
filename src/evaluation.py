from sklearn import metrics as m
from .calibration import ece


def scores(y, p, threshold=.5, bins=10):
    labels = p >= threshold
    precision, recall, _ = m.precision_recall_curve(y, p)
    return dict(accuracy=m.accuracy_score(y, labels),
                precision=m.precision_score(y, labels, zero_division=0),
                recall=m.recall_score(y, labels, zero_division=0),
                f1=m.f1_score(y, labels, zero_division=0),
                roc_auc=m.roc_auc_score(y, p), pr_auc=m.auc(recall, precision),
                average_precision=m.average_precision_score(y, p),
                brier=m.brier_score_loss(y, p), nll=m.log_loss(y, p, labels=[0,1]),
                ece=ece(y,p,bins))
