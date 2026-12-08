import math
import numpy as np


def thresholds(p, y, level):
    """Split conformal par classe (Mondrian), cohérent avec le tirage stratifié."""
    q = []
    for label, prob in enumerate([1-p, p]):
        scores = np.sort(1-prob[np.asarray(y) == label])
        k = math.ceil((len(scores)+1)*level)
        q.append(scores[k-1] if 1 <= k <= len(scores) else np.inf)
    return np.asarray(q)


def predict_sets(p, q):
    return 1-np.column_stack([1-p, p]) <= q


def assess(sets, y):
    labels = np.asarray(y, dtype=int)
    covered = sets[np.arange(len(y)), labels]
    size = sets.sum(axis=1)
    return dict(coverage=covered.mean(), size=size.mean(), empty=(size==0).sum(),
                single=(size==1).sum(), both=(size==2).sum(),
                cover_0=covered[labels==0].mean(), cover_1=covered[labels==1].mean())
