import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

CS = (1e-4, 1e-3, 1e-2)


def balance(center, y):
    """Every centre x class cell gets equal total weight inside its centre, so centre carries no label information."""
    w = np.zeros(len(y))
    for c in np.unique(center):
        for k in (0, 1):
            m = (center == c) & (y == k)
            if m.any():
                w[m] = (center == c).sum() / 2 / m.sum()
    return w


def ridge(A, Y, K, seed):
    """Balanced logistic regression, strength by inner folds; fitted in the span of the training rows (exact for L2)."""
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A = (A - mu) / sd
    V = np.linalg.svd(A, full_matrices=False)[2]
    B = A @ V.T
    fit = lambda i, C: LogisticRegression(C=C, max_iter=3000).fit(
        B[i], Y[i], sample_weight=balance(K[i], Y[i])
    )
    S = {}
    cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(B, [f"{a}{b}" for a, b in zip(K, Y)]))
    for C in CS:
        q = np.zeros(len(Y))
        for a, b in cv:
            q[b] = fit(a, C).decision_function(B[b])
        S[C] = np.mean([roc_auc_score(Y[K == k], q[K == k]) for k in np.unique(K)])
    m = fit(np.arange(len(Y)), max(S, key=S.get))
    return mu, sd, m.coef_[0] @ V, m.intercept_[0]
