"""共用單月排序指標。分數越高越優先，同分按 customer_id 升冪。"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def ranking_metrics(y_true, y_score, customer_id):
    """輸入同一快照、依列位置對齊的標籤、分數及顧客 ID。"""
    y = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    ids = np.asarray(customer_id)
    if y.ndim != 1 or y.shape != scores.shape or y.shape != ids.shape:
        raise ValueError("標籤、分數與顧客 ID 須為等長的一維陣列")
    if not np.array_equal(np.unique(y), [0, 1]) or not np.isfinite(scores).all():
        raise ValueError("評估需要兩類 0/1 標籤及有限分數")
    if len(np.unique(ids)) != len(y):
        raise ValueError("每月每位顧客只能有一筆分數")
    k = (len(y) + 9) // 10
    top = np.lexsort((ids, -scores))[:k]
    hits = int(y[top].sum())
    return {
        "lift_at_10": (hits / k) / y.mean(),
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "precision_at_10": hits / k,
        "recall_at_10": hits / y.sum(),
    }
