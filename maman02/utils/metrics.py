"""
metrics.py - classification metrics (cat/dog: dog = positive class = 1; breeds: one-vs-rest).
"""

from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize


def binary_metrics(p_dog, y, threshold=0.5):
    """p_dog: predicted P(dog) per image, y: 0 cat / 1 dog."""
    pred = (p_dog >= threshold).astype(int)
    return {
        "accuracy": skm.accuracy_score(y, pred),
        "precision": skm.precision_score(y, pred),
        "recall": skm.recall_score(y, pred),
        "f1": skm.f1_score(y, pred),
        "roc_auc": skm.roc_auc_score(y, p_dog),
        "average_precision": skm.average_precision_score(y, p_dog),
        # rows = true, columns = predicted, order cat, dog
        "confusion_matrix": skm.confusion_matrix(y, pred).tolist(),
        "n_test": int(len(y)),
    }


def multiclass_metrics(probs, y, n_classes):
    """probs: softmax output (n_images x n_classes), y: true class.
    ROC-AUC and AP are one-vs-rest: each class in turn is the positive one."""
    pred = probs.argmax(1)
    y_bin = label_binarize(y, classes=range(n_classes))
    out = {"accuracy": skm.accuracy_score(y, pred)}
    for avg in ("macro", "micro"):
        out[f"precision_{avg}"] = skm.precision_score(y, pred, average=avg, zero_division=0)
        out[f"recall_{avg}"] = skm.recall_score(y, pred, average=avg, zero_division=0)
        out[f"f1_{avg}"] = skm.f1_score(y, pred, average=avg, zero_division=0)
        out[f"roc_auc_{avg}"] = skm.roc_auc_score(y_bin, probs, average=avg)
        out[f"ap_{avg}"] = skm.average_precision_score(y_bin, probs, average=avg)
    out["n_test"] = int(len(y))
    return out


def per_class(probs, y, names):
    """Precision, recall, F1 and AP of every class."""
    pred = probs.argmax(1)
    p, r, f, n = skm.precision_recall_fscore_support(y, pred, labels=range(len(names)), zero_division=0)
    y_bin = label_binarize(y, classes=range(len(names)))
    ap = [skm.average_precision_score(y_bin[:, k], probs[:, k]) for k in range(len(names))]
    return [{"class": names[k], "precision": p[k], "recall": r[k], "f1": f[k],
             "ap": ap[k], "n_test": int(n[k])} for k in range(len(names))]
