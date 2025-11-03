#!/usr/bin/env python3
# Entrenamiento CV para problema de lluvia (sí/no) con aumento tabular.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, classification_report

BASE = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(BASE, "data", "rain_daily.csv")
RES  = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

FEATURES = ["month","temp_min","temp_max","humidity_mean","pressure_mean",
            "wind_speed_mean","cloud_cover_mean","dew_point"]
TARGET = "rain_tomorrow"

def augment_tabular(X_df, y, n_aug=1, noise_scale=0.05):
    num_cols = X_df.columns
    X = X_df.to_numpy(dtype=float)
    std = X.std(axis=0, ddof=0)
    std[std == 0] = 1.0
    X_aug_list = [X]
    y_aug_list = [y]
    for _ in range(n_aug):
        noise = np.random.normal(0, std*noise_scale, size=X.shape)
        X_aug = X + noise
        X_aug_list.append(X_aug)
        y_aug_list.append(y)
    X_stack = np.vstack(X_aug_list)
    y_stack = np.concatenate(y_aug_list)
    return pd.DataFrame(X_stack, columns=num_cols), y_stack

def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y = df[TARGET].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs, f1s, aucs = [], [], []
    all_true, all_pred, all_prob = [], [], []

    fold = 1
    for tr, te in skf.split(X, y):
        Xtr = X.iloc[tr].reset_index(drop=True)
        ytr = y[tr]
        Xte = X.iloc[te].reset_index(drop=True)
        yte = y[te]

        Xtr_aug, ytr_aug = augment_tabular(Xtr, ytr, n_aug=1, noise_scale=0.05)

        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000))])
        pipe.fit(Xtr_aug, ytr_aug)
        yhat = pipe.predict(Xte)
        ypr = pipe.predict_proba(Xte)[:,1]

        accs.append(accuracy_score(yte, yhat))
        f1s.append(f1_score(yte, yhat))
        try:
            aucs.append(roc_auc_score(yte, ypr))
        except ValueError:
            pass

        with open(os.path.join(RES, f"classification_report_fold{fold}.txt"), "w", encoding="utf-8") as fh:
            fh.write(classification_report(yte, yhat, target_names=["no-lluvia","lluvia"]))

        all_true.extend(yte.tolist()); all_pred.extend(yhat.tolist()); all_prob.extend(ypr.tolist())
        fold += 1

    with open(os.path.join(RES, "summary_metrics.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Evaluación lluvia – {datetime.now().isoformat()}\n")
        fh.write(f"Accuracy (media ± std): {np.mean(accs):.4f} ± {np.std(accs):.4f}\n")
        fh.write(f"F1 (media ± std): {np.mean(f1s):.4f} ± {np.std(f1s):.4f}\n")
        fh.write(f"ROC-AUC (media ± std): {np.nanmean(aucs):.4f} ± {np.nanstd(aucs):.4f}\n")

    # Confusion Matrix
    cm = confusion_matrix(all_true, all_pred, labels=[0,1])
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Matriz de confusión (OOF) – Lluvia")
    plt.colorbar()
    ticks = range(2)
    plt.xticks(ticks, ["no-lluvia","lluvia"])
    plt.yticks(ticks, ["no-lluvia","lluvia"])
    thr = cm.max()/2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thr else "black")
    plt.xlabel("Predicción"); plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(os.path.join(RES, "confusion_matrix_oof.png"))
    plt.close()

    # ROC Curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(all_true, all_prob)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.title("Curva ROC (OOF) – Lluvia")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.tight_layout()
    plt.savefig(os.path.join(RES, "roc_curve_oof.png"))
    plt.close()

    print("Listo. Resultados en:", RES)

if __name__ == "__main__":
    main()
