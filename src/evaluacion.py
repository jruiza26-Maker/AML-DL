import numpy as np, pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.metrics import average_precision_score, precision_recall_curve

def umbral_f1(y_val, p_val):
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return thr[np.argmax(f1[:-1])]

def evaluar(y, p, umbral):
    y = np.asarray(y); pred = np.asarray(p) >= umbral
    tp = (pred & (y == 1)).sum()
    return {"pr_auc": average_precision_score(y, p),
            "precision": tp / max(pred.sum(), 1),
            "recall": tp / (y == 1).sum(),
            "alertas": int(pred.sum())}

def registrar(config, semilla, metricas, ruta="results/runs.csv"):
    fila = pd.DataFrame([{**config, "semilla": semilla, **metricas,
                          "fecha": datetime.now().isoformat(timespec="seconds")}])
    if Path(ruta).exists():
        fila = pd.concat([pd.read_csv(ruta), fila], ignore_index=True)
    fila.to_csv(ruta, index=False)