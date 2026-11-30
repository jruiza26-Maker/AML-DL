import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluacion import umbral_f1, evaluar, registrar
from src.modelos.xgb import entrenar_xgb


def correr(X, y, cols, split, nombre, semilla=0):
    masks = {k: (split == k) for k in ["train", "val", "test"]}
    m = entrenar_xgb(X.loc[masks["train"], cols], y[masks["train"]],
                     X.loc[masks["val"], cols], y[masks["val"]])
    p = {k: m.predict_proba(X.loc[mk, cols])[:, 1] for k, mk in masks.items()}
    u = umbral_f1(y[masks["val"]], p["val"])
    for k, mk in masks.items():
        r = evaluar(y[mk], p[k], u)
        r.update(conjunto=k, prevalencia=y[mk].mean())
        registrar({"fase": 1, "modelo": "xgb", "particion": nombre}, semilla, r)
        print(f"{nombre:9s} s={semilla} {k:5s} PR-AUC={r['pr_auc']:.3f}  prev={r['prevalencia']:.5f}")


def pr_auc_por_mes(X, y, cols, mes, split, nombre):
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    m = entrenar_xgb(X.loc[tr, cols], y[tr], X.loc[va, cols], y[va])
    t = pd.DataFrame({"y": y[te], "p": m.predict_proba(X.loc[te, cols])[:, 1],
                      "mes": mes[te]})
    filas = []
    for per, g in t.groupby("mes"):
        filas.append({"particion": nombre, "mes": str(per),
                      "pr_auc": average_precision_score(g["y"], g["p"]),
                      "n_lavado": int(g["y"].sum()), "prev": g["y"].mean()})
    return pd.DataFrame(filas)
