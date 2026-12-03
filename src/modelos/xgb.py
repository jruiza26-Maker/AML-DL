import xgboost as xgb


def entrenar_xgb(X_tr, y_tr, X_va, y_va, semilla=0, spw=None):
    if spw is None:
        spw = (y_tr == 0).sum() / (y_tr == 1).sum()

    modelo = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.1,
        max_depth=6,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=semilla,
    )
    modelo.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=100)
    modelo.set_params(
        device="cpu"
    )  # evita el aviso "mismatched devices" al predecir
    return modelo
