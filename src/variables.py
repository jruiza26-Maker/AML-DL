import numpy as np
import pandas as pd

TRANSACCION = ["log_amount", "hour", "dow", "cruza_moneda", "cruza_pais"]
CATEGORICAS = ["Payment_type", "Payment_currency", "Received_currency",
               "Sender_bank_location", "Receiver_bank_location"]
HISTORIAL = ["s_n_prev", "s_mean_prev", "s_dest_prev", "s_dias", "s_tasa",
             "r_n_prev", "r_orig_prev", "r_dias", "r_tasa", "ratio_monto"]

def construir_variables(df):
    """df debe venir de cargar(): ordenado por ts. Solo usa filas anteriores."""
    X = pd.DataFrame(index=df.index)

    # --- de la transacción ---
    X["log_amount"] = np.log1p(df["Amount"])                         # SUPUESTO: log1p
    X["hour"] = df["ts"].dt.hour
    X["dow"] = df["ts"].dt.day_of_week
    X["cruza_moneda"] = (df["Payment_currency"] != df["Received_currency"]).astype(int)
    X["cruza_pais"] = (df["Sender_bank_location"] != df["Receiver_bank_location"]).astype(int)
    for c in CATEGORICAS:
        X[c] = df[c].astype("category")

    # primera vez que aparece el par (emisor, receptor)
    par_nuevo = (~df.duplicated(["Sender_account", "Receiver_account"])).astype("int64")

    # --- historial del emisor ---
    gs = df.groupby("Sender_account", sort=False)
    X["s_n_prev"] = gs.cumcount()
    suma_prev = gs["Amount"].cumsum() - df["Amount"]
    X["s_mean_prev"] = (suma_prev / X["s_n_prev"]).where(X["s_n_prev"] > 0)
    X["s_dest_prev"] = par_nuevo.groupby(df["Sender_account"]).cumsum() - par_nuevo
    X["s_dias"] = (df["ts"] - gs["ts"].transform("first")).dt.total_seconds() / 86400
    X["s_tasa"] = X["s_n_prev"] / (X["s_dias"] + 1)                  # SUPUESTO
    X["ratio_monto"] = df["Amount"] / X["s_mean_prev"]               # SUPUESTO

    # --- historial del receptor ---
    gr = df.groupby("Receiver_account", sort=False)
    X["r_n_prev"] = gr.cumcount()
    X["r_orig_prev"] = par_nuevo.groupby(df["Receiver_account"]).cumsum() - par_nuevo
    X["r_dias"] = (df["ts"] - gr["ts"].transform("first")).dt.total_seconds() / 86400
    X["r_tasa"] = X["r_n_prev"] / (X["r_dias"] + 1)                  # SUPUESTO
    return X