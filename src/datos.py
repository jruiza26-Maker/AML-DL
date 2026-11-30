import pandas as pd

TRAIN_FIN = pd.Timestamp("2023-04-30")
VAL_FIN   = pd.Timestamp("2023-06-30")
PROHIBIDAS = ["Laundering_type", "Sender_account", "Receiver_account"]

def cargar(ruta="data/SAML-D.csv"):
    df = pd.read_csv(ruta)
    df["ts"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    return df.sort_values("ts", kind="stable").reset_index(drop=True)

def particion(df):
    dia = df["ts"].dt.normalize()
    split = pd.Series("test", index=df.index)
    split[dia <= VAL_FIN] = "val"
    split[dia <= TRAIN_FIN] = "train"
    return split

def particion_aleatoria(df, semilla=0):
    """Mismos tamaños que la temporal, pero filas repartidas al azar."""
    temporal = particion(df)
    return pd.Series(temporal.sample(frac=1, random_state=semilla).to_numpy(),
                     index=df.index)