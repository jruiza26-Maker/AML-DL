import numpy as np, pandas as pd, pytest
from src.actividad import matrices_actividad, ventana_actividad

@pytest.fixture(scope="module")
def datos():
    df = pd.read_parquet("data/SAML-D.parquet", columns=["Date", "Time", "Sender_account", "Receiver_account"])
    df["ts"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y-%m-%d %H:%M:%S")
    df = df.sort_values("ts", kind="stable").iloc[:1_500_000].reset_index(drop=True)
    n = len(df)
    ids = pd.factorize(np.concatenate([df["Sender_account"].to_numpy(),
                                       df["Receiver_account"].to_numpy()]))[0].astype(np.int64)
    d = df["ts"].dt.normalize()
    dia = (d - d.min()).dt.days.to_numpy().astype(np.int64)
    return ids[:n], ids[n:], dia, int(ids.max()) + 1

def test_ventana_actividad_contra_fuerza_bruta(datos):
    src, dst, dia, n_nodos = datos
    K = 14
    salida, entrada = matrices_actividad(src, dst, dia, n_nodos, int(dia.max()) + 1)
    idx = np.random.default_rng(0).choice(len(src), 25, replace=False)
    W = ventana_actividad(salida, entrada, src[idx], dst[idx], dia[idx], K)
    for r, i in enumerate(idx):
        for j in range(K):
            dd = dia[i] - K + j
            esperado = [0, 0, 0, 0] if dd < 0 else [
                ((src == src[i]) & (dia == dd)).sum(), ((dst == src[i]) & (dia == dd)).sum(),
                ((src == dst[i]) & (dia == dd)).sum(), ((dst == dst[i]) & (dia == dd)).sum()]
            assert list(W[r, :, j]) == esperado, (i, j)