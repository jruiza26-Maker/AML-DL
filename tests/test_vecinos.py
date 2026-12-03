import numpy as np, pandas as pd, pytest
from src.datos import cargar
from src.vecinos import vecinos_ventana

@pytest.fixture(scope="module")
def datos():
    df = cargar().iloc[:1_500_000].reset_index(drop=True)
    n = len(df)
    ids = pd.factorize(np.concatenate([df["Sender_account"].to_numpy(),
                                       df["Receiver_account"].to_numpy()]))[0].astype(np.int64)
    d = df["ts"].dt.normalize()
    dia = (d - d.min()).dt.days.to_numpy().astype(np.int64)
    return ids[:n], ids[n:], dia, np.searchsorted(dia, np.arange(dia.max() + 2)), int(ids.max()) + 1

def test_vecinos_contra_fuerza_bruta(datos):
    src, dst, dia, day_start, n_nodos = datos
    K = 14
    V = vecinos_ventana(src, dst, dia, day_start, n_nodos, K)
    for i in np.random.default_rng(0).choice(np.arange(1_000_000, len(src)), size=40, replace=False):
        ctx = (dia >= dia[i] - K) & (dia < dia[i])
        s_c, t_c = src[ctx], dst[ctx]
        l_in = np.log1p(np.bincount(t_c, minlength=n_nodos))
        l_out = np.log1p(np.bincount(s_c, minlength=n_nodos))

        def medias(x):
            pred, suc = s_c[t_c == x], t_c[s_c == x]
            f = lambda a, l: l[a].mean() if len(a) else 0.0
            return [f(pred, l_in), f(pred, l_out), f(suc, l_in), f(suc, l_out)]

        assert np.allclose(V.iloc[i].to_numpy(), medias(src[i]) + medias(dst[i]), atol=1e-4), i