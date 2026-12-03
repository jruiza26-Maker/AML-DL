import numpy as np, pandas as pd, pytest
from src.datos import cargar
from src.variables import construir_variables, HISTORIAL
from src.variables_ventana import construir_variables_ventana, GRADOS

@pytest.fixture(scope="module")
def df():
    return cargar().iloc[:1_500_000].reset_index(drop=True)     # ~50 días: una ventana de 14 sí recorta

def test_ventana_enorme_reproduce_el_acumulado(df):
    d = df.iloc[:300_000]
    ref = construir_variables(d)
    X = construir_variables_ventana(d, K=100_000, base=ref)
    f = d.assign(f=d["ts"].dt.normalize())
    primero_s = ~f.duplicated(["Sender_account", "f"]).to_numpy()
    primero_r = ~f.duplicated(["Receiver_account", "f"]).to_numpy()
    for c in ["s_n_prev", "s_mean_prev", "s_dest_prev", "s_dias", "s_tasa", "ratio_monto"]:
        assert np.allclose(X[c].to_numpy(float)[primero_s], ref[c].to_numpy(float)[primero_s],
                           rtol=1e-6, equal_nan=True), c
    for c in ["r_n_prev", "r_orig_prev", "r_dias", "r_tasa"]:
        assert np.allclose(X[c].to_numpy(float)[primero_r], ref[c].to_numpy(float)[primero_r],
                           rtol=1e-6, equal_nan=True), c

def test_sin_fuga(df):
    d, corte = df.iloc[:600_000], 450_000
    completo = construir_variables_ventana(d, K=7)
    parcial = construir_variables_ventana(d.iloc[:corte], K=7)
    cols = HISTORIAL + GRADOS
    pd.testing.assert_frame_equal(completo.iloc[:corte][cols].reset_index(drop=True),
                                  parcial[cols].reset_index(drop=True),
                                  check_exact=False, rtol=1e-6)

def test_contra_fuerza_bruta(df):
    K = 14
    X = construir_variables_ventana(df, K)
    seg = (df["ts"] - df["ts"].min()).dt.total_seconds().to_numpy()
    dia = (df["ts"].dt.normalize() - df["ts"].dt.normalize().min()).dt.days.to_numpy()
    em, re, mo = df["Sender_account"].to_numpy(), df["Receiver_account"].to_numpy(), df["Amount"].to_numpy()

    cand = np.flatnonzero((X["s_n_prev"].to_numpy() >= 3) | (X["r_n_prev"].to_numpy() >= 3)

                          | (X["s_in_n"].to_numpy() >= 2) | (X["r_out_n"].to_numpy() >= 2))
    cand = cand[cand > 1_000_000]
    assert len(cand) > 0
    for i in np.random.default_rng(0).choice(cand, size=min(150, len(cand)), replace=False):
        ven = (dia[:i] >= dia[i] - K) & (dia[:i] < dia[i])
        m = (em[:i] == em[i]) & ven
        assert X["s_n_prev"].iloc[i] == m.sum()
        assert X["s_dest_prev"].iloc[i] == len(np.unique(re[:i][m]))
        assert X["s_dias"].iloc[i] == (dia[i] - dia[:i][m][0] + 1 if m.any() else 1)
        if m.any():
            assert np.isclose(X["s_mean_prev"].iloc[i], mo[:i][m].mean())
        m = (re[:i] == re[i]) & ven
        assert X["r_n_prev"].iloc[i] == m.sum()
        assert X["r_orig_prev"].iloc[i] == len(np.unique(em[:i][m]))

        dias_ok = (dia >= dia[i] - K) & (dia < dia[i])
        assert X["s_in_n"].iloc[i] == ((re == em[i]) & dias_ok).sum()
        assert X["r_out_n"].iloc[i] == ((em == re[i]) & dias_ok).sum()
