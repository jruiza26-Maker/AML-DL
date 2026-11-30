import pandas as pd
from src.datos import cargar, PROHIBIDAS
from src.variables import construir_variables

def test_sin_fuga():
    df = cargar("data/SAML-D.csv").iloc[:500_000]   # basta una porción
    corte = df["ts"].quantile(0.6)
    completo = construir_variables(df)
    pasado = df[df["ts"] < corte]
    truncado = construir_variables(pasado)
    pd.testing.assert_frame_equal(completo.loc[pasado.index], truncado,
                                  check_exact=False, rtol=1e-6)

def test_sin_columnas_prohibidas():
    df = cargar("data/SAML-D.csv").iloc[:10_000]
    X = construir_variables(df)
    assert not set(PROHIBIDAS) & set(X.columns)