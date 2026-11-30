from pathlib import Path
import pandas as pd
from src.datos import cargar
from src.variables import construir_variables

CACHE = Path("cache")

def preparar(recalcular=False):
    f_df, f_X = CACHE / "df.parquet", CACHE / "X.parquet"
    if recalcular or not f_X.exists():
        CACHE.mkdir(exist_ok=True)
        df = cargar()
        X = construir_variables(df)
        df.to_parquet(f_df); X.to_parquet(f_X)
    return pd.read_parquet(f_df), pd.read_parquet(f_X)