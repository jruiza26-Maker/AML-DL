import numpy as np, pandas as pd
from src.variables import TRANSACCION, CATEGORICAS, HISTORIAL

LOG = ["s_n_prev", "s_mean_prev", "s_dest_prev", "s_dias", "s_tasa",
       "r_n_prev", "r_orig_prev", "r_dias", "r_tasa", "ratio_monto"]

class Preprocesador:
    def _numericas(self, X):
        num = X[TRANSACCION + HISTORIAL].astype("float64")
        num[LOG] = np.log1p(num[LOG])
        return num

    def ajustar(self, X_train):                    # solo con train
        num = self._numericas(X_train)
        self.media, self.desv = num.mean(), num.std().replace(0, 1)
        return self

    def transformar(self, X):
        num = ((self._numericas(X) - self.media) / self.desv).fillna(0)
        cat = pd.get_dummies(X[CATEGORICAS], dtype="float32")
        return np.hstack([num.to_numpy("float32"), cat.to_numpy("float32")])