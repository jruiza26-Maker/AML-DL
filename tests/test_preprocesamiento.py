import numpy as np
from src.preparar import preparar
from src.datos import particion
from src.preprocesamiento import Preprocesador

df, X = preparar()
split = particion(df)
pre = Preprocesador().ajustar(X[split == "train"])
Z_tr = pre.transformar(X[split == "train"])
Z_te = pre.transformar(X[split == "test"])

print(Z_tr.shape, Z_te.shape, np.isnan(Z_te).sum())
print("media test de log s_n_prev estandarizado:", Z_te[:, 5].mean().round(2))
