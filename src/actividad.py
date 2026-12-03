import numpy as np

def matrices_actividad(src, dst, dia, n_nodos, n_dias):
    """Conteos diarios por cuenta: enviadas y recibidas, matrices (n_nodos, n_dias) en uint16."""
    salida = np.bincount(src * n_dias + dia, minlength=n_nodos * n_dias).reshape(n_nodos, n_dias)
    entrada = np.bincount(dst * n_dias + dia, minlength=n_nodos * n_dias).reshape(n_nodos, n_dias)
    return np.minimum(salida, 65535).astype(np.uint16), np.minimum(entrada, 65535).astype(np.uint16)

def ventana_actividad(salida, entrada, u, v, d, K):
    """Para cada transacción (emisor u, receptor v, día d): series de los K días anteriores, (B, 4, K).
    Canales: enviadas de u, recibidas de u, enviadas de v, recibidas de v. Los días anteriores al inicio valen 0."""
    cols = d[:, None] + np.arange(-K, 0)[None, :]             # días d-K .. d-1: nunca el día d
    ok = cols >= 0
    cols = np.where(ok, cols, 0)
    canales = [salida[u[:, None], cols], entrada[u[:, None], cols],
               salida[v[:, None], cols], entrada[v[:, None], cols]]
    return np.stack([c * ok for c in canales], axis=1)