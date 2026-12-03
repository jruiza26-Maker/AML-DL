import numpy as np
import pandas as pd

VECINOS = ["s_pred_in", "s_pred_out", "s_succ_in", "s_succ_out",
           "r_pred_in", "r_pred_out", "r_succ_in", "r_succ_out"]

def vecinos_ventana(src, dst, dia, day_start, n_nodos, K):
    """Medias de log1p(grado) de predecesores y sucesores de emisor y receptor,
    sobre el contexto de los K días anteriores (el mismo que ve el GNN)."""
    n = len(src)
    n_dias = len(day_start) - 1
    out = np.zeros((n, 8), np.float32)
    for d in range(n_dias):
        c, e = day_start[d], day_start[d + 1]
        if e == c:
            continue
        a = day_start[max(d - K, 0)]
        s_c, t_c = src[a:c], dst[a:c]                      # contexto: días d-K .. d-1
        indeg = np.bincount(t_c, minlength=n_nodos)
        outdeg = np.bincount(s_c, minlength=n_nodos)
        l_in, l_out = np.log1p(indeg), np.log1p(outdeg)
        d_in, d_out = np.maximum(indeg, 1), np.maximum(outdeg, 1)
        pred_in  = np.bincount(t_c, weights=l_in[s_c],  minlength=n_nodos) / d_in    # sobre aristas entrantes
        pred_out = np.bincount(t_c, weights=l_out[s_c], minlength=n_nodos) / d_in
        succ_in  = np.bincount(s_c, weights=l_in[t_c],  minlength=n_nodos) / d_out   # sobre aristas salientes
        succ_out = np.bincount(s_c, weights=l_out[t_c], minlength=n_nodos) / d_out
        u, v = src[c:e], dst[c:e]
        out[c:e] = np.stack([pred_in[u], pred_out[u], succ_in[u], succ_out[u],
                             pred_in[v], pred_out[v], succ_in[v], succ_out[v]], axis=1)
    return pd.DataFrame(out, columns=VECINOS)