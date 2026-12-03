import numpy as np
import pandas as pd
from numba import njit

from src.variables import construir_variables, TRANSACCION, CATEGORICAS, HISTORIAL

SEG_DIA = 86_400

@njit(cache=True)
def _distintos_en_ventana(lo, hi, prv):
    """Pares distintos con alguna aparición en [lo[p], hi[p]), con hi[p] = inicio del día de p."""
    n = len(lo)
    arbol = np.zeros(n + 1, np.int32)
    out = np.zeros(n, np.int32)
    for p in range(n):
        if hi[p] == p:                       # primer elemento del día de esa cuenta: se consulta aquí
            s = 0
            i = p
            while i > 0:
                s += arbol[i]
                i -= i & (-i)
            i = lo[p]
            while i > 0:
                s -= arbol[i]
                i -= i & (-i)
            out[p] = s
        else:
            out[p] = out[hi[p]]              # mismas marcas que al empezar el día
        if prv[p] >= 0:
            i = prv[p] + 1
            while i <= n:
                arbol[i] -= 1
                i += i & (-i)
        i = p + 1
        while i <= n:
            arbol[i] += 1
            i += i & (-i)
    return out

def _lado(cuenta, contra, seg, dia, monto, K):
    n = len(cuenta)
    c = pd.factorize(cuenta)[0].astype(np.int64)
    o = pd.factorize(contra)[0].astype(np.int64)

    orden = np.argsort((c << 32) | seg, kind="stable")
    c_s, dia_s = c[orden], dia[orden]
    clave = (c_s << 32) | dia_s                                  # no decreciente: cuenta y luego día
    lo = np.searchsorted(clave, (c_s << 32) | np.maximum(dia_s - K, 0), side="left")   # primer día de la ventana
    hi = np.searchsorted(clave, clave, side="left")                                    # inicio del día actual

    par_s = (c * (o.max() + 1) + o)[orden]
    o2 = np.argsort(par_s, kind="stable")
    igual = par_s[o2[1:]] == par_s[o2[:-1]]
    prv = np.full(n, -1, np.int64)
    prv[o2[1:][igual]] = o2[:-1][igual]

    n_prev = hi - lo
    csum = np.concatenate([[0.0], np.cumsum(monto[orden])])
    media = np.where(n_prev > 0, (csum[hi] - csum[lo]) / np.maximum(n_prev, 1), np.nan)
    dist = _distintos_en_ventana(lo.astype(np.int64), hi.astype(np.int64), prv)
    dias = dia_s - dia_s[lo] + 1                                 # sin previas, lo == hi y da 1

    salida = {}
    for nombre, v in [("n", n_prev.astype(np.int64)), ("media", media),
                      ("distintos", dist.astype(np.int64)), ("dias", dias.astype(np.int64))]:
        a = np.empty(n, dtype=v.dtype); a[orden] = v; salida[nombre] = a
    return salida

GRADOS = ["s_in_n", "r_out_n"]

def _grado_cruzado(consulta, eventos, dia, K):
    """Para cada transacción i: cuántas transacciones de los K días anteriores tienen eventos[j] == consulta[i]."""
    n = len(consulta)
    ids = pd.factorize(np.concatenate([consulta, eventos]))[0].astype(np.int64)
    q, e = ids[:n], ids[n:]
    clave_e = np.sort((e << 32) | dia)
    lo = np.searchsorted(clave_e, (q << 32) | np.maximum(dia - K, 0), side="left")
    hi = np.searchsorted(clave_e, (q << 32) | dia, side="left")
    return (hi - lo).astype(np.int64)

def construir_variables_ventana(df, K, base=None):
    """df ordenado por ts (de cargar()). base: X ya construido, para reutilizar las columnas no históricas."""
    if base is None:
        base = construir_variables(df)
    seg = (df["ts"] - df["ts"].min()).dt.total_seconds().to_numpy().astype(np.int64)
    d = df["ts"].dt.normalize()
    dia = (d - d.min()).dt.days.to_numpy().astype(np.int64)
    monto = df["Amount"].to_numpy(np.float64)
    emisor, receptor = df["Sender_account"].to_numpy(), df["Receiver_account"].to_numpy()

    X = base[TRANSACCION + CATEGORICAS].copy()
    s = _lado(emisor, receptor, seg, dia, monto, K)
    r = _lado(receptor, emisor, seg, dia, monto, K)
    X["s_n_prev"], X["s_mean_prev"], X["s_dest_prev"], X["s_dias"] = s["n"], s["media"], s["distintos"], s["dias"]
    X["s_tasa"] = s["n"] / s["dias"]
    X["ratio_monto"] = monto / s["media"]
    X["r_n_prev"], X["r_orig_prev"], X["r_dias"] = r["n"], r["distintos"], r["dias"]
    X["r_tasa"] = r["n"] / r["dias"]
    X["s_in_n"] = _grado_cruzado(emisor, receptor, dia, K)     # cuántas veces recibió el emisor
    X["r_out_n"] = _grado_cruzado(receptor, emisor, dia, K)    # cuántas veces envió el receptor
    return X[TRANSACCION + CATEGORICAS + HISTORIAL + GRADOS]