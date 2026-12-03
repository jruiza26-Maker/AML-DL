import numpy as np

def tam_salida(n, k, padding=0, stride=1, dilatacion=1):
    """Longitud de salida: floor((n + 2p - d(k-1) - 1) / s) + 1."""
    return (n + 2 * padding - dilatacion * (k - 1) - 1) // stride + 1

def conv2d_manual(x, w, b=None, padding=0, stride=1, dilatacion=1):
    """x: (C_in, H, W); w: (C_out, C_in, kH, kW). Directamente la definición, con bucles."""
    C_in, H, W = x.shape
    C_out, _, kH, kW = w.shape
    xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    H_out = tam_salida(H, kH, padding, stride, dilatacion)
    W_out = tam_salida(W, kW, padding, stride, dilatacion)
    y = np.zeros((C_out, H_out, W_out))
    for o in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                s = 0.0
                for c in range(C_in):
                    for u in range(kH):
                        for v in range(kW):
                            s += w[o, c, u, v] * xp[c, i * stride + u * dilatacion, j * stride + v * dilatacion]
                y[o, i, j] = s + (b[o] if b is not None else 0.0)
    return y

def matriz_de_convolucion_1d(w, n, padding=0, stride=1, dilatacion=1):
    """Matriz M con conv(x) = M @ x para una señal 1D de longitud n: la convolución como capa lineal."""
    k = len(w)
    n_out = tam_salida(n, k, padding, stride, dilatacion)
    M = np.zeros((n_out, n))
    for i in range(n_out):
        for u in range(k):
            pos = i * stride + u * dilatacion - padding        # posición en la señal sin relleno
            if 0 <= pos < n:
                M[i, pos] += w[u]
    return M

def campo_receptivo(capas):
    """capas: lista de (kernel, stride, dilatacion). Campo receptivo de la salida respecto a la entrada."""
    r, salto = 1, 1
    for k, s, d in capas:
        r += d * (k - 1) * salto
        salto *= s
    return r