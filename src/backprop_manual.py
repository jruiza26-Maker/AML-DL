import numpy as np

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def forward(X, y, p):
    A1 = X @ p["W1"].T + p["b1"]                 # (N, H)
    H = np.maximum(A1, 0)                        # (N, H)
    z = H @ p["w2"] + p["b2"]                    # (N,)
    L = np.mean(np.logaddexp(0, z) - y * z)      # log(1+e^z) estable
    return L, (X, y, A1, H, z)

def backward(cache, p):
    X, y, A1, H, z = cache
    dz = (sigmoide(z) - y) / len(y)              # (N,)
    dw2 = H.T @ dz                               # (H,)
    db2 = dz.sum()
    dH = np.outer(dz, p["w2"])                   # (N, H)
    dA1 = dH * (A1 > 0)                          # (N, H)
    dW1 = dA1.T @ X                              # (H, d)
    db1 = dA1.sum(axis=0)                        # (H,)
    return {"W1": dW1, "b1": db1, "w2": dw2, "b2": db2}