import numpy as np, torch
import torch.nn.functional as F
from src.backprop_manual import forward, backward

def _datos(N=256, d=84, H=64, semilla=0):
    rng = np.random.default_rng(semilla)
    X = rng.normal(size=(N, d))
    y = (rng.random(N) < 0.1).astype(float)
    p = {"W1": rng.normal(scale=0.1, size=(H, d)), "b1": rng.normal(scale=0.1, size=H),
         "w2": rng.normal(scale=0.1, size=H),      "b2": np.array(0.05)}
    return X, y, p

def test_contra_pytorch():
    X, y, p = _datos()
    L, cache = forward(X, y, p)
    g = backward(cache, p)

    t = {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}   # float64
    z = torch.relu(torch.tensor(X) @ t["W1"].T + t["b1"]) @ t["w2"] + t["b2"]
    Lt = F.binary_cross_entropy_with_logits(z, torch.tensor(y))
    Lt.backward()

    assert np.isclose(L, Lt.item())
    for k in p:
        assert np.allclose(g[k], t[k].grad.numpy(), rtol=1e-10, atol=1e-12), k

def test_diferencias_finitas():
    X, y, p = _datos(N=32, d=5, H=4)
    _, cache = forward(X, y, p)
    g = backward(cache, p)
    eps = 1e-6
    for k in p:
        num = np.zeros(p[k].shape)
        for i in np.ndindex(p[k].shape):
            v = p[k][i]
            p[k][i] = v + eps; Lp, _ = forward(X, y, p)
            p[k][i] = v - eps; Lm, _ = forward(X, y, p)
            p[k][i] = v
            num[i] = (Lp - Lm) / (2 * eps)
        rel = np.abs(num - g[k]).max() / (np.abs(num).max() + 1e-12)
        assert rel < 1e-6, (k, rel)