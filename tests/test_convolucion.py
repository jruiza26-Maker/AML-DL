import numpy as np, pytest, torch
import torch.nn as nn
import torch.nn.functional as F
from src.convolucion import conv2d_manual, matriz_de_convolucion_1d, campo_receptivo

@pytest.mark.parametrize("padding,stride,dil", [(0, 1, 1), (1, 1, 1), (2, 2, 1), (2, 1, 2), (1, 2, 2)])
def test_conv2d_contra_pytorch(padding, stride, dil):
    rng = np.random.default_rng(0)
    x, w, b = rng.normal(size=(3, 11, 9)), rng.normal(size=(4, 3, 3, 3)), rng.normal(size=4)
    mio = conv2d_manual(x, w, b, padding, stride, dil)
    ref = F.conv2d(torch.tensor(x)[None], torch.tensor(w), torch.tensor(b),
                   stride=stride, padding=padding, dilation=dil)[0].numpy()
    assert mio.shape == ref.shape
    assert np.allclose(mio, ref)

def test_convolucion_como_matriz():
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=20), rng.normal(size=5)
    for padding, stride, dil in [(0, 1, 1), (2, 1, 1), (2, 2, 1), (4, 1, 2)]:
        M = matriz_de_convolucion_1d(w, 20, padding, stride, dil)
        ref = F.conv1d(torch.tensor(x)[None, None], torch.tensor(w)[None, None],
                       stride=stride, padding=padding, dilation=dil)[0, 0].numpy()
        assert np.allclose(M @ x, ref)

def test_equivariancia_a_traslaciones():
    rng = np.random.default_rng(2)
    w, x = rng.normal(size=5), rng.normal(size=40)
    M = matriz_de_convolucion_1d(w, 40)
    corrido = np.concatenate([np.zeros(3), x[:-3]])            # x desplazada 3 posiciones a la derecha
    assert np.allclose((M @ corrido)[3:], (M @ x)[:-3])         # la salida se desplaza igual

def test_campo_receptivo_medido_con_gradientes():
    capas = [(3, 1, 1), (3, 1, 2), (3, 1, 4), (3, 2, 1)]       # (kernel, stride, dilatación)
    convs = [nn.Conv1d(1, 1, k, stride=s, dilation=d, bias=False) for k, s, d in capas]
    for c in convs:
        nn.init.uniform_(c.weight, 0.5, 1.0)                    # pesos positivos: ningún gradiente se cancela
    x = torch.ones(1, 1, 200, requires_grad=True)
    h = x
    for c in convs:
        h = torch.relu(c(h))
    h[0, 0, h.shape[-1] // 2].backward()
    activos = (x.grad[0, 0] != 0).nonzero().flatten()
    assert int(activos.max() - activos.min()) + 1 == campo_receptivo(capas)    # 17