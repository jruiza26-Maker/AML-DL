import torch.nn as nn

def _mlp(dims, dropout=0.0):
    capas = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        capas.append(nn.Linear(a, b))
        if i < len(dims) - 2:                 # sin activación en la última capa
            capas.append(nn.ReLU())
            if dropout:
                capas.append(nn.Dropout(dropout))
    return nn.Sequential(*capas)

class Autoencoder(nn.Module):
    def __init__(self, d_in, cuello=8, ocultas=(64, 32), dropout=0.0):
        super().__init__()
        self.enc = _mlp([d_in, *ocultas, cuello], dropout)
        self.dec = _mlp([cuello, *reversed(ocultas), d_in], dropout)

    def forward(self, x):
        return self.dec(self.enc(x))