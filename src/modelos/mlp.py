import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, d_in, ocultas=(64, 32), dropout=0.0):
        super().__init__()
        capas, d = [], d_in
        for h in ocultas:
            capas += [nn.Linear(d, h), nn.ReLU()]
            if dropout:
                capas.append(nn.Dropout(dropout))
            d = h
        capas.append(nn.Linear(d, 1))          # logit, sin sigmoide
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x).squeeze(-1)

class MLPProfundo(nn.Module):
    def __init__(self, d_in, ancho=64, profundidad=8, residual=False, norm=None):
        super().__init__()
        self.entrada = nn.Linear(d_in, ancho)
        self.capas = nn.ModuleList([nn.Linear(ancho, ancho) for _ in range(profundidad - 1)])
        crea = {"batch": lambda: nn.BatchNorm1d(ancho), "layer": lambda: nn.LayerNorm(ancho)}
        self.normas = nn.ModuleList([crea[norm]() for _ in self.capas]) if norm else None
        self.salida = nn.Linear(ancho, 1)
        self.residual = residual

    def forward(self, x):
        h = torch.relu(self.entrada(x))
        for i, capa in enumerate(self.capas):
            z = capa(h)
            if self.normas is not None:
                z = self.normas[i](z)
            h = (h + torch.relu(z)) if self.residual else torch.relu(z)
        return self.salida(h).squeeze(-1)