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