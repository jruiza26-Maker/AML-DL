import torch
import torch.nn as nn

class TransformerTemporal(nn.Module):
    """Cada día de la ventana es un token (4 canales). Un token [CLS] resume la ventana."""
    def __init__(self, d_borde, K, canales=4, d=32, cabezas=4, capas=2, posicional=True):
        super().__init__()
        self.entrada = nn.Linear(canales, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, K, d) * 0.02) if posicional else None
        capa = nn.TransformerEncoderLayer(d, cabezas, dim_feedforward=64, dropout=0.1,
                                          batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(capa, capas, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d + d_borde, 128), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(128, 1))

    def forward(self, serie, borde):
        h = self.entrada(serie.transpose(1, 2))              # (B, K, d): un token por día
        if self.pos is not None:
            h = h + self.pos                                 # sin esto, el orden de los días es invisible
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1)
        z = self.enc(h)[:, 0]                                # el token [CLS] tras la atención
        return self.head(torch.cat([z, borde], dim=1)).squeeze(1)