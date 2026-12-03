import torch
import torch.nn as nn

class CNNTemporal(nn.Module):
    """Convoluciones causales dilatadas sobre la actividad diaria (4 canales, K días) + variables de la transacción."""
    def __init__(self, d_borde, canales=4, ancho=32, dilataciones=(1, 2, 4, 8), k=3):
        super().__init__()
        capas, c_in = [], canales
        for d in dilataciones:
            capas += [nn.ConstantPad1d((d * (k - 1), 0), 0.0),       # relleno causal: solo mira el pasado
                      nn.Conv1d(c_in, ancho, k, dilation=d), nn.ReLU()]
            c_in = ancho
        self.tcn = nn.Sequential(*capas)
        self.head = nn.Sequential(nn.Linear(ancho + d_borde, 128), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(128, 1))

    def forward(self, serie, borde):
        h = self.tcn(serie)[:, :, -1]            # características del día d-1, con campo receptivo de toda la ventana
        return self.head(torch.cat([h, borde], dim=1)).squeeze(1)