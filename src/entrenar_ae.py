import time
import numpy as np, pandas as pd, torch
from src.modelos.autoencoder import Autoencoder

@torch.no_grad()
def error_recon(modelo, Z, disp="cuda", lote=65536):
    """Error cuadrático medio por fila: es el puntaje de anomalía."""
    modelo.eval()
    out = []
    for i in range(0, len(Z), lote):
        x = torch.from_numpy(Z[i:i + lote]).to(disp)
        out.append(((modelo(x) - x) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(out)

def entrenar_ae(Z_tr, Z_val, *, cuello=8, ocultas=(64, 32), dropout=0.0,
                weight_decay=0.0, lr=1e-3, tam_lote=1024, epocas=20,
                semilla=0, disp="cuda"):
    """Z_tr y Z_val contienen SOLO transacciones normales."""
    torch.manual_seed(semilla)
    gen = torch.Generator(device=disp).manual_seed(semilla)
    Xg = torch.from_numpy(Z_tr).to(disp)
    modelo = Autoencoder(Z_tr.shape[1], cuello, ocultas, dropout).to(disp)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)

    hist, mejor, estado = [], np.inf, None
    for ep in range(1, epocas + 1):
        modelo.train(); t0 = time.time()
        perm = torch.randperm(len(Xg), generator=gen, device=disp)
        suma = torch.zeros((), device=disp)
        for i in range(0, len(perm), tam_lote):
            x = Xg[perm[i:i + tam_lote]]
            opt.zero_grad()
            l = ((modelo(x) - x) ** 2).mean()          # MSE: la entrada es su propia etiqueta
            l.backward()
            opt.step()
            suma += l.detach() * len(x)
        mse_val = float(error_recon(modelo, Z_val, disp).mean())
        hist.append({"epoca": ep, "mse_train": (suma / len(Xg)).item(),
                     "mse_val": mse_val, "seg": time.time() - t0})
        print(f"época {ep:2d}  MSE train {hist[-1]['mse_train']:.5f}  "
              f"MSE val {mse_val:.5f}  ({hist[-1]['seg']:.0f} s)")
        if mse_val < mejor:
            mejor = mse_val
            estado = {k: v.clone() for k, v in modelo.state_dict().items()}
    modelo.load_state_dict(estado)
    return modelo, pd.DataFrame(hist)