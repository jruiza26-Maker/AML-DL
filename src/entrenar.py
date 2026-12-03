import time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from src.modelos.mlp import MLP

def predecir(modelo, Z, disp="cuda", lote=65536):
    modelo.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Z), lote):
            out.append(torch.sigmoid(modelo(torch.from_numpy(Z[i:i+lote]).to(disp))).cpu().numpy())
    return np.concatenate(out)

def _lotes(y, tam, modo, gen, pos_por_lote):
    if modo == "aleatorio":
        perm = torch.randperm(len(y), generator=gen, device=y.device)
        for i in range(0, len(y), tam):
            yield perm[i:i+tam]
    elif modo == "estratificado":                # k positivos fijos en cada lote
        pos = torch.nonzero(y == 1).squeeze(1)
        neg = torch.nonzero(y == 0).squeeze(1)
        neg = neg[torch.randperm(len(neg), generator=gen, device=y.device)]
        m = tam - pos_por_lote
        for i in range(0, len(neg), m):
            p = pos[torch.randint(len(pos), (pos_por_lote,), generator=gen, device=y.device)]
            yield torch.cat([neg[i:i+m], p])

def entrenar_mlp(Z_tr, y_tr, Z_va, y_va, *, optimizador="adam", lr=1e-3, momento=0.9,
                 tam_lote=1024, modo="aleatorio", pos_por_lote=8, pos_weight=1.0,
                 ocultas=(64, 32), dropout=0.0, weight_decay=0.0,
                 epocas=20, paciencia=3, semilla=0, disp="cuda",modelo_fn=None):
    torch.manual_seed(semilla)
    gen = torch.Generator(device=disp).manual_seed(semilla)
    Xg = torch.from_numpy(Z_tr).to(disp)
    yg = torch.from_numpy(y_tr.astype("float32")).to(disp)

    modelo = (modelo_fn(Z_tr.shape[1]) if modelo_fn else MLP(Z_tr.shape[1], ocultas, dropout)).to(disp)
    params = modelo.parameters()
    opt = {"sgd":      lambda: torch.optim.SGD(params, lr=lr, weight_decay=weight_decay),
           "momentum": lambda: torch.optim.SGD(params, lr=lr, momentum=momento, weight_decay=weight_decay),
           "adam":     lambda: torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)}[optimizador]()
    perdida = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=disp))

    hist, mejor, sin_mejora, mejor_estado = [], -1.0, 0, None
    for ep in range(1, epocas + 1):
        modelo.train(); t0 = time.time()
        suma, n = torch.zeros((), device=disp), 0
        for idx in _lotes(yg, tam_lote, modo, gen, pos_por_lote):
            opt.zero_grad()
            l = perdida(modelo(Xg[idx]), yg[idx])
            l.backward()
            opt.step()
            suma += l.detach() * len(idx); n += len(idx)
        ap = average_precision_score(y_va, predecir(modelo, Z_va, disp))
        hist.append({"epoca": ep, "perdida_train": (suma / n).item(),
                     "pr_auc_val": ap, "seg": time.time() - t0})
        print(f"época {ep:2d}  pérdida {hist[-1]['perdida_train']:.5f}  "
              f"PR-AUC val {ap:.4f}  ({hist[-1]['seg']:.0f} s)")
        if ap > mejor:
            mejor, sin_mejora = ap, 0
            mejor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, pd.DataFrame(hist)