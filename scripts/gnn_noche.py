"""Corridas nocturnas del GNN, con registro y latido.
  python -u scripts/gnn_noche.py --listar   # qué celdas del notebook usaría
  python -u scripts/gnn_noche.py --prueba   # preparación + 1 época, sin guardar
  python -u scripts/gnn_noche.py --horas 5  # la corrida de la noche
"""
import os, sys, ast, json, time, gc, argparse, inspect, threading, traceback
import faulthandler, signal, atexit, subprocess
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
RAIZ = Path(__file__).resolve().parents[1]
os.chdir(RAIZ); sys.path.insert(0, str(RAIZ))
import numpy as np, pandas as pd

NB = Path("notebooks/04_gnn.ipynb")
LOGS = Path("logs"); LOGS.mkdir(exist_ok=True)
PRED = Path("cache/pred"); PRED.mkdir(parents=True, exist_ok=True)
RES = Path("results/noche_gnn.csv")
CARAS = {"entrenar", "puntuar_dias"}
DEFINICION = (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)
ACTUAL = {"corrida": "preparación", "inicio": time.time(), "val": 0}


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def latido():
    while True:
        try:
            mem = {l.split(":")[0]: int(l.split()[1]) / 1e6 for l in open("/proc/meminfo")
                   if l.startswith(("MemTotal", "MemAvailable"))}
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=20).stdout.strip()
            linea = (f"{datetime.now():%Y-%m-%d %H:%M:%S} | {ACTUAL['corrida']} | "
                     f"{(time.time() - ACTUAL['inicio']) / 60:.0f} min | validaciones {ACTUAL['val']} | "
                     f"RAM libre {mem['MemAvailable']:.1f}/{mem['MemTotal']:.1f} GB | GPU {gpu}\n")
        except Exception as e:
            linea = f"{datetime.now():%Y-%m-%d %H:%M:%S} | error en latido: {e}\n"
        (LOGS / "latido.txt").write_text(linea)
        with open(LOGS / "latido_historial.txt", "a") as f:
            f.write(linea)
        time.sleep(60)


def celdas():
    for i, c in enumerate(json.loads(NB.read_text())["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            yield i, "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))


def es_cara(nodo):
    for sub in ast.walk(nodo):
        if isinstance(sub, ast.Call):
            f = sub.func
            n = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if n in CARAS or n.startswith("correr_"):
                return True
    return False


def clasificar(arbol):
    return "ENTRENA" if any(not isinstance(n, DEFINICION) and es_cara(n) for n in arbol.body) else "PREPARA"


def preparar():
    ns = {"__name__": "__main__"}
    for i, src in celdas():
        try:
            arbol = ast.parse(src)
        except SyntaxError:
            log(f"celda {i}: no se pudo leer, se omite"); continue
        if clasificar(arbol) == "ENTRENA":
            arbol.body = [n for n in arbol.body if isinstance(n, DEFINICION)]
            if not arbol.body:
                log(f"celda {i}: entrena, se omite"); continue
            log(f"celda {i}: entrena, solo se ejecutan sus definiciones")
        t0 = time.time()
        try:
            exec(compile(arbol, f"<celda {i}>", "exec"), ns)
            log(f"celda {i}: ok ({time.time() - t0:.0f} s)")
        except Exception:
            log(f"celda {i}: FALLÓ, se continúa\n{traceback.format_exc()}")
    faltan = [n for n in ("entrenar", "puntuar_dias", "d_val0", "d_test0", "n_days",
                          "y_val_np", "y_test_np") if n not in ns]
    if faltan:
        raise RuntimeError(f"el notebook no definió: {faltan}")
    return ns


def vigilar_validacion(ns):
    from sklearn.metrics import average_precision_score
    original = ns["puntuar_dias"]
    def puntuar_dias(m, d_ini, d_fin, K):
        s = original(m, d_ini, d_fin, K)
        if d_ini == ns["d_val0"]:
            ACTUAL["val"] += 1
            log(f"   validación {ACTUAL['val']}: PR-AUC {average_precision_score(ns['y_val_np'], s):.4f}")
        return s
    ns["puntuar_dias"] = puntuar_dias          # entrenar() la llama en cada época
    return original

def metricas_periodo(ns, puntuar, m, K, excluir):
    """PR-AUC en los días de entrenamiento usados y en los apartados (mismo periodo)."""
    from sklearn.metrics import average_precision_score as ap
    ds = ns["day_start"]
    ds = np.asarray(ds.cpu() if hasattr(ds, "cpu") else ds).astype(np.int64)
    d0, d1 = K, ns["d_val0"]
    s = puntuar(m, d0, d1, K)
    y = ns["G"]["y"][ds[d0]:ds[d1]].cpu().numpy()
    dia = np.repeat(np.arange(d0, d1), np.diff(ds[d0:d1 + 1]))
    fuera = np.isin(dia, list(excluir))
    out = {"pr_auc_train": ap(y[~fuera], s[~fuera])}
    if fuera.any():
        out["pr_auc_apartados"] = ap(y[fuera], s[fuera])
    return out

def correr(ns, puntuar, c, guardar=True):
    import torch
    from sklearn.metrics import average_precision_score
    from src.evaluacion import umbral_f1, evaluar
    tipo = c.get("tipo", "sage")
    clave = ("" if tipo == "sage" else f"{tipo}_") + \
            f"K{c['K']}_c{c['capas']}_ep{c['max_ep']}_lr{c['lr'] or 'def'}_s{c['semilla']}"
    if c.get("apartar"):
        clave += "_apart7"
    if guardar and RES.exists() and clave in set(pd.read_csv(RES)["clave"]):
        log("ya existe:", clave); return
    ACTUAL.update(corrida=clave, inicio=time.time(), val=0)
    log(f"=== {clave} ===")
    kw = {"capas": c["capas"], "max_ep": c["max_ep"], "tipo": tipo}
    excl = [d for d in range(c["K"], ns["d_val0"]) if d % 7 == 3] if c.get("apartar") else []
    if excl:
        kw["excluir"] = excl
    if c["lr"]:
        kw["lr"] = c["lr"]
    r, m = ns["entrenar"](c["K"], c["semilla"], **kw)
    s_v = puntuar(m, ns["d_val0"], ns["d_test0"], c["K"])
    s_t = puntuar(m, ns["d_test0"], ns["n_days"], c["K"])
    res = evaluar(ns["y_test_np"], s_t, umbral_f1(ns["y_val_np"], s_v))
    fila = {"clave": clave, **c, "pr_auc_val": average_precision_score(ns["y_val_np"], s_v),
            "ep_mejor": r["ep_mejor"], "ep_total": r["ep_total"],
            "minutos": round((time.time() - ACTUAL["inicio"]) / 60, 1),
            "fin": datetime.now().isoformat(timespec="seconds"),
            **{k: float(v) for k, v in res.items()}}
    if c.get("apartar"):
        fila.update(metricas_periodo(ns, puntuar, m, c["K"], excl))
    log("listo:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})
    if guardar:
        nueva = pd.DataFrame([fila])
        if RES.exists():
            nueva = pd.concat([pd.read_csv(RES), nueva], ignore_index=True)
        nueva.to_csv(RES, index=False)
        np.save(PRED / f"gnn_{clave}.npy", s_t)
    del m; gc.collect(); torch.cuda.empty_cache()



def plan(nombre, lr0):
    if nombre == "gat":
        return [dict(K=30, capas=2, semilla=0, max_ep=60, lr=None, tipo="gat")]
    if nombre == "ein":
        return [dict(K=30, capas=2, semilla=0, max_ep=60, lr=None, apartar=True, tipo="gcn")]
    if nombre == "gcn":
        return [dict(K=30, capas=2, semilla=s, max_ep=60, lr=None, tipo="gcn") for s in (0, 1, 2)]
    p = [dict(K=60, capas=2, semilla=s, max_ep=60, lr=None) for s in (1, 2, 3, 4)]
    if lr0:
        p += [dict(K=60, capas=2, semilla=0, max_ep=60, lr=lr0 * f) for f in (1 / 3, 3)]
    p += [dict(K=30, capas=c, semilla=s, max_ep=60, lr=None) for c in (2, 1) for s in (0, 1, 2)]
    return p



if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--listar", action="store_true")
    a.add_argument("--prueba", action="store_true")
    a.add_argument("--horas", type=float, default=5.0)
    a.add_argument("--plan", default="noche", choices=["noche", "gat", "ein", "gcn"])
    a = a.parse_args()

    if a.listar:
        for i, src in celdas():
            try:
                tipo = clasificar(ast.parse(src))
            except SyntaxError:
                tipo = "ILEGIBLE"
            print(f"{i:3d}  {tipo:8s}  {next((l for l in src.splitlines() if l.strip()), '')[:80]}")
        sys.exit()


    fh = open(LOGS / "faulthandler.txt", "a"); faulthandler.enable(fh)
    atexit.register(lambda: log("el proceso terminó"))
    signal.signal(signal.SIGTERM, lambda *_: (log("recibió SIGTERM"), sys.exit(1)))
    threading.Thread(target=latido, daemon=True).start()
    log(f"inicio | pid {os.getpid()} | límite {a.horas} h")

    ns = preparar()
    firma = inspect.signature(ns["entrenar"]); log("entrenar", firma)
    d = firma.parameters["lr"].default if "lr" in firma.parameters else None
    lr0 = d if isinstance(d, float) else None
    if lr0 is None:
        log("entrenar no tiene una tasa por defecto: se omiten las corridas de tasa")
    np.save(PRED / "y_test_gnn.npy", ns["y_test_np"])
    puntuar = vigilar_validacion(ns)

    if a.prueba:
        correr(ns, puntuar, dict(plan(a.plan, lr0)[0], max_ep=1), guardar=False)
        log("PRUEBA OK"); sys.exit()

    limite, ultima = time.time() + a.horas * 3600, 25 * 60
    for c in plan(a.plan, lr0):
        if time.time() + ultima > limite:
            log("no alcanza el tiempo para otra corrida"); break
        t0 = time.time()
        try:
            correr(ns, puntuar, c)
        except Exception:
            log(f"FALLÓ {c}\n{traceback.format_exc()}")
            import torch; gc.collect(); torch.cuda.empty_cache()
        ultima = max(time.time() - t0, 5 * 60)
    log("FIN")
