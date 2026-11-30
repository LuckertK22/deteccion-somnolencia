"""
Entrenamiento y evaluación de la CNN de estado del ojo sobre el MRL Eye Dataset.

Uso:
    python src/train_eye_cnn.py               # entrenamiento completo
    python src/train_eye_cnn.py --epochs 3    # prueba rápida

Pasos:
 1. Carga las ~85k imágenes del MRL, las preprocesa (48x48 + CLAHE) y las
    guarda en caché (data/mrl_48.npz).
 2. Partición POR SUJETO 70/15/15: ningún sujeto de test aparece en train,
    por lo que la métrica de test estima la generalización a personas nuevas.
 3. Entrena con Adam + aumento de datos y conserva el mejor modelo según
    la pérdida de validación.
 4. Evalúa en test: accuracy, precision, recall, F1, AUC, matriz de confusión,
    desempeño por subgrupos (gafas, reflejos, iluminación) y tiempo de inferencia.
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import config as C
from eye_cnn import EyeCNN, to_tensor
from landmarks import preprocess_eye


# ---------------------------------------------------------------------------
# 1. Carga y caché del dataset
# ---------------------------------------------------------------------------
def load_mrl():
    if C.MRL_CACHE.exists():
        d = np.load(C.MRL_CACHE)
        return {k: d[k] for k in d.files}

    files = sorted(C.MRL_DIR.rglob("*.png"))
    if not files:
        raise SystemExit("No se encontró el MRL. Ejecute primero: python src/download_data.py")
    print(f"Preprocesando {len(files)} imágenes del MRL (solo la primera vez)...")

    def _load(path):
        return preprocess_eye(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))

    with ThreadPoolExecutor() as ex:
        images = np.stack(list(ex.map(_load, files, chunksize=512)))

    # Nombre: s0001_00001_<genero>_<gafas>_<estado>_<reflejos>_<luz>_<sensor>.png
    meta = np.array([p.stem.split("_") for p in files])
    data = {
        "x": images.astype(np.uint8),
        "subject": meta[:, 0],
        "y": (meta[:, 4].astype(int) == 0).astype(np.float32),  # 1 = cerrado
        "glasses": meta[:, 3].astype(int),
        "reflections": meta[:, 5].astype(int),
        "lighting": meta[:, 6].astype(int),
    }
    np.savez_compressed(C.MRL_CACHE, **data)
    return data


def subject_split(subjects, seed=C.SEED):
    ids = sorted(set(subjects))
    random.Random(seed).shuffle(ids)
    n_test = max(1, round(len(ids) * C.TEST_SUBJECT_FRAC))
    n_val = max(1, round(len(ids) * C.VAL_SUBJECT_FRAC))
    test, val, train = ids[:n_test], ids[n_test:n_test + n_val], ids[n_test + n_val:]
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


# ---------------------------------------------------------------------------
# 2. Aumento de datos (vectorizado sobre el lote)
# ---------------------------------------------------------------------------
def augment(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    # Volteo horizontal (un ojo izquierdo volteado parece uno derecho)
    flip = torch.rand(n) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    # Transformación afín aleatoria: rotación ±12°, escala 0.9-1.1, traslación ±8 %
    ang = (torch.rand(n) - 0.5) * 2 * np.deg2rad(12)
    scale = 0.9 + 0.2 * torch.rand(n)
    tx, ty = (torch.rand(2, n) - 0.5) * 0.16
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    # Brillo / contraste / ruido (simula webcam frente a cámara infrarroja)
    contrast = 0.7 + 0.6 * torch.rand(n, 1, 1, 1)
    bright = (torch.rand(n, 1, 1, 1) - 0.5) * 0.4
    x = (x - x.mean((2, 3), keepdim=True)) * contrast + x.mean((2, 3), keepdim=True) + bright
    x = x + 0.03 * torch.randn_like(x)
    return x.clamp(-1, 1)


# ---------------------------------------------------------------------------
# 3. Entrenamiento
# ---------------------------------------------------------------------------
@torch.inference_mode()
def predict_proba(model, x_uint8, batch=1024):
    model.eval()
    out = [torch.sigmoid(model(to_tensor(x_uint8[i:i + batch]))) for i in range(0, len(x_uint8), batch)]
    return torch.cat(out).numpy()


CHECKPOINT = C.MODELS_DIR / "checkpoint.pt"


def train(model, xtr, ytr, xva, yva, epochs, resume=False, per_epoch=C.SAMPLES_PER_EPOCH):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss, best_state = float("inf"), None
    yva_t = torch.from_numpy(yva)
    start = 1

    # Reanudar desde el último checkpoint (si el proceso se interrumpió)
    if resume and CHECKPOINT.exists():
        ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); history = ck["history"]
        best_loss, best_state = ck["best_loss"], ck["best_state"]
        np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
        start = ck["epoch"] + 1
        print(f"Reanudando desde la época {start}")

    for ep in range(start, epochs + 1):
        model.train()
        t0 = time.time()
        # Muestreo aleatorio de `per_epoch` imágenes distintas en cada época:
        # acelera el entrenamiento en CPU sin descartar datos (con 8 épocas se
        # recorre prácticamente todo el conjunto de entrenamiento).
        perm = np.random.permutation(len(xtr))
        if per_epoch and per_epoch < len(perm):
            perm = perm[:per_epoch]
        tot_loss, tot_ok = 0.0, 0
        for i in range(0, len(perm), C.BATCH_SIZE):
            idx = perm[i:i + C.BATCH_SIZE]
            xb, yb = augment(to_tensor(xtr[idx])), torch.from_numpy(ytr[idx])
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_ok += ((logits > 0).float() == yb).sum().item()
        sched.step()

        p_va = torch.from_numpy(predict_proba(model, xva))
        val_loss = F.binary_cross_entropy(p_va.clamp(1e-6, 1 - 1e-6), yva_t).item()
        val_acc = ((p_va > 0.5).float() == yva_t).float().mean().item()
        history["train_loss"].append(tot_loss / len(perm))
        history["train_acc"].append(tot_ok / len(perm))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history.setdefault("epoch_seconds", []).append(time.time() - t0)
        print(f"Época {ep:2d}/{epochs}  loss={history['train_loss'][-1]:.4f}  "
              f"acc={history['train_acc'][-1]:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={val_acc:.4f}  ({time.time() - t0:.0f}s)")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(best_state, C.CNN_WEIGHTS)        # el mejor modelo queda siempre en disco
        torch.save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "history": history, "best_loss": best_loss,
                    "best_state": best_state, "np_rng": np.random.get_state(),
                    "torch_rng": torch.get_rng_state()}, CHECKPOINT)

    model.load_state_dict(best_state)
    return history


# ---------------------------------------------------------------------------
# 4. Evaluación y figuras
# ---------------------------------------------------------------------------
def measure_latency(model, n=300):
    """Tiempo de inferencia (ms) para un par de ojos (lote de 2), como en tiempo real."""
    model.eval()
    x = torch.zeros(2, 1, C.EYE_SIZE, C.EYE_SIZE)
    with torch.inference_mode():
        for _ in range(20):
            model(x)
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
    return (time.perf_counter() - t0) / n * 1000


def save_figures(history, y_test, p_test, cm):
    ep = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    ax[0].plot(ep, history["train_loss"], label="Entrenamiento")
    ax[0].plot(ep, history["val_loss"], label="Validación")
    ax[0].set_xlabel("Época"); ax[0].set_ylabel("Pérdida (BCE)"); ax[0].legend()
    ax[1].plot(ep, history["train_acc"], label="Entrenamiento")
    ax[1].plot(ep, history["val_acc"], label="Validación")
    ax[1].set_xlabel("Época"); ax[1].set_ylabel("Exactitud"); ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.PAPER_FIG_DIR / "cnn_curvas.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    labels = ["Abierto", "Cerrado"]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.1%})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real")
    fig.tight_layout()
    fig.savefig(C.PAPER_FIG_DIR / "cnn_confusion.pdf")
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.plot(fpr, tpr, label=f"CNN (AUC = {roc_auc_score(y_test, p_test):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.PAPER_FIG_DIR / "cnn_roc.pdf")
    plt.close(fig)


def save_examples(x, y, p, n=8):
    """Mosaico de aciertos y errores para el artículo."""
    rng = np.random.default_rng(C.SEED)
    pred = (p > 0.5).astype(int)
    ok = rng.permutation(np.where(pred == y)[0])[:n]
    bad = rng.permutation(np.where(pred != y)[0])[:n]
    fig, ax = plt.subplots(2, n, figsize=(n * 0.9, 2.2))
    for row, idxs, title in ((0, ok, "Aciertos"), (1, bad, "Errores")):
        for k in range(n):
            a = ax[row, k]
            a.axis("off")
            if k < len(idxs):
                i = idxs[k]
                a.imshow(x[i], cmap="gray")
                a.set_title(f"{'C' if y[i] else 'A'}→{'C' if pred[i] else 'A'}", fontsize=7)
        ax[row, 0].text(-0.5, 0.5, title, transform=ax[row, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.PAPER_FIG_DIR / "cnn_ejemplos.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--resume", action="store_true",
                    help="continuar desde models/checkpoint.pt si el entrenamiento se interrumpió")
    ap.add_argument("--max-train", type=int, default=0,
                    help="submuestrear el train (0 = todo) para pruebas rápidas")
    args = ap.parse_args()

    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    data = load_mrl()
    split = subject_split(data["subject"])
    masks = {k: np.isin(data["subject"], v) for k, v in split.items()}
    tr, va, te = masks["train"], masks["val"], masks["test"]
    xtr, ytr = data["x"][tr], data["y"][tr]
    if args.max_train and len(xtr) > args.max_train:
        sel = np.random.permutation(len(xtr))[:args.max_train]
        xtr, ytr = xtr[sel], ytr[sel]
    print(f"Sujetos  train={len(split['train'])}  val={len(split['val'])}  test={len(split['test'])}")
    print(f"Imágenes train={len(xtr)}  val={va.sum()}  test={te.sum()}")

    model = EyeCNN()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parámetros de la CNN: {n_params:,}")
    history = train(model, xtr, ytr, data["x"][va], data["y"][va], args.epochs, resume=args.resume)
    train_minutes = sum(history["epoch_seconds"]) / 60
    torch.save(model.state_dict(), C.CNN_WEIGHTS)

    # --- Test (sujetos nunca vistos) ---
    y_te = data["y"][te].astype(int)
    p_te = predict_proba(model, data["x"][te])
    pred = (p_te > C.CNN_THRESHOLD).astype(int)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])

    def subgroup(name, labels):
        out = {}
        for v, lab in labels.items():
            m = data[name][te] == v
            if m.sum():
                out[lab] = {"n": int(m.sum()), "accuracy": float(accuracy_score(y_te[m], pred[m]))}
        return out

    metrics = {
        "split_subjects": split,
        "n_train": int(len(xtr)), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "n_params": int(n_params), "epochs": args.epochs, "samples_per_epoch": int(min(C.SAMPLES_PER_EPOCH or len(xtr), len(xtr))),
        "train_minutes": train_minutes,
        "accuracy": float(accuracy_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred)),
        "recall": float(recall_score(y_te, pred)),
        "f1": float(f1_score(y_te, pred)),
        "auc": float(roc_auc_score(y_te, p_te)),
        "confusion_matrix": cm.tolist(),
        "latency_ms_pair": measure_latency(model),
        "subgroups": {
            "gafas": subgroup("glasses", {0: "Sin gafas", 1: "Con gafas"}),
            "reflejos": subgroup("reflections", {0: "Ninguno", 1: "Bajos", 2: "Altos"}),
            "iluminacion": subgroup("lighting", {0: "Mala", 1: "Buena"}),
        },
        "history": history,
    }
    (C.RESULTS_DIR / "cnn_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    save_figures(history, y_te, p_te, cm)
    save_examples(data["x"][te], y_te, p_te)

    print("\n=== Test (sujetos no vistos) ===")
    for k in ("accuracy", "precision", "recall", "f1", "auc", "latency_ms_pair"):
        print(f"{k:>16}: {metrics[k]:.4f}")
    print("Matriz de confusión [real x pred] (0=abierto, 1=cerrado):\n", cm)
    print(f"Modelo guardado en {C.CNN_WEIGHTS}")

    # Tablas y macros LaTeX del artículo (paper/generated/)
    from evaluate_videos import write_cnn_tex
    write_cnn_tex()


if __name__ == "__main__":
    main()
