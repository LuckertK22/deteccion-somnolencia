"""
Evaluación del sistema completo sobre videos etiquetados y generación de las
tablas/figuras del artículo.

Uso:
    python src/evaluate_videos.py

Toma todos los videos de data/videos (y subcarpetas) que tengan
<video>_labels.csv, calcula (o reutiliza) sus señales por frame y compara los
cuatro métodos de decisión (EAR fijo, EAR adaptativo, CNN y fusión):

  Nivel de frame : exactitud, precisión, exhaustividad y F1 de "ojo cerrado"
                   usando la decisión por frame sin suavizar. Se excluyen los
                   tramos 'ignore' y los frames sin rostro. En videos sin
                   anotación de parpadeos (sesiones propias) se excluye además un
                   margen de TRANSITION_MARGIN s alrededor de cada transición.
  Parpadeos      : un parpadeo real (segmento 'blink', o cierre < 1.5 s) se
                   considera detectado si algún tramo de ojo cerrado lo
                   solapa. Se reportan precisión, exhaustividad y F1.
  Alarmas        : falsas alarmas de microsueño por minuto (alarmas que no
                   coinciden con un cierre real >= 1.5 s). Si hay microsueños
                   reales, también su detección y la latencia.
  Bostezos       : solo si hay segmentos 'yawn'.

Salidas: results/video_metrics.json, paper/figures/*.pdf y
paper/generated/*.tex (tablas y macros que el artículo incluye).
"""
import csv
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

import config as C
from detector import run_detector
from process_video import list_videos, load_signals, process

LABELS = ("closed", "yawn", "ignore", "blink")


# ---------------------------------------------------------------------------
# Etiquetas e intervalos
# ---------------------------------------------------------------------------
def read_segments(path):
    with open(path, newline="") as f:
        return [(float(r["start"]), float(r["end"]), r["label"]) for r in csv.DictReader(f)]


def masks_from_segments(t, segments, margin):
    m = {lab: np.zeros(len(t), bool) for lab in LABELS}
    near_transition = np.zeros(len(t), bool)
    for a, b, lab in segments:
        if lab in m:
            m[lab] |= (t >= a) & (t < b)
        if lab == "closed" and margin > 0:
            for edge in (a, b):
                near_transition |= np.abs(t - edge) < margin
    return m, near_transition


def intervals(t, flag, merge_gap=0.5):
    """Convierte una señal booleana en intervalos [inicio, fin] (s)."""
    idx = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    out = []
    for a, b in zip(idx[::2], idx[1::2]):
        s, e = t[a], t[b - 1]
        if out and s - out[-1][1] < merge_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def match_events(gt, det):
    """Microsueños/bostezos: un evento real se detecta si una alarma empieza entre su
    inicio y EVENT_TOLERANCE s después de su fin (o ya sonaba al empezar)."""
    used, latencies, tp = set(), [], 0
    for a, b in gt:
        hits = [i for i, (s, e) in enumerate(det)
                if a <= s <= b + C.EVENT_TOLERANCE or s < a <= e]
        if hits:
            tp += 1
            i = min(hits, key=lambda k: det[k][0])
            latencies.append(max(0.0, det[i][0] - a))
            used.update(hits)
    return tp, latencies, sum(1 for i in range(len(det)) if i not in used)


def match_blinks(gt, det, ignore_iv):
    """Parpadeos por solapamiento. Las detecciones que solo caen en tramos
    'ignore' (rostro no frontal, frames sin anotar) no se cuentan como FP."""
    gt_hit = [any(overlaps(g, d) for d in det) for g in gt]
    tp_det = fp = 0
    for d in det:
        if any(overlaps(d, g) for g in gt):
            tp_det += 1
        elif not any(overlaps(d, z) for z in ignore_iv):
            fp += 1
    return sum(gt_hit), tp_det, fp


# ---------------------------------------------------------------------------
# Evaluación de un video
# ---------------------------------------------------------------------------
def evaluate_video(video):
    sig = load_signals(process(video))
    t = sig["t"]
    segs = read_segments(video.with_name(video.stem + "_labels.csv"))
    has_blink_labels = any(s[2] == "blink" for s in segs)
    margin = 0.0 if has_blink_labels else C.TRANSITION_MARGIN
    m, near = masks_from_segments(t, segs, margin)
    face = sig["face"].astype(bool)
    valid = face & ~m["ignore"] & ~near

    gt_micro = [(a, b) for a, b, lab in segs if lab == "closed" and b - a >= C.MICROSLEEP_SECONDS]
    gt_yawn = [(a, b) for a, b, lab in segs if lab == "yawn"]
    if has_blink_labels:
        gt_blinks = [(a, b) for a, b, lab in segs if lab == "blink"]
    else:
        gt_blinks = [(a, b) for a, b, lab in segs if lab == "closed" and b - a < C.MICROSLEEP_SECONDS]
    ignore_iv = [(a, b) for a, b, lab in segs if lab == "ignore"]
    ignore_iv += [tuple(iv) for iv in intervals(t, ~face, merge_gap=0)]

    res = {"video": video.stem, "frames": int(len(t)), "duration_s": float(t[-1] - t[0]),
           "duration_min": float(t[-1] - t[0]) / 60, "face_rate": float(face.mean()),
           "valid_frames": int(valid.sum()), "n_blinks": len(gt_blinks),
           "n_microsleep_events": len(gt_micro), "n_yawn_events": len(gt_yawn),
           "fps": float(1000 / (np.nanmean(sig["ms_landmarks"]) + np.nanmean(sig["ms_cnn"]))),
           "methods": {}}

    y_true = m["closed"][valid]
    scores = {}
    for method in C.METHODS:
        out = run_detector(sig, method)
        y_pred = out["closed_raw"][valid]
        det_blinks = intervals(t, out["closed_raw"], merge_gap=0.07)
        b_gt, b_tp, b_fp = match_blinks(gt_blinks, det_blinks, ignore_iv)
        alarms = intervals(t, out["microsleep"])
        e_tp, lat, fa = match_events(gt_micro, alarms)
        res["methods"][method] = {
            "tp": int((y_true & y_pred).sum()), "fp": int((~y_true & y_pred).sum()),
            "fn": int((y_true & ~y_pred).sum()), "tn": int((~y_true & ~y_pred).sum()),
            "blink_gt_hit": b_gt, "blink_det_tp": b_tp, "blink_fp": b_fp, "blink_det": len(det_blinks),
            "event_tp": e_tp, "latencies": lat, "false_alarms": fa,
            "ear_threshold": float(out["ear_threshold"]),
        }
        if method == "fusion":
            y_tp, y_lat, y_fa = match_events(gt_yawn, intervals(t, out["yawn"]))
            res["yawn"] = {"tp": y_tp, "latencies": y_lat, "false_alarms": y_fa}
        scores[method] = out["score"]

    res["_signals"], res["_masks"], res["_valid"], res["_scores"] = sig, m, valid, scores
    return res


# ---------------------------------------------------------------------------
# Agregación
# ---------------------------------------------------------------------------
def prf(tp, fp, fn, tn=0):
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return acc, p, r, 2 * p * r / max(1e-9, p + r)


def blink_prf(s, n_gt):
    p = s["blink_det_tp"] / max(1, s["blink_det_tp"] + s["blink_fp"])
    r = s["blink_gt_hit"] / max(1, n_gt)
    return p, r, 2 * p * r / max(1e-9, p + r)


def aggregate(results):
    total_min = sum(r["duration_min"] for r in results)
    agg = {"total_minutes": total_min, "n_videos": len(results),
           "n_blinks": sum(r["n_blinks"] for r in results),
           "n_microsleep_events": sum(r["n_microsleep_events"] for r in results),
           "n_yawn_events": sum(r["n_yawn_events"] for r in results), "methods": {}}
    for method in C.METHODS:
        keys = ("tp", "fp", "fn", "tn", "blink_gt_hit", "blink_det_tp", "blink_fp", "blink_det",
                "event_tp", "false_alarms")
        s = {k: sum(r["methods"][method][k] for r in results) for k in keys}
        lat = [x for r in results for x in r["methods"][method]["latencies"]]
        acc, p, rec, f1 = prf(s["tp"], s["fp"], s["fn"], s["tn"])
        bp, br, bf = blink_prf(s, agg["n_blinks"])
        agg["methods"][method] = {
            **s, "accuracy": acc, "precision": p, "recall": rec, "f1": f1,
            "blink_precision": bp, "blink_recall": br, "blink_f1": bf,
            "event_recall": s["event_tp"] / agg["n_microsleep_events"] if agg["n_microsleep_events"] else float("nan"),
            "fa_per_min": s["false_alarms"] / max(1e-9, total_min),
            "latency_mean": float(np.mean(lat)) if lat else float("nan"),
        }
    y_tp = sum(r["yawn"]["tp"] for r in results)
    agg["yawn"] = {"tp": y_tp, "false_alarms": sum(r["yawn"]["false_alarms"] for r in results),
                   "recall": y_tp / agg["n_yawn_events"] if agg["n_yawn_events"] else float("nan")}
    agg["fps"] = float(np.average([r["fps"] for r in results], weights=[r["frames"] for r in results]))
    agg["mean_adaptive_threshold"] = float(np.mean([r["methods"]["ear_adaptive"]["ear_threshold"]
                                                    for r in results]))

    # Curvas ROC por frame (umbral libre) para EAR y CNN
    y = np.concatenate([r["_masks"]["closed"][r["_valid"]] for r in results])
    ear = np.concatenate([r["_signals"]["ear"][r["_valid"]] for r in results])
    pcnn = np.concatenate([r["_signals"]["p_cnn"][r["_valid"]] for r in results])
    ok = ~np.isnan(pcnn)
    agg["n_valid_frames"], agg["n_closed_frames"] = int(len(y)), int(y.sum())
    agg["roc"] = {}
    if y.any() and (~y).any():
        agg["roc"]["ear"] = (roc_curve(y, -ear), roc_auc_score(y, -ear))
        agg["roc"]["cnn"] = (roc_curve(y[ok], pcnn[ok]), roc_auc_score(y[ok], pcnn[ok]))
    return agg


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def best_window(results, length=20.0):
    """Video y ventana de `length` s con más parpadeos (para la figura de señales)."""
    best = (-1, results[0], 0.0)
    for r in results:
        t = r["_signals"]["t"]
        starts = [a for a, b in intervals(t, r["_masks"]["blink"] | r["_masks"]["closed"], 0)]
        for s0 in starts:
            w0 = max(t[0] + C.CALIBRATION_SECONDS, s0 - 2.0)
            k = sum(1 for s in starts if w0 <= s < w0 + length)
            if k > best[0]:
                best = (k, r, w0)
    return best[1], best[2], best[2] + length


def fig_timeline(results, path):
    r, w0, w1 = best_window(results)
    sig, m = r["_signals"], r["_masks"]
    t = sig["t"]
    sel = (t >= w0) & (t <= w1)
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)

    def shade(a):
        for lab, color, alpha in (("blink", "tab:red", 0.10), ("closed", "tab:red", 0.30),
                                  ("ignore", "0.6", 0.25)):
            for s, e in intervals(t, m[lab] & sel, merge_gap=0):
                a.axvspan(s, e + 1 / 30, color=color, alpha=alpha, lw=0)

    ax[0].plot(t[sel], sig["ear"][sel], lw=0.9, color="tab:blue", label="EAR")
    ax[0].axhline(C.EAR_FIXED_THRESHOLD, ls=":", color="k", lw=0.9, label="Umbral fijo")
    ax[0].axhline(r["methods"]["ear_adaptive"]["ear_threshold"], ls="--", color="tab:green", lw=0.9,
                  label="Umbral adaptativo")
    ax[0].set_ylabel("EAR"); ax[0].legend(fontsize=7, loc="lower right", ncol=3, framealpha=0.9)
    ax[1].plot(t[sel], sig["p_cnn"][sel], lw=0.9, color="tab:purple", label="p CNN (cerrado)")
    ax[1].plot(t[sel], r["_scores"]["fusion"][sel], lw=0.9, color="tab:brown", alpha=0.8, label="Fusión")
    ax[1].axhline(0.5, ls="--", color="k", lw=0.8)
    ax[1].set_ylabel("Probabilidad"); ax[1].set_ylim(-0.05, 1.05)
    ax[1].legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax[1].set_xlabel(f"Tiempo (s) — video {r['video']}")
    for a in ax:
        shade(a); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return r["video"]


def fig_confusions(agg, path):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    for a, method in zip(axes, C.METHODS):
        s = agg["methods"][method]
        cm = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
        cmn = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cmn[i, j]:.1%}", ha="center", va="center", fontsize=7,
                       color="white" if cmn[i, j] > 0.5 else "black")
        a.set_title(C.METHOD_NAMES[method], fontsize=7)
        a.set_xticks([0, 1], ["A", "C"], fontsize=7); a.set_yticks([0, 1], ["A", "C"], fontsize=7)
    axes[0].set_ylabel("Real", fontsize=7)
    fig.supxlabel("Predicción (A = abierto, C = cerrado)", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_roc(agg, path):
    if not agg["roc"]:
        return
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    for key, name in (("ear", "EAR"), ("cnn", "CNN")):
        (fpr, tpr, _), auc = agg["roc"][key]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Salida LaTeX (paper/generated)
# ---------------------------------------------------------------------------
def tex_escape(s):
    return str(s).replace("\\", "/").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def save_tex(path, text):
    """Guarda un fragmento LaTeX usando coma decimal (convención en español): 97.3 -> 97{,}3."""
    path.write_text(re.sub(r"(?<=\d)\.(?=\d)", "{,}", text), encoding="utf-8")


def pct(x):
    return "--" if x is None or np.isnan(x) else f"{100 * x:.1f}"


def macros_tex(macros):
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n"


# Prefijos de macros por método ("CnnVid" para no chocar con las macros de la CNN en MRL)
PREFIX = {"ear_fixed": "EarFixed", "ear_adaptive": "EarAdapt", "cnn": "CnnVid", "fusion": "Fusion"}


def write_tex(agg, results, sources):
    g = C.PAPER_GEN_DIR
    M = agg["methods"]
    best = max(C.METHODS, key=lambda k: M[k]["f1"])
    best_blink = max(C.METHODS, key=lambda k: M[k]["blink_f1"])
    best_fa = min(C.METHODS, key=lambda k: M[k]["fa_per_min"])

    rows = []
    for method in C.METHODS:
        s = M[method]
        cells = [pct(s["accuracy"]), pct(s["precision"]), pct(s["recall"]), pct(s["f1"]),
                 pct(s["blink_precision"]), pct(s["blink_recall"]), pct(s["blink_f1"]),
                 f"{s['fa_per_min']:.2f}"]
        for col, who in ((3, best), (6, best_blink), (7, best_fa)):
            if method == who:
                cells[col] = r"\textbf{" + cells[col] + "}"
        rows.append(f"{C.METHOD_NAMES[method]} & " + " & ".join(cells) + r" \\")
    save_tex(g / "tabla_metodos.tex", "\n".join(rows) + "\n")

    vrows = []
    for r in results:
        src = sources.get(r["video"], {})
        f1s = []
        for method in C.METHODS:
            _, _, bf = blink_prf(r["methods"][method], r["n_blinks"])
            f1s.append(pct(bf))
        vrows.append(" & ".join([tex_escape(r["video"]), tex_escape(src.get("source", "--")),
                                 f"{r['duration_min']:.1f}", f"{100 * r['face_rate']:.1f}",
                                 str(r["n_blinks"])] + f1s) + r" \\")
    save_tex(g / "tabla_videos.tex", "\n".join(vrows) + "\n")

    roc = agg["roc"]
    macros = {
        "NVideos": agg["n_videos"], "MinutosVideo": f"{agg['total_minutes']:.1f}",
        "NBlinks": agg["n_blinks"], "NFramesValid": f"{agg['n_valid_frames']:,}".replace(",", "\\,"),
        "NFramesClosed": f"{agg['n_closed_frames']:,}".replace(",", "\\,"),
        "NMicro": agg["n_microsleep_events"], "NYawn": agg["n_yawn_events"],
        "MejorMetodo": C.METHOD_NAMES[best], "MejorMetodoBlink": C.METHOD_NAMES[best_blink],
        "MejorMetodoFA": C.METHOD_NAMES[best_fa],
        "AucEarVideo": f"{roc['ear'][1]:.3f}" if roc else "--",
        "AucCnnVideo": f"{roc['cnn'][1]:.3f}" if roc else "--",
        "FpsVideos": f"{agg['fps']:.0f}",
        "UmbralAdaptMedio": f"{agg['mean_adaptive_threshold']:.3f}",
    }
    for method, p in PREFIX.items():
        s = M[method]
        macros.update({
            f"{p}Fone": pct(s["f1"]), f"{p}Prec": pct(s["precision"]), f"{p}Rec": pct(s["recall"]),
            f"{p}BlinkF": pct(s["blink_f1"]), f"{p}BlinkP": pct(s["blink_precision"]),
            f"{p}BlinkR": pct(s["blink_recall"]), f"{p}FA": f"{s['fa_per_min']:.2f}",
            f"{p}NFA": s["false_alarms"], f"{p}MicroTP": s["event_tp"],
            f"{p}Latency": "--" if np.isnan(s["latency_mean"]) else f"{s['latency_mean']:.2f}",
        })
    save_tex(g / "macros_video.tex", macros_tex(macros))


def write_cnn_tex():
    """Macros y tabla de la CNN a partir de results/cnn_metrics.json."""
    path = C.RESULTS_DIR / "cnn_metrics.json"
    if not path.exists():
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    cm = m["confusion_matrix"]
    th = lambda n: f"{n:,}".replace(",", "\\,")
    macros = {
        "CnnAcc": pct(m["accuracy"]), "CnnPrec": pct(m["precision"]), "CnnRec": pct(m["recall"]),
        "CnnFone": pct(m["f1"]), "CnnAuc": f"{m['auc']:.3f}", "CnnParams": th(m["n_params"]),
        "CnnEpochs": m["epochs"], "CnnTrainMin": f"{m['train_minutes']:.0f}",
        "CnnPerEpoch": th(m.get("samples_per_epoch", m["n_train"])),
        "CnnLatency": f"{m['latency_ms_pair']:.2f}",
        "NTrain": th(m["n_train"]), "NVal": th(m["n_val"]), "NTest": th(m["n_test"]),
        "NSubTrain": len(m["split_subjects"]["train"]), "NSubVal": len(m["split_subjects"]["val"]),
        "NSubTest": len(m["split_subjects"]["test"]),
        "CmTN": cm[0][0], "CmFP": cm[0][1], "CmFN": cm[1][0], "CmTP": cm[1][1],
    }
    save_tex(C.PAPER_GEN_DIR / "macros_cnn.tex", macros_tex(macros))
    rows = []
    names = {"gafas": "Gafas", "reflejos": "Reflejos", "iluminacion": "Iluminación"}
    for group, vals in m["subgroups"].items():
        for lab, v in vals.items():
            rows.append(f"{names[group]} & {lab} & {th(v['n'])} & {pct(v['accuracy'])} \\\\")
    save_tex(C.PAPER_GEN_DIR / "tabla_subgrupos.tex", "\n".join(rows) + "\n")
    print("Tablas de la CNN generadas en", C.PAPER_GEN_DIR)


def main():
    write_cnn_tex()
    videos = [v for v in list_videos() if v.with_name(v.stem + "_labels.csv").exists()]
    if not videos:
        raise SystemExit("No hay videos etiquetados en data/videos (ver README).")

    sources = {}
    src_file = C.VIDEOS_DIR / "sources.csv"
    if src_file.exists():
        with open(src_file, newline="", encoding="utf-8") as f:
            sources = {r["name"]: r for r in csv.DictReader(f)}

    results = [evaluate_video(v) for v in videos]
    agg = aggregate(results)

    shown = fig_timeline(results, C.PAPER_FIG_DIR / "senales_video.pdf")
    fig_confusions(agg, C.PAPER_FIG_DIR / "confusion_metodos.pdf")
    fig_roc(agg, C.PAPER_FIG_DIR / "roc_video.pdf")
    write_tex(agg, results, sources)
    save_tex(C.PAPER_GEN_DIR / "macros_figura.tex", macros_tex({"VideoFigura": tex_escape(shown)}))

    clean = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}
    out = {"aggregate": {k: v for k, v in agg.items() if k != "roc"},
           "auc": {k: v[1] for k, v in agg["roc"].items()},
           "videos": [clean(r) for r in results]}
    (C.RESULTS_DIR / "video_metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print(f"\n{agg['n_videos']} videos, {agg['total_minutes']:.1f} min, {agg['n_blinks']} parpadeos, "
          f"{agg['n_microsleep_events']} microsueños, {agg['n_yawn_events']} bostezos")
    print(f"{'Método':<26}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7} |{'P.par':>7}{'R.par':>7}"
          f"{'F1.par':>7} |{'FA/min':>7}")
    for method in C.METHODS:
        s = agg["methods"][method]
        print(f"{C.METHOD_NAMES[method]:<26}{100*s['accuracy']:7.1f}{100*s['precision']:7.1f}"
              f"{100*s['recall']:7.1f}{100*s['f1']:7.1f} |{100*s['blink_precision']:7.1f}"
              f"{100*s['blink_recall']:7.1f}{100*s['blink_f1']:7.1f} |{s['fa_per_min']:7.2f}")
    for r in results:
        print(f"  {r['video']:<8} rostro {100*r['face_rate']:5.1f}%  parpadeos {r['n_blinks']:3d}  " +
              "  ".join(f"{k}:{100*blink_prf(r['methods'][k], r['n_blinks'])[2]:5.1f}" for k in C.METHODS))
    print("AUC por frame:", {k: round(v[1], 3) for k, v in agg["roc"].items()})
    print(f"Umbral adaptativo medio: {agg['mean_adaptive_threshold']:.3f}   FPS medio: {agg['fps']:.1f}")


if __name__ == "__main__":
    main()
