"""RoadScan — démonstration : détection de nids-de-poule par CNN + Grad-CAM."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import core

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"
FIG_DIR, SAMPLES_DIR = REPORTS_DIR / "figures", APP_DIR / "samples"

st.set_page_config(page_title="RoadScan · Nids-de-poule", page_icon="🛣️", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', sans-serif !important; }
.block-container { padding-top: 1.4rem; max-width: 1320px; }
#MainMenu, footer { visibility: hidden; }
.hero { background: radial-gradient(1200px 300px at 0% 0%, #1e3a8a 0%, transparent 60%),
        linear-gradient(120deg, #0b1220 0%, #111827 55%, #1f2937 100%);
        border-radius: 20px; padding: 26px 32px; color: #f8fafc; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, .18); }
.hero .eyebrow { font-size: .72rem; letter-spacing: .18em; text-transform: uppercase; color: #93c5fd; font-weight: 700; }
.hero h1 { font-size: 2.05rem; font-weight: 800; margin: 4px 0 6px; color: #fff; letter-spacing: -.02em; }
.hero p { margin: 0; color: #cbd5e1; font-size: .98rem; max-width: 820px; }
.chips { margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); padding: 5px 12px;
        border-radius: 999px; font-size: .8rem; color: #e2e8f0; }
.chip b { color: #fff; }
.verdict { border-radius: 18px; padding: 22px 24px; border: 1px solid; margin-bottom: 14px; }
.verdict.bad  { background: linear-gradient(180deg, #fff1f2, #ffe4e6); border-color: #fecdd3; }
.verdict.good { background: linear-gradient(180deg, #f0fdf4, #dcfce7); border-color: #bbf7d0; }
.verdict .k { font-size: .72rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700; color: #64748b; }
.verdict .t { font-size: 1.7rem; font-weight: 800; margin: 2px 0 10px; letter-spacing: -.01em; }
.verdict.bad .t { color: #be123c; } .verdict.good .t { color: #15803d; }
.bar { height: 10px; background: rgba(15,23,42,.08); border-radius: 999px; overflow: hidden; }
.bar > div { height: 100%; border-radius: 999px; }
.verdict .s { margin-top: 8px; font-size: .85rem; color: #334155; }
.kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.kpi { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 12px 14px; }
.kpi .k { font-size: .7rem; color: #64748b; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; }
.kpi .v { font-size: 1.25rem; font-weight: 750; color: #0f172a; margin-top: 2px; }
.note { background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #3b82f6; border-radius: 12px;
        padding: 12px 14px; font-size: .86rem; color: #334155; margin-top: 12px; }
.section-title { font-weight: 800; font-size: 1.05rem; color: #0f172a; margin: 6px 0 8px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_meta():
    return core.load_metadata(MODELS_DIR)


@st.cache_data
def load_metrics():
    p = REPORTS_DIR / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_engine(key):
    return core.Engine(MODELS_DIR, key)


meta, metrics = load_meta(), load_metrics()
keys = list(meta["models"])
best = meta.get("best_model", keys[0])

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown("### ⚙️ Réglages")
    key = st.selectbox("Modèle", keys, index=keys.index(best),
                       format_func=lambda k: meta["models"][k]["display_name"] + ("  ★" if k == best else ""))
    cfg = meta["models"][key]
    mode = st.radio("Règle de décision", ["standard", "maintenance"],
                    format_func=lambda m: "Standard — seuil 0,50" if m == "standard"
                    else f"Maintenance — seuil {cfg['threshold_maintenance']:.2f}".replace(".", ","),
                    help="Le mode maintenance abaisse le seuil pour ne rater presque aucun nid-de-poule "
                         f"(rappel ≥ {int(100 * meta.get('target_recall', .97))} % en validation). "
                         "Une fausse alerte sera vérifiée sur place par un agent.")
    threshold = 0.5 if mode == "standard" else float(cfg["threshold_maintenance"])
    alpha = st.slider("Opacité de la carte Grad-CAM", 0.2, 0.8, 0.45, 0.05)
    show_box = st.toggle("Encadrer la zone détectée", value=True)
    st.divider()
    with st.expander("ℹ️ À propos"):
        st.markdown("**Projet** — Module *Logique floue et réseaux de neurones*, ENISo.\n\n"
                    "**Équipe** — Oumayma Sfaxi · Ben Nhila Chebil\n\n"
                    "**Encadrant** — M. Mehrez Abdellaoui\n\n"
                    "**Données** — Normal-Pothole dataset (Zenodo, 2024), 5000 images.")

# ---------------------------------------------------------------- en-tête
acc = cfg.get("test_accuracy")
rec = cfg.get("test_recall")
chips = [f"<span class='chip'>Modèle : <b>{cfg['display_name']}</b></span>"]
if acc is not None:
    chips += [f"<span class='chip'>Exactitude test : <b>{100*acc:.1f} %</b></span>",
              f"<span class='chip'>Rappel test : <b>{100*rec:.1f} %</b></span>"]
chips.append("<span class='chip'>Explicabilité : <b>Grad-CAM</b></span>")
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">ENISo · Réseaux de neurones convolutifs</div>
  <h1>🛣️ RoadScan — détection de nids-de-poule</h1>
  <p>Prenez une route en photo : le modèle indique si elle est <b>saine</b> ou <b>abîmée</b>, avec sa confiance,
  et colore la zone qui a motivé sa décision.</p>
  <div class="chips">{''.join(chips)}</div>
</div>""", unsafe_allow_html=True)

tab_diag, tab_perf = st.tabs(["🔍  Diagnostic d'une photo", "📊  Performance des modèles"])

# ---------------------------------------------------------------- diagnostic
with tab_diag:
    source = st.radio("Source", ["upload", "camera", "sample"], horizontal=True, label_visibility="collapsed",
                      format_func={"upload": "📁 Importer une photo", "camera": "📷 Prendre une photo",
                                   "sample": "🖼️ Exemples"}.get)
    pil = None
    if source == "upload":
        f = st.file_uploader("Photo de la route", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if f is not None:
            pil = core.load_pil(f)
    elif source == "camera":
        f = st.camera_input("Cadrez la chaussée")
        if f is not None:
            pil = core.load_pil(f)
    else:
        samples = sorted(SAMPLES_DIR.glob("*.jpg"))
        if samples:
            nice = {"nid": "Nid-de-poule", "saine": "Route saine", "erreur": "Cas difficile"}
            names = [p.name for p in samples]
            choice = st.selectbox("Image d'exemple (groupe de test)", names,
                                  format_func=lambda n: f"{nice.get(n.split('_')[1], n)} — n° {Path(n).stem.split('_')[-1]}")
            pil = core.load_pil(SAMPLES_DIR / choice)
        else:
            st.warning("Aucun exemple disponible.")

    if pil is None:
        st.markdown("<div class='note'>Importez une photo de route ou utilisez l'appareil photo pour lancer le diagnostic.</div>",
                    unsafe_allow_html=True)
    else:
        with st.spinner("Analyse en cours…"):
            r = get_engine(key).analyze(pil, threshold=threshold, alpha=alpha)
        bad = r["label"] == "pothole"
        color = "#e11d48" if bad else "#16a34a"
        left, right = st.columns([1, 2.2], gap="large")
        with left:
            st.markdown(f"""
            <div class="verdict {'bad' if bad else 'good'}">
              <div class="k">Diagnostic</div>
              <div class="t">{'⚠️ Nid-de-poule détecté' if bad else '✅ Route saine'}</div>
              <div class="bar"><div style="width:{100*r['confidence']:.1f}%;background:{color}"></div></div>
              <div class="s">Confiance : <b>{100*r['confidence']:.1f} %</b></div>
            </div>""", unsafe_allow_html=True)
            zone = f"{100*r['hot_area']:.0f} % de l'image" if bad else "—"
            st.markdown(f"""
            <div class="kpis">
              <div class="kpi"><div class="k">P(nid-de-poule)</div><div class="v">{r['prob_pothole']:.3f}</div></div>
              <div class="kpi"><div class="k">Seuil appliqué</div><div class="v">{r['threshold']:.2f}</div></div>
              <div class="kpi"><div class="k">Temps d'analyse</div><div class="v">{r['latency_ms']:.0f} ms</div></div>
              <div class="kpi"><div class="k">Zone décisive</div><div class="v">{zone}</div></div>
            </div>""", unsafe_allow_html=True)
            st.markdown("""<div class="note"><b>Comment lire la carte ?</b> Les zones rouges sont celles qui ont le plus
            compté. Si elles couvrent le trou, la réponse est fiable. Si elles tombent sur une ombre, un trottoir ou un
            marquage, le modèle s'est probablement trompé : vérifiez sur place.</div>""", unsafe_allow_html=True)
        with right:
            over = core.draw_box(r["overlay"], r["box"]) if (bad and show_box) else r["overlay"]
            t1, t2, t3 = st.tabs(["Superposition Grad-CAM", "Photo d'origine", "Carte de chaleur"])
            t1.image(over)
            t2.image(r["image"])
            t3.image(r["heatmap"])

# ---------------------------------------------------------------- performance
with tab_perf:
    if not metrics:
        st.info("metrics.json introuvable.")
    else:
        names = {k: v["display_name"] for k, v in metrics["models"].items()}
        st.markdown("<div class='section-title'>Tableau comparatif — groupe de test (images jamais vues)</div>",
                    unsafe_allow_html=True)
        rows = []
        for k, v in metrics["models"].items():
            for mode_, lab in [("standard", "standard"), ("maintenance", "maintenance")]:
                t = v["test"][mode_]
                rows.append({"Modèle": names[k], "Décision": f"{lab} ({t['threshold']:.2f})",
                             "Exactitude": f"{100*t['accuracy']:.1f} %", "Précision": f"{100*t['precision']:.1f} %",
                             "Rappel": f"{100*t['recall']:.1f} %", "F1": f"{100*t['f1']:.1f} %", "AUC": f"{t['auc']:.3f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        eff = pd.DataFrame([{"Modèle": names[k], "Paramètres": f"{v['params']:,}".replace(",", " "),
                             "Taille": f"{v['size_mb']:.1f} Mo", "Latence CPU": f"{v['latency_cpu_ms']:.0f} ms",
                             "Entraînement": f"{v['train_time_min']:.1f} min · {v['epochs']} époques"}
                            for k, v in metrics["models"].items()])
        st.dataframe(eff, hide_index=True)
        p = metrics.get("mcnemar_p")
        if p is not None:
            st.caption(f"Test de McNemar : p = {p:.4f} — "
                       f"{'écart significatif' if p < 0.05 else 'écart non significatif'} entre les deux modèles (seuil 5 %).")
        figs = [("fig_metrics_comparison.png", "Comparaison des mesures"), ("fig_confusion_matrices.png", "Matrices de confusion"),
                ("fig_learning_curves.png", "Courbes d'apprentissage"), ("fig_roc_pr.png", "Courbes ROC et précision-rappel"),
                ("fig_gradcam_comparison.png", "Grad-CAM : où regardent les modèles ?"), ("fig_errors.png", "Erreurs analysées"),
                ("fig_sousse.png", "Photos de Sousse")]
        figs = [(FIG_DIR / f, c) for f, c in figs if (FIG_DIR / f).exists()]
        for i in range(0, len(figs), 2):
            cols = st.columns(2, gap="large")
            for col, (path, cap) in zip(cols, figs[i:i + 2]):
                col.markdown(f"<div class='section-title'>{cap}</div>", unsafe_allow_html=True)
                col.image(str(path))
