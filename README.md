# 🛣️ RoadScan — Détection de nids-de-poule par CNN

Projet du module *Logique floue et réseaux de neurones* — ENISo, Informatique Appliquée.
Oumayma Sfaxi · Ben Nhila Chebil — encadré par M. Mehrez Abdellaoui.

Classification d'une photo de route en **route saine** / **nid-de-poule**, comparaison d'un CNN construit à la main
(**PotholeNet**) et d'un modèle pré-entraîné (**MobileNetV2**), explication par **Grad-CAM**, démonstration **Streamlit**.

## Résultats (groupe de test, 712 images, seuil 0,5)

| Modèle | Exactitude | Précision | Rappel | F1 | AUC | Paramètres | Latence CPU |
|---|---|---|---|---|---|---|---|
| PotholeNet (CNN from scratch) | 99.2 % | 98.6 % | 99.7 % | 99.2 % | 0.996 | 0.86 M | 170 ms |
| MobileNetV2 (transfer learning) | 99.3 % | 100.0 % | 98.6 % | 99.3 % | 1.000 | 2.26 M | 302 ms |

Test de McNemar entre les deux modèles : p = 1.0000. Modèle retenu (sur la validation) : **MobileNetV2 (transfer learning)**.

## Données
Normal-Pothole dataset (Zenodo, VIT-AP University, 2024) — 2500 routes normales, 2500 nids-de-poule.
Doublons exacts et quasi-doublons (dHash) traités avant le découpage 70/15/15 stratifié par groupes (graine 42) — voir `reports/split.csv`.

## Structure
```
app/            application Streamlit (streamlit_app.py) + core.py (prétraitement, Grad-CAM)
models/         modèles .keras (float32), versions TFLite, metadata.json
reports/        metrics.json, historiques d'entraînement, figures
notebooks/      notebook Colab complet
```

## Lancer la démo
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
