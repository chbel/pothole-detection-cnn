"""Utilitaires d'inférence partagés (notebook + application Streamlit).

Source unique pour : chargement d'image, prétraitement 224x224, Grad-CAM, superposition et zone chaude.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

IMG_SIZE = 224
CLASS_NAMES = ("normal", "pothole")
CLASS_LABELS_FR = {"normal": "Route saine", "pothole": "Nid-de-poule"}


def load_pil(source) -> Image.Image:
    """Ouvre une image (chemin ou fichier), applique l'orientation EXIF des smartphones, convertit en RGB."""
    img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def to_model_input(img: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Redimensionne en size x size (bilinéaire) -> uint8 [0, 255]. La normalisation est faite DANS le modèle."""
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) pour un classifieur binaire à sortie logit + sigmoïde.

    On dérive le logit de la classe prédite (logit pour « nid-de-poule », -logit pour « route saine »)
    par rapport aux cartes d'activation de la dernière couche convolutive.
    """

    def __init__(self, model, conv_layer: str, logit_layer: str = "logit"):
        self.model = model
        self.grad_model = keras.Model(
            model.inputs,
            [model.get_layer(conv_layer).output, model.get_layer(logit_layer).output],
        )

    def compute(self, x_uint8: np.ndarray, threshold: float = 0.5):
        x = tf.convert_to_tensor(np.asarray(x_uint8, dtype=np.float32)[None])
        with tf.GradientTape() as tape:
            conv, logit = self.grad_model(x, training=False)
            logit = tf.reshape(tf.cast(logit, tf.float32), [-1])[0]
            prob = tf.sigmoid(logit)
            score = logit if float(prob) >= threshold else -logit
        grads = tape.gradient(score, conv)
        conv = tf.cast(conv, tf.float32)[0]
        grads = tf.cast(grads, tf.float32)[0]
        weights = tf.reduce_mean(grads, axis=(0, 1))
        cam = tf.nn.relu(tf.reduce_sum(conv * weights, axis=-1)).numpy()
        cam = cam / (cam.max() + 1e-8)
        return float(prob), cam


def heatmap_rgb(cam: np.ndarray, size_wh):
    cam_r = np.clip(cv2.resize(cam.astype(np.float32), size_wh, interpolation=cv2.INTER_CUBIC), 0, 1)
    color = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)[..., ::-1]
    return cam_r, color


def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45):
    h, w = img_rgb.shape[:2]
    cam_r, color = heatmap_rgb(cam, (w, h))
    out = img_rgb.astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8), cam_r, color


def hot_zone(cam_r: np.ndarray, level: float = 0.5):
    """Localisation approximative : plus grande région où la carte Grad-CAM dépasse `level`.
    Retourne (boîte (x, y, w, h) ou None, fraction de l'image couverte)."""
    mask = (cam_r >= level).astype(np.uint8)
    area = float(mask.mean())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, area
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return (int(x), int(y), int(w), int(h)), area


def draw_box(img: np.ndarray, box, color=(255, 255, 255)):
    out = img.copy()
    if box is None:
        return out
    x, y, w, h = box
    t = max(2, int(0.006 * max(img.shape[:2])))
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 0), t + 2)
    cv2.rectangle(out, (x, y), (x + w, y + h), color, t)
    return out


def load_metadata(models_dir) -> dict:
    return json.loads((Path(models_dir) / "metadata.json").read_text(encoding="utf-8"))


class Engine:
    """Charge un modèle exporté + Grad-CAM et analyse une photo complète."""

    def __init__(self, models_dir, key: str):
        self.models_dir = Path(models_dir)
        self.meta = load_metadata(self.models_dir)
        self.key = key
        self.cfg = self.meta["models"][key]
        self.model = keras.models.load_model(self.models_dir / self.cfg["file"], compile=False)
        self.cam = GradCAM(self.model, self.cfg["gradcam_layer"])
        self.cam.compute(np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8))  # pré-chauffage

    def analyze(self, pil_img: Image.Image, threshold: float = 0.5, alpha: float = 0.45, max_side: int = 1024):
        x = to_model_input(pil_img)                      # même prétraitement que l'entraînement
        t0 = time.perf_counter()
        prob, cam = self.cam.compute(x, threshold)
        latency_ms = (time.perf_counter() - t0) * 1000
        disp = pil_img.copy()
        disp.thumbnail((max_side, max_side))
        rgb = np.asarray(disp)
        over, cam_r, heat = overlay(rgb, cam, alpha)
        box, area = hot_zone(cam_r)
        label = "pothole" if prob >= threshold else "normal"
        return {
            "prob_pothole": prob,
            "label": label,
            "label_fr": CLASS_LABELS_FR[label],
            "confidence": prob if label == "pothole" else 1 - prob,
            "threshold": threshold,
            "latency_ms": latency_ms,
            "image": rgb,
            "heatmap": heat,
            "overlay": over,
            "box": box,
            "hot_area": area,
            "cam": cam,
        }
