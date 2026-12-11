"""Grad-CAM for the MobileNetV2 pneumonia classifier.

Usage:
  python gradcam.py --model outputs/final.keras --images a.jpeg b.jpeg --out_dir outputs/gradcam
"""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = 224
LAST_CONV = "out_relu"  # last conv feature map of MobileNetV2 (7x7x1280)


def load(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG, IMG))
    raw = img.numpy().astype("uint8")
    return raw, preprocess_input(img.numpy())[None, ...]


def gradcam(model, x):
    grad_model = keras.Model(model.inputs,
                             [model.get_layer(LAST_CONV).output, model.output])
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x)
        score = pred[:, 0]  # P(pneumonia); sigmoid output
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))          # (1, C)
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG, IMG)).numpy()[..., 0]
    return cam, float(pred[0, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out_dir", default="outputs/gradcam")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(a.model)

    for p in a.images:
        raw, x = load(p)
        cam, prob = gradcam(model, x)
        label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
        fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
        axs[0].imshow(raw); axs[0].set_title("Input")
        axs[1].imshow(cam, cmap="jet"); axs[1].set_title("Grad-CAM")
        axs[2].imshow(raw); axs[2].imshow(cam, cmap="jet", alpha=0.4)
        axs[2].set_title(f"{label}  (p={prob:.2f})")
        for ax in axs: ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"{Path(p).stem}_gradcam.png", dpi=150)
        plt.close(fig)
        print(p, label, f"{prob:.3f}")


if __name__ == "__main__":
    main()
