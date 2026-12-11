"""Pneumonia detection from chest X-rays: MobileNetV2 transfer learning.

Dataset: Kaggle "Chest X-Ray Images (Pneumonia)" (Kermany et al.)
Expected layout:  DATA_DIR/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg

Usage:  python train.py --data_dir /path/to/chest_xray
"""
import argparse, json, re, random
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = 224
SEED = 42
CLASSES = ["NORMAL", "PNEUMONIA"]  # label 0 / 1


def set_seed():
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)


def list_split(root: Path):
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((root / c).glob("*")):
            if p.suffix.lower() in (".jpeg", ".jpg", ".png"):
                paths.append(str(p)); labels.append(i)
    return np.array(paths), np.array(labels)


def patient_key(path):
    """Group images from the same patient so they never straddle train/val."""
    m = re.search(r"(person\d+|IM-\d+)", Path(path).name)
    return m.group(1) if m else Path(path).stem


def make_ds(paths, labels, training, batch=32):
    aug = keras.Sequential([
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    def load(p, y):
        img = tf.io.read_file(p)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG, IMG))
        return img, tf.cast(y, tf.float32)

    def prep(img, y):
        return preprocess_input(img), y  # scales to [-1, 1]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model():
    # Flat functional graph (no nested model) so Grad-CAM can reach 'out_relu'.
    base = MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(base.input, out), base


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )


def evaluate(model, ds, y_true, out_dir):
    y_prob = model.predict(ds).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    res = {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float((tp + tn) / cm.sum()),
        "sensitivity_recall_pneumonia": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "precision_pneumonia": float(tp / (tp + fp)) if (tp + fp) else None,
        "confusion_matrix": cm.tolist(),
    }
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    print(json.dumps(res, indent=2))
    (out_dir / "test_metrics.json").write_text(json.dumps(res, indent=2))

    # confusion matrix plot
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"AUC={res['auc']:.3f}"); ax.plot([0, 1], [0, 1], "--", c="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "roc.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--epochs_head", type=int, default=8)
    ap.add_argument("--epochs_finetune", type=int, default=10)
    a = ap.parse_args()
    set_seed()
    root, out = Path(a.data_dir), Path(a.out_dir)
    out.mkdir(exist_ok=True, parents=True)

    # The official 'val' folder has only 16 images -> useless. Re-split train
    # into train/val BY PATIENT instead. Keep official 'test' untouched.
    paths, labels = list_split(root / "train")
    vp, vl = list_split(root / "val")
    paths, labels = np.concatenate([paths, vp]), np.concatenate([labels, vl])
    groups = [patient_key(p) for p in paths]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    tr_idx, va_idx = next(gss.split(paths, labels, groups))
    tp_, tl_ = paths[tr_idx], labels[tr_idx]
    vp_, vl_ = paths[va_idx], labels[va_idx]
    te_p, te_l = list_split(root / "test")
    print(f"train={len(tp_)} val={len(vp_)} test={len(te_p)}")
    print("train class counts:", np.bincount(tl_))

    train_ds = make_ds(tp_, tl_, True)
    val_ds = make_ds(vp_, vl_, False)
    test_ds = make_ds(te_p, te_l, False)

    # Class imbalance (~3:1 pneumonia:normal) -> class weights
    n = np.bincount(tl_)
    cw = {0: len(tl_) / (2 * n[0]), 1: len(tl_) / (2 * n[1])}

    model, base = build_model()
    cbs = [
        keras.callbacks.ModelCheckpoint(out / "best.keras", monitor="val_auc",
                                        mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]

    # Phase 1: train the head only
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs_head,
                   class_weight=cw, callbacks=cbs)

    # Phase 2: fine-tune top of the backbone (BatchNorm kept frozen)
    base.trainable = True
    for l in base.layers[:-30]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs_finetune,
                   class_weight=cw, callbacks=cbs)

    # Training curves
    hist = {k: h1.history[k] + h2.history[k] for k in h1.history}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    axs[0].plot(hist["loss"], label="train"); axs[0].plot(hist["val_loss"], label="val")
    axs[0].set_title("Loss"); axs[0].legend()
    axs[1].plot(hist["auc"], label="train"); axs[1].plot(hist["val_auc"], label="val")
    axs[1].set_title("AUC"); axs[1].legend()
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=150); plt.close(fig)

    model.save(out / "final.keras")
    evaluate(model, test_ds, te_l, out)


if __name__ == "__main__":
    main()
