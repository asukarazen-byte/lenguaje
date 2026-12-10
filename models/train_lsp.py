"""
Entrenamiento de un modelo temporal LSP para seña.
----------------------------------------------------
Entrada: uno o varios archivos JSON exportados desde la web
         ("Captura de muestras" → "Descargar JSON").
Salida:  models/lsp/model.json + pesos (TensorFlow.js) y models/lsp/labels.json

Requisitos recomendados (entorno aislado):
    python -m venv .venv && source .venv/bin/activate
    pip install "tensorflow==2.15.*" "tensorflowjs==4.*" numpy scikit-learn

Uso:
    python models/train_lsp.py datos/*.json --out models/lsp

Después, en models/manifest.json pon "enabled": true.
"""
import argparse
import glob
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

FEATURES_PER_FRAME = 132


def load(paths):
    X, y, seq_len = [], [], None
    for pattern in paths:
        for path in glob.glob(pattern):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("featureSpec") != "sena-v1":
                raise ValueError(f"{path}: especificación de características distinta de sena-v1")
            seq_len = seq_len or data["sequenceLength"]
            if data["sequenceLength"] != seq_len:
                raise ValueError(f"{path}: longitud de secuencia distinta ({data['sequenceLength']} vs {seq_len})")
            for s in data["samples"]:
                frames = np.asarray(s["frames"], dtype=np.float32)
                if frames.shape != (seq_len, FEATURES_PER_FRAME):
                    continue
                X.append(frames)
                y.append(s["label"])
    if not X:
        raise SystemExit("No se encontraron muestras válidas.")
    return np.stack(X), np.asarray(y), seq_len


def mirror(X):
    """Aumento de datos: intercambia mano derecha/izquierda y refleja x.
    Úsalo SOLO si en tu vocabulario la seña es equivalente con la mano no dominante."""
    Xm = X.copy()
    right, left = Xm[..., :66].copy(), Xm[..., 66:].copy()
    Xm[..., :66], Xm[..., 66:] = left, right
    for o in (0, 66):
        Xm[..., o + 1] = np.where(Xm[..., o] > 0, 1.0 - Xm[..., o + 1], 0.0)  # muñeca x
        Xm[..., o + 3:o + 66:3] *= -1.0                                         # x relativos
    return Xm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="models/lsp")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--mirror", action="store_true", help="aumentar datos con la mano opuesta")
    args = ap.parse_args()

    import tensorflow as tf
    import tensorflowjs as tfjs

    X, y, seq_len = load(args.inputs)
    labels = sorted(set(y))
    idx = {l: i for i, l in enumerate(labels)}
    yi = np.asarray([idx[l] for l in y])
    counts = {l: int((y == l).sum()) for l in labels}
    print(f"{len(X)} muestras · {len(labels)} señas · secuencia {seq_len}")
    print("Muestras por seña:", counts)

    Xtr, Xva, ytr, yva = train_test_split(X, yi, test_size=0.2, stratify=yi, random_state=42)
    if args.mirror:
        Xtr, ytr = np.concatenate([Xtr, mirror(Xtr)]), np.concatenate([ytr, ytr])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, FEATURES_PER_FRAME)),
        tf.keras.layers.LSTM(96, return_sequences=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        Xtr, ytr, validation_data=(Xva, yva), epochs=args.epochs, batch_size=32,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True)],
    )
    loss, acc = model.evaluate(Xva, yva, verbose=0)
    print(f"Exactitud en validación: {acc:.3f}")

    os.makedirs(args.out, exist_ok=True)
    tfjs.converters.save_keras_model(model, args.out)
    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"Modelo guardado en {args.out}. Activa 'lsp.enabled' en models/manifest.json.")


if __name__ == "__main__":
    main()
