"""Entraînement et inférence, indépendants de la fenêtre."""
import json
from pathlib import Path
import random
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
ORIGINAL_TESTS = [DATA / name for name in ("pikachu/10.png", "lucario/17.jpg", "cosmog/14.png")]
TESTS = [*ORIGINAL_TESTS, DATA / "elektek/36.png"]
CACHE = ROOT / "models" / "interface"
MODEL = CACHE / "pokemon.keras"
INFO = CACHE / "metrics.json"
SIZE = 200
BATCH = 8
EPOCHS = 20


def samples():
    classes = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    files = [(p, i) for i, name in enumerate(classes)
             for p in sorted((DATA / name).iterdir())
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p not in ORIGINAL_TESTS]
    random.Random(42).shuffle(files)
    split = len(files) // 5
    # Conserver la répartition initiale pour comparer les versions du réseau.
    # Élektek 36 faisait partie de la validation, on le réserve désormais au test.
    training = [item for item in files[split:] if item[0] not in TESTS]
    validation = [item for item in files[:split] if item[0] not in TESTS]
    return classes, training, validation


def pixels(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as source:
        rgba = source.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(rgb.resize((SIZE, SIZE)), dtype="float32")


def train(tf, classes, training, validation, report):
    import numpy as np
    from tensorflow.keras import layers

    def arrays(items):
        return np.stack([pixels(p) for p, _ in items]), np.array([i for _, i in items])

    report(1, "Préparation des images d’apprentissage et de validation")
    x, y = arrays(training)
    val = arrays(validation)
    model = tf.keras.Sequential([layers.Rescaling(1 / 255, input_shape=(SIZE, SIZE, 3))])
    for filters in (128, 64, 32, 16):
        model.add(layers.Conv2D(filters, 4, activation="relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(len(classes), activation="softmax"))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    class Progress(tf.keras.callbacks.Callback):
        validation_summary = ""

        def on_epoch_begin(self, epoch, logs=None):
            self.epoch = epoch + 1
            report(1, f"Apprentissage · époque {self.epoch} sur {EPOCHS} maximum")

        def on_train_batch_end(self, batch, logs=None):
            report(1, f"Époque {self.epoch}/{EPOCHS} · lot {batch + 1}/{self.params['steps']}"
                   f" · exactitude {logs['accuracy']:.1%}{self.validation_summary}")

        def on_epoch_end(self, epoch, logs=None):
            self.validation_summary = (
                f"\nValidation de l’époque {epoch + 1} · {logs['val_accuracy']:.1%}"
                f" · perte {logs['val_loss']:.4f}"
            )
            report(1, self.validation_summary.strip())

    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                             restore_best_weights=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(MODEL), save_best_only=True)
    INFO.unlink(missing_ok=True)
    history = model.fit(x, y, validation_data=val, epochs=EPOCHS, batch_size=BATCH,
                        verbose=0, callbacks=[Progress(), stop, checkpoint,
                        tf.keras.callbacks.TensorBoard(log_dir=str(ROOT / "logs"), histogram_freq=1)])
    best = int(np.argmin(history.history["val_loss"]))
    info = dict(classes=classes, tests=test_paths(), epochs=len(history.epoch), best=best + 1,
                training=len(training), validation=len(validation),
                **{k: float(v[best]) for k, v in history.history.items()})
    INFO.write_text(json.dumps(info), encoding="utf-8")
    return info


def cached_metrics(classes, training, validation):
    if MODEL.exists() and INFO.exists():
        info = json.loads(INFO.read_text(encoding="utf-8"))
        if (info.get("classes") == classes and info.get("tests") == test_paths()
                and info.get("training") == len(training) and info.get("validation") == len(validation)):
            return info
    return None


def test_paths():
    return [p.relative_to(DATA).as_posix() for p in TESTS]


def recognize(index, report):
    path = TESTS[index]
    report(0, f"{path.name} · conversion en RVB et redimensionnement à {SIZE} × {SIZE} px")
    image = pixels(path)[None, ...]
    report(1, "Initialisation de TensorFlow")
    import tensorflow as tf

    classes, training, validation = samples()
    info = cached_metrics(classes, training, validation)
    if info is None:
        tf.keras.utils.set_random_seed(42)
        info = train(tf, classes, training, validation, report)
    report(1, f"Chargement des poids de l’époque {info['best']}")
    model = tf.keras.models.load_model(MODEL, compile=False)
    report(2, "Normalisation des pixels et extraction des motifs")
    duration = 0
    tensor = image
    shapes = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Flatten):
            report(3, "Calcul des scores et conversion en probabilités par softmax")
        start = perf_counter()
        tensor = layer(tensor)
        duration += perf_counter() - start
        if isinstance(layer, tf.keras.layers.Conv2D):
            shapes.append(list(tensor.shape[1:]))
    scores = tensor.numpy()[0].tolist()
    return dict(info, scores=scores, shapes=shapes, params=model.count_params(),
                ms=round(duration * 1000, 1), batch=BATCH)
