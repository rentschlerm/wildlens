"""Train the on-device plant classifier for one region and export TFLite.

Input : data/classes.json and data/<class_index>/*.jpg  (from fetch.py)
Output: out/<region>.tflite, out/<region>.labels.json, out/metrics.json

Preprocessing contract with the Android app (MainActivity.classify):
  center-crop the photo to a square, resize to 224x224, RGB float32 in 0..255.
  (EfficientNetV2 includes its own normalization layer.)
"""
import json, os, time, pathlib, random
import numpy as np
import tensorflow as tf

T0 = time.time()
BUDGET = float(os.environ.get("TRAIN_BUDGET_MIN", "230")) * 60  # stop fine-tuning after this
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "out"
OUT.mkdir(exist_ok=True)
IMG, BATCH, SEED = 224, 32, 7
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

meta = json.loads((DATA / "classes.json").read_text())
classes, region = meta["classes"], meta["region"]
N = len(classes)
OTHER = next(i for i, c in enumerate(classes) if c["s"] == "__other__")

splits = {"train": [], "val": [], "test": []}
for i in range(N):
    files = sorted(str(p) for p in (DATA / str(i)).glob("*.jpg"))
    random.shuffle(files)
    k = max(2, len(files) // 10)
    splits["test"] += [(f, i) for f in files[:k]]
    splits["val"] += [(f, i) for f in files[k:2 * k]]
    splits["train"] += [(f, i) for f in files[2 * k:]]
print({k: len(v) for k, v in splits.items()}, "classes:", N, flush=True)

def load(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.cast(img, tf.float32)

def center_square(img):
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    s = tf.minimum(h, w)
    img = tf.image.crop_to_bounding_box(img, (h - s) // 2, (w - s) // 2, s, s)
    return tf.image.resize(img, (IMG, IMG), antialias=True)

def aug(img):
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    s = tf.cast(tf.cast(tf.minimum(h, w), tf.float32) * tf.random.uniform([], 0.6, 1.0), tf.int32)
    img = tf.image.random_crop(img, tf.stack([s, s, 3]))
    img = tf.image.resize(img, (IMG, IMG), antialias=True)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 25.0)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    return tf.clip_by_value(img, 0.0, 255.0)

def ds(items, train):
    paths = tf.constant([p for p, _ in items]); labels = tf.constant([l for _, l in items])
    d = tf.data.Dataset.from_tensor_slices((paths, labels))
    if train:
        d = d.shuffle(len(items), seed=SEED, reshuffle_each_iteration=True)
    d = d.map(lambda p, l: ((aug if train else center_square)(load(p)), l), num_parallel_calls=tf.data.AUTOTUNE)
    d = d.ignore_errors()
    return d.batch(BATCH).prefetch(tf.data.AUTOTUNE)

counts = np.bincount([l for _, l in splits["train"]], minlength=N)
cw = {i: float(len(splits["train"]) / (N * max(c, 1))) for i, c in enumerate(counts)}

base = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", pooling="avg",
                                              input_shape=(IMG, IMG, 3), include_preprocessing=True)
inp = tf.keras.Input((IMG, IMG, 3))
x = base(inp, training=False)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(N, activation="softmax", dtype="float32")(x)
model = tf.keras.Model(inp, out)

# ---- Stage 1: frozen backbone, train the head on cached features (fast on CPU)
base.trainable = False
feat = tf.keras.Model(inp, base(inp, training=False))
def features(items, train, reps=1):
    X, Y = [], []
    for _ in range(reps):
        for xb, yb in ds(items, train):
            X.append(feat(xb, training=False).numpy()); Y.append(yb.numpy())
    return np.concatenate(X), np.concatenate(Y)
Xtr, Ytr = features(splits["train"], True, reps=2)
Xva, Yva = features(splits["val"], False)
print(f"features cached in {(time.time()-T0)/60:.1f} min", flush=True)
head_in = tf.keras.Input((Xtr.shape[1],))
h = tf.keras.layers.Dropout(0.3)(head_in)
h_out = tf.keras.layers.Dense(N, activation="softmax")(h)
head = tf.keras.Model(head_in, h_out)
head.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
head.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=30, batch_size=128, class_weight=cw, verbose=2,
         callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
model.layers[-1].set_weights(head.layers[-1].get_weights())
del Xtr, Ytr

# ---- Stage 2: fine-tune the top of the backbone, within the time budget
base.trainable = True
for layer in base.layers[: int(len(base.layers) * 0.5)]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

class Budget(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        per = (time.time() - self.t) / (epoch + 1)
        left = BUDGET - (time.time() - T0)
        print(f"epoch {epoch+1}: {per/60:.1f} min/epoch, {left/60:.0f} min budget left", flush=True)
        if left < per * 1.1:
            print("time budget reached, stopping fine-tuning", flush=True)
            self.model.stop_training = True
    def on_train_begin(self, logs=None):
        self.t = time.time()

train_ds, val_ds = ds(splits["train"], True), ds(splits["val"], False)
model.compile(tf.keras.optimizers.Adam(1e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
if BUDGET - (time.time() - T0) > 20 * 60:
    model.fit(train_ds, validation_data=val_ds, epochs=12, class_weight=cw, verbose=2,
              callbacks=[Budget(), tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=1)])

# ---- Evaluate
def probs(items):
    P, Y = [], []
    for xb, yb in ds(items, False):
        P.append(model(xb, training=False).numpy()); Y.append(yb.numpy())
    return np.concatenate(P), np.concatenate(Y)

Pv, Yv = probs(splits["val"])
Pt, Yt = probs(splits["test"])

def pick_threshold(P, Y, target=0.95):
    top, conf = P.argmax(1), P.max(1)
    ok = (top == Y)
    for t in np.arange(0.30, 0.99, 0.01):
        m = (conf >= t) & (top != OTHER)
        if m.sum() >= 20 and ok[m].mean() >= target:
            return float(round(t, 2))
    return 0.9
TH = pick_threshold(Pv, Yv)

def report(P, Y):
    top = P.argmax(1); conf = P.max(1)
    top3 = np.argsort(-P, 1)[:, :3]
    known = Y != OTHER
    m = (conf >= TH) & (top != OTHER)
    return {
        "images": int(len(Y)),
        "top1": round(float((top == Y)[known].mean()), 4),
        "top3": round(float((top3 == Y[:, None]).any(1)[known].mean()), 4),
        "confident_threshold": TH,
        "confident_share": round(float(m[known].mean()), 4),
        "confident_accuracy": round(float((top == Y)[m].mean()) if m.any() else 0.0, 4),
        "other_rejected": round(float(((top == OTHER) | (conf < TH))[~known].mean()) if (~known).any() else 0.0, 4),
    }
per_class = []
for i, c in enumerate(classes):
    m = Yt == i
    if m.any():
        per_class.append({"s": c["s"], "train_photos": int(counts[i]), "test": int(m.sum()),
                          "top1": round(float((Pt.argmax(1) == i)[m].mean()), 3)})
metrics = {"region": region, "val": report(Pv, Yv), "test": report(Pt, Yt),
           "minutes": round((time.time() - T0) / 60, 1), "per_class": sorted(per_class, key=lambda r: r["top1"])}
print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=1), flush=True)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))

# ---- Export
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
tfl = conv.convert()
(OUT / f"{region}.tflite").write_bytes(tfl)
version = time.strftime("%Y%m%d%H%M")
(OUT / f"{region}.labels.json").write_text(json.dumps({
    "region": region, "version": version, "input": IMG, "threshold": TH,
    "labels": [c["s"] for c in classes],
    "test_top1": metrics["test"]["top1"], "test_top3": metrics["test"]["top3"],
    "confident_accuracy": metrics["test"]["confident_accuracy"],
}, ensure_ascii=False))

# sanity check the TFLite model agrees with Keras
it = tf.lite.Interpreter(model_content=tfl); it.allocate_tensors()
xb, _ = next(iter(ds(splits["test"][:8], False)))
it.set_tensor(it.get_input_details()[0]["index"], xb[:1].numpy())
it.invoke()
a = it.get_tensor(it.get_output_details()[0]["index"])[0].argmax()
b = model(xb[:1], training=False).numpy()[0].argmax()
print(f"tflite {len(tfl)/1e6:.1f} MB, agrees with keras: {a == b}", flush=True)
