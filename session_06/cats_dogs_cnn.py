# %% عکس‌ها و پوشه‌ها
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
url = "https://storage.googleapis.com/tensorflow-1-public/course2/cats_and_dogs_filtered.zip"
# از دیتاست محلی استفاده کن و فقط در صورت نبود فایل آن را دانلود کن.
archive = Path(__file__).resolve().parent / "cats_dogs" / "cache" / "datasets" / url.rsplit("/", 1)[-1]
if not archive.is_file():
    archive = Path(keras.utils.get_file(origin=url))
base = archive.parent / "cats_and_dogs_filtered"
if not base.exists():
    with ZipFile(archive) as z:
        z.extractall(archive.parent)

names = ["Cat", "Dog"]
for folder in ("train", "validation"):
    for kind in ("cats", "dogs"):
        print(folder, kind, len(list((base / folder / kind).glob("*.jpg"))))

# %% تقسیم عکس‌ها
def read_photos(folder, **settings):
    return keras.utils.image_dataset_from_directory(
        base / folder, image_size=(128, 128), batch_size=32,
        class_names=["cats", "dogs"], label_mode="binary",
        color_mode="rgb", **settings
    )

train, valid = read_photos("train", validation_split=0.2, subset="both", seed=42)
test = read_photos("validation", shuffle=False)

groups = [set(ds.file_paths) for ds in (train, valid, test)]
print("Train / Validation / Test:", [len(g) for g in groups])
assert [len(g) for g in groups] == [1600, 400, 1000]
assert len(set.union(*groups)) == 3000

# %% دیدن چند تصویر از بخش آموزش
def show_photos(paths, scores=None):
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for i, (ax, path) in enumerate(zip(axes.flat, paths)):
        photo = keras.utils.load_img(path, target_size=(128, 128), interpolation="bilinear")
        actual = int(Path(path).parent.name == "dogs")
        title = names[actual]
        if scores is not None:
            guess = int(scores[i] >= 0.5)
            title = f"True: {title} | Pred: {names[guess]}\nP(Dog) = {scores[i]:.1%}"
        ax.imshow(photo)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

def examples(ds):
    paths = []
    for kind in ("cats", "dogs"):
        photos = sorted(p for p in ds.file_paths if Path(p).parent.name == kind)
        paths.extend(photos[:3])
    return paths

show_photos(examples(train))

# %% ساخت شبکهٔ تشخیص گربه و سگ
photo = keras.Input(shape=(128, 128, 3))
x = layers.Rescaling(1 / 255)(photo)
x = layers.RandomFlip("horizontal")(x)
for filters in (16, 32, 64):
    x = layers.Conv2D(filters, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)

x = layers.Flatten()(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.4)(x)
dog = layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(photo, dog)
model.summary()

# %% آموزش و نگه داشتن وزن‌های بهترین دور بر اساس خطای اعتبارسنجی
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
history = model.fit(train.prefetch(1), validation_data=valid.prefetch(1),
                    epochs=10, callbacks=[stop], shuffle=False, verbose=2)

# %% مقایسهٔ آموزش و اعتبارسنجی
results = history.history
rounds = range(1, len(results["loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, key in zip(axes, ["accuracy", "loss"]):
    ax.plot(rounds, results[key], "o-", label="Train")
    ax.plot(rounds, results["val_" + key], "s-", label="Validation")
    ax.set(xlabel="Epoch", ylabel=key, xticks=list(rounds))
    ax.legend()
    ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# %% آزمون روی هزار عکس جدا
best = int(np.argmin(results["val_loss"]))
print("Best epoch:", best + 1)
print(f"Validation accuracy: {results['val_accuracy'][best]:.2%}")
loss, accuracy = model.evaluate(test, verbose=0)
print(f"Test accuracy: {accuracy:.2%}")
print(f"Test loss: {loss:.4f}")

# %% تشخیص شش عکس خارج از آموزش
def classify(paths):
    images = []
    for path in paths:
        img = keras.utils.load_img(path, target_size=(128, 128), interpolation="bilinear")
        images.append(keras.utils.img_to_array(img))
    return model.predict(np.stack(images), verbose=0).ravel()

paths = examples(test)
scores = classify(paths)
for path, score in zip(paths, scores):
    print(Path(path).name, names[int(score >= 0.5)], f"P(Dog) = {score:.1%}")
show_photos(paths, scores)
