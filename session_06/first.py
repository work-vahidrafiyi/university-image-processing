import numpy as np
import matplotlib.pyplot as plt

from keras import Sequential, layers, utils
from keras.datasets import mnist
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

utils.set_random_seed(42)

from pathlib import Path

archive = Path(__file__).resolve().parent / "mnist" / "cache" / "datasets" / "mnist.npz"
if archive.is_file():
    with np.load(archive, allow_pickle=False) as data:
        x_train, y_train = data["x_train"], data["y_train"]
        x_test, y_test = data["x_test"], data["y_test"]
else:
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

print("شکل تصاویر آموزشی:", x_train.shape)
print("شکل تصاویر آزمون:", x_test.shape)


fig, axes = plt.subplots(2, 5, figsize=(10, 4))

for digit, ax in enumerate(axes.flat):
    index = np.flatnonzero(y_train == digit)[0]
    ax.imshow(x_train[index], cmap="gray")
    ax.set_title(f"True: {y_train[index]}")
    ax.axis("off")

plt.tight_layout()
plt.show()


def prepare_images(images):
    normalized = images.astype("float32") / 255.0

    return normalized[..., np.newaxis]

X_train = prepare_images(x_train)
X_test = prepare_images(x_test)

print("شکل یک تصویر قبل از آماده‌سازی:", x_train[0].shape)
print("شکل همان تصویر بعد از آماده‌سازی:", X_train[0].shape)
print("کمترین و بیشترین مقدار پیکسل:", X_train.min(), X_train.max())


model = Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, (3, 3), activation="relu"),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),

    layers.Dropout(0.3),

    layers.Dense(10, activation="softmax"),
])

model.summary()


model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=2,
)

epochs = range(1, len(history.history["loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, metric in zip(axes, ["accuracy", "loss"]):
    ax.plot(epochs, history.history[metric], "o-", label="Training")
    ax.plot(epochs, history.history["val_" + metric], "s-", label="Validation")
    ax.set(xlabel="Epoch", ylabel=metric.capitalize(), xticks=list(epochs))
    ax.legend()
    ax.grid(alpha=0.25)

plt.tight_layout()
plt.show()


probabilities = model.predict(X_test, verbose=0)

y_pred = np.argmax(probabilities, axis=1)
digits = np.arange(10)

accuracy = accuracy_score(y_test, y_pred)

recall_per_digit = recall_score(
    y_test, y_pred, labels=digits, average=None, zero_division=0
)

print(f"Accuracy:     {accuracy:.2%}")
print(f"Macro Recall: {recall_per_digit.mean():.2%}")

for digit, score in enumerate(recall_per_digit):
    print(f"Recall [{digit}] = {score:.2%}")


cm = confusion_matrix(y_test, y_pred, labels=digits)

fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay(cm, display_labels=digits).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False
)
ax.set(
    title="MNIST Confusion Matrix",
    xlabel="Predicted digit",
    ylabel="True digit",
)
plt.tight_layout()
plt.show()

errors = cm.copy()
np.fill_diagonal(errors, 0)
print("تعداد کل پیش‌بینی‌های اشتباه:", errors.sum())

if errors.sum() > 0:
    actual, guessed = np.unravel_index(errors.argmax(), errors.shape)
    print(f"پرتکرارترین خطا: مدل {errors[actual, guessed]} بار رقم {actual} را {guessed} خوانده است.")


correct_indices = np.flatnonzero(y_pred == y_test)
wrong_indices = np.flatnonzero(y_pred != y_test)
rng = np.random.default_rng(42)

groups = [("Correct", correct_indices), ("Incorrect", wrong_indices)]

for group_name, indices in groups:
    if len(indices) == 0:
        print(f"{group_name}: 0")
        continue

    chosen = rng.choice(indices, size=min(5, len(indices)), replace=False)
    fig, axes = plt.subplots(
        1, len(chosen), figsize=(2.4 * len(chosen), 2.6), squeeze=False
    )
    fig.suptitle(group_name)

    for ax, i in zip(axes.flat, chosen):
        ax.imshow(x_test[i], cmap="gray")
        ax.set_title(f"True: {y_test[i]} | Pred: {y_pred[i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()
