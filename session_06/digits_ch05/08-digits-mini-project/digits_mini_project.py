"""Slide 15: compare two classifiers and predict a held-out digit image."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_DIR / "digit_classification.png"


def main():
    parser = ArgumentParser(description="Compare classifiers on handwritten digits")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show", action="store_true", help="Open the figure window")
    args = parser.parse_args()

    digits = load_digits()

    # Reserve one image before creating either the training or test set.
    new_image = digits.images[-1]
    new_label = digits.target[-1]
    X, y = digits.data[:-1], digits.target[:-1]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = (
        ("Logistic Regression", LogisticRegression(max_iter=3000)),
        ("Linear SVM", SVC(kernel="linear")),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    predictions = []
    max_class_count = max((y_test == digit).sum() for digit in digits.target_names)

    print(f"Training images: {len(y_train)}, test images: {len(y_test)}")
    print(f"Actual label of the reserved image: {new_label}")
    for ax, (name, model) in zip(axes[:2], models):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        display = ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, labels=digits.target_names, cmap="Blues",
            colorbar=False, ax=ax,
        )
        display.im_.set_clim(0, max_class_count)
        ax.set_title(f"{name}\nTest accuracy: {accuracy:.2%}")

        # Flatten the reserved image in the same order as the training images.
        prediction = model.predict(new_image.reshape(1, -1))[0]
        predictions.append(f"{name}: {prediction}")
        print(f"{name}: accuracy {accuracy:.2%}, reserved image predicted as {prediction}")

    axes[2].imshow(new_image, cmap="gray", interpolation="nearest", vmin=0, vmax=16)
    axes[2].set_title(f"Reserved image (actual: {new_label})\n" + "\n".join(predictions))
    axes[2].axis("off")

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Saved figure: {output_path}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
