"""Slide 13, question 1: load the handwritten digits dataset."""

from sklearn.datasets import load_digits


def main():
    digits = load_digits()
    X, y = digits.data, digits.target

    # Each row in X contains the flattened pixels of one 8x8 image.
    print(f"Feature matrix shape: {X.shape}")
    print(f"Label array shape: {y.shape}")
    print(f"Image shape: {digits.images[0].shape}")
    print(f"Digit classes: {digits.target_names.tolist()}")
    print(f"First image label: {y[0]}")


if __name__ == "__main__":
    main()
