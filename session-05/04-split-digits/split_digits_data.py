"""Slide 13, question 2: split digits into training and test sets."""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def main():
    X, y = load_digits(return_X_y=True)

    # Keep the class proportions close to those in the full dataset.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training features: {X_train.shape}, labels: {y_train.shape}")
    print(f"Test features: {X_test.shape}, labels: {y_test.shape}")


if __name__ == "__main__":
    main()
