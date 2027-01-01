"""Slide 14, exercise 1: evaluate Logistic Regression and inspect its errors."""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


def main():
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.2, random_state=42,
        stratify=digits.target,
    )

    model = LogisticRegression(max_iter=3000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    labels = digits.target_names
    matrix = confusion_matrix(y_test, y_pred, labels=labels)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print(f"Confusion matrix (rows: actual, columns: predicted, digits: {labels}):")
    print(matrix)

    # Off-diagonal entries count mistakes. Each row describes one true digit.
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    mistakes_by_digit = errors.sum(axis=1)
    ranked_digits = sorted(
        labels, key=lambda digit: (-mistakes_by_digit[digit], digit)
    )

    print("Two digits with the most incorrect predictions:")
    for digit in ranked_digits[:2]:
        print(f"  {digit}: {mistakes_by_digit[digit]} mistakes")

    # Show where the largest individual confusion happened as well.
    most_confused = errors.max()
    if most_confused:
        print(f"Most frequent confusions ({most_confused} each):")
        for actual, predicted in np.argwhere(errors == most_confused):
            print(f"  Actual {labels[actual]} predicted as {labels[predicted]}")


if __name__ == "__main__":
    main()
