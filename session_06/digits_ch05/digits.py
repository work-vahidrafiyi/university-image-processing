import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
def split(features, labels):
    return train_test_split(features, labels, test_size=.2,
                            stratify=labels, random_state=42)

a, b, c, d = split(X, y)
lr = LogisticRegression(max_iter=3000).fit(a, c)
cm = confusion_matrix(d, lr.predict(b))
print('Accuracy:', format(lr.score(b, d), '.2%'))
print(cm)
errors = cm.sum(axis=1) - cm.diagonal()
for digit in np.argsort(-errors, kind='stable')[:2]:
    print('Digit', digit, 'errors:', errors[digit])
off = cm.copy()
np.fill_diagonal(off, 0)
i, j = np.unravel_index(off.argmax(), off.shape)
print('Most common:', i, '->', j, off[i, j])

# Reserve one unseen example before splitting.
a, b, c, d = split(X[:-1], y[:-1])
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
print('Train, test, reserved label:', len(c), len(d), y[-1])
for ax, name, model in zip(axes, ['Logistic', 'Linear SVM'],
                          [lr, SVC(kernel='linear')]):
    model.fit(a, c)
    guess = model.predict(X[-1:])[0]
    score = model.score(b, d)
    print(name, f'{score:.2%}', 'new:', guess)
    ConfusionMatrixDisplay.from_estimator(
        model, b, d, ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name} | {score:.2%}')
fig.tight_layout()
fig.savefig('matrices.png', dpi=180)
plt.imsave('new.png', X[-1].reshape(8, 8), cmap='gray')
