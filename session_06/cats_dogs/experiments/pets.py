from pathlib import Path
import cv2
import keras as k
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize
from zipfile import ZipFile

root = Path('cats_and_dogs_filtered')
if not root.exists():
    url = ('https://storage.googleapis.com/tensorflow-1-public/'
           'course2/cats_and_dogs_filtered.zip')
    with ZipFile(k.utils.get_file(origin=url)) as archive:
        archive.extractall('.')

encoder = k.applications.MobileNetV2(input_shape=(128, 128, 3),
            alpha=.35, include_top=False, pooling='avg')
def features(group, n):
    paths = []
    for kind in ['cats', 'dogs']:
        paths += sorted((root/group/kind).glob('*.jpg'))[:n]
    rgb = np.array([cv2.resize(cv2.imread(str(p)), (128, 128))
                    for p in paths])[..., ::-1].copy()
    batch = k.applications.mobilenet_v2.preprocess_input(
        rgb.astype('float32'))
    vec = encoder.predict(batch, batch_size=32, verbose=0)
    return normalize(vec), np.repeat([0, 1], n), rgb, paths

train, labels, _, _ = features('train', 500)
test, actual, images, files = features('validation', 200)
model = LogisticRegression(C=10).fit(train, labels)
pred = model.predict(test)
prob = model.predict_proba(test).max(axis=1)
print('Accuracy:', np.mean(pred == actual))
print(confusion_matrix(actual, pred))
fig, grid = plt.subplots(2, 3, figsize=(9, 6))
names = ['Cat', 'Dog']
for label, row in enumerate(grid):
    same = actual == label
    good = np.flatnonzero(same & (actual == pred))
    bad = np.flatnonzero(same & (actual != pred))
    for ax, i in zip(row, [good[0], good[1], bad[0]]):
        print(files[i].name, names[pred[i]], round(prob[i], 3))
        ax.imshow(images[i])
        ax.set_title(f'{names[label]} → {names[pred[i]]}  {prob[i]:.1%}',
                     color='teal' if pred[i] == label else 'maroon')
        ax.axis('off')
fig.tight_layout()
fig.savefig('pets.png', dpi=160)
