from time import perf_counter
import keras as k
from keras import layers as L
import matplotlib.pyplot as plt
import numpy as np

(a, b), (x, y) = k.datasets.mnist.load_data()
a = a[:8000, ..., None].astype('float32') / 255
x = x[..., None].astype('float32') / 255

def trial(name, filters=32, size=3, pool=True, epochs=3):
    k.backend.clear_session()
    k.utils.set_random_seed(42)
    inp = k.Input((28, 28, 1))
    first = L.Conv2D(filters, size, activation='relu')(inp)
    h = L.MaxPooling2D()(first)
    h = L.Conv2D(64, 3, activation='relu')(h)
    if pool:
        h = L.MaxPooling2D()(h)
    z = L.Dense(128, activation='relu')(L.Flatten()(h))
    out = L.Dense(10, activation='softmax')(L.Dropout(.3)(z))
    net = k.Model(inp, out)
    net.compile('adam', 'sparse_categorical_crossentropy',
                metrics=['accuracy'])
    start = perf_counter()
    hist = net.fit(a[:7000], b[:7000], batch_size=128,
                   validation_data=(a[7000:], b[7000:8000]),
                   epochs=epochs, verbose=0).history
    elapsed = perf_counter() - start
    acc = net.evaluate(x, y, verbose=0, batch_size=256)[1]
    print(name, first.shape[1:], h.shape[1:], net.count_params(),
          f'{elapsed:.2f}s {acc:.2%}', flush=True)
    return hist

trial('Base')
trial('64 filters', filters=64)
trial('5x5', size=5)
trial('One pool', pool=False)
trial('Short', epochs=1)
history = trial('Long', epochs=10)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, key in zip(axes, ['accuracy', 'loss']):
    for prefix in ['', 'val_']:
        values = history[prefix + key]
        print(prefix + key, np.round(values, 4))
        ax.plot(range(1, 11), values, 'o-', label=prefix + key)
    ax.legend()
    ax.set_xlabel('Epoch')
    ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig('learning.png', dpi=170)
