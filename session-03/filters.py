import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('scene.png')
print('Shape:', img.shape)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gauss = cv2.GaussianBlur(gray, (5, 5), 0)
median = cv2.medianBlur(gray, 5)
bright = cv2.add(gray, 40)
low = cv2.Canny(gauss, 50, 100)
high = cv2.Canny(gauss, 100, 200)
print('Edge pixels:', np.count_nonzero(low),
      np.count_nonzero(high))
print('Clipped pixels:', np.count_nonzero(gray > 215))

fig, axes = plt.subplots(3, 2, figsize=(10, 12))
titles = ['Gray', 'Brightness +40', 'Gaussian 5x5',
          'Median 5x5', 'Canny 50 / 100', 'Canny 100 / 200']
items = [gray, bright, gauss, median, low, high]
for ax, title, arr in zip(axes.flat, titles, items):
    ax.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax.set_title(title, fontsize=15)
    ax.axis('off')
fig.tight_layout()
fig.savefig('filters.png', dpi=180)
