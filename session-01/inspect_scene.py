import cv2
import matplotlib.pyplot as plt

img = cv2.imread('scene.png')
print('Shape (H, W, C):', img.shape)
print('BGR at [100, 150]:', img[100, 150])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print('Gray at [100, 150]:', gray[100, 150])
cv2.imwrite('gray.png', gray)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax[0].set_title('Original')
ax[1].imshow(gray, cmap='gray', vmin=0, vmax=255)
ax[1].set_title('Grayscale')
for a in ax:
    a.scatter(150, 100, s=90, facecolors='none',
              edgecolors='red', linewidths=1.6)
    a.axis('off')
fig.tight_layout()
fig.savefig('comparison.png', dpi=180)
plt.show()
