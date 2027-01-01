import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('coins.png')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
kernel = np.ones((3, 3), np.uint8)
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for (left, right), t in zip(axes, [100, 150]):
    _, mask = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
    for op in [cv2.MORPH_OPEN, cv2.MORPH_CLOSE]:
        mask = cv2.morphologyEx(mask, op, kernel)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours
             if cv2.contourArea(c) > 200]
    marked = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(marked, (x, y), (x+w, y+h), (0, 180, 0), 5)
    cv2.putText(marked, f'Count: {len(boxes)}', (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 180), 4)
    print('T, pixels, count:', t, cv2.countNonZero(mask), len(boxes))
    left.imshow(mask, cmap='gray')
    left.set_title(f'Mask | T = {t}')
    right.imshow(cv2.cvtColor(marked, cv2.COLOR_BGR2RGB))
    right.set_title(f'Objects = {len(boxes)}')
    left.axis('off')
    right.axis('off')
fig.tight_layout()
fig.savefig('count.png', dpi=180)
