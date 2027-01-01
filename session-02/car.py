import cv2

img = cv2.imread('scene.png')
print('Shape:', img.shape)
x1, y1, x2, y2 = 400, 485, 1040, 865
roi = img[y1:y2, x1:x2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
flip = cv2.flip(img, 1)
final = img.copy()
color = (0, 165, 255)
cv2.rectangle(final, (x1, y1), (x2-1, y2-1), color, 6)
cv2.putText(final, 'CAR', (x1, y1-15),
            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 5)
for name, data in [('car', roi), ('gray', gray),
                   ('final', final), ('flip', flip)]:
    if not cv2.imwrite(name + '.png', data):
        raise OSError(name)
    print(name + '.png', data.shape)
