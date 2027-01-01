import cv2
import numpy as np

def enhance(image, amount, mode):
    if not -255 <= amount <= 255:
        raise ValueError('Choose a value from -255 to 255')
    shifted = image.astype(np.int16) + amount
    result = np.clip(shifted, 0, 255).astype('uint8')
    if mode == 'median':
        return cv2.medianBlur(result, 5)
    if mode == 'gaussian':
        return cv2.GaussianBlur(result, (5, 5), 0)
    if mode == 'none':
        return result
    raise ValueError('Unknown filter')

if __name__ == '__main__':
    img = cv2.imread('scene.png')
    level = int(input('Brightness (-255 to 255): '))
    choice = input('Filter (median/gaussian/none): ').strip().lower()
    output = enhance(img, level, choice)
    if not cv2.imwrite('enhanced.png', output):
        raise OSError('Cannot save image')
    print('Saved enhanced.png', level, choice, output.shape)
