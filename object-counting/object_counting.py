"""Count objects in a image using thresholding and contours."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = PROJECT_DIR / "data" / "coins.png"
DEFAULT_OUTPUT = PROJECT_DIR / "output" / "object_counting.png"
THRESHOLDS = (100, 150)
MIN_AREA = 200


def count_objects(image: np.ndarray, threshold: int, kernel: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    result = image.copy()
    count = 0
    for contour in contours:
        if cv2.contourArea(contour) > MIN_AREA:
            x, y, width, height = cv2.boundingRect(contour)
            cv2.rectangle(
                result, (x, y), (x + width, y + height), (0, 255, 0), 2
            )
            count += 1
    return mask, result, count


def main():
    parser = ArgumentParser(description="Count objects in a local image")
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show", action="store_true", help="Open the figure window")
    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        parser.error(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Original")
    axes[1, 0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Grayscale")

    for column, threshold in enumerate(THRESHOLDS, start=1):
        mask, result, count = count_objects(image, threshold, kernel)
        axes[0, column].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[0, column].set_title(f"Threshold = {threshold}")
        axes[1, column].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axes[1, column].set_title(f"Objects = {count}, T = {threshold}")
        print(f"Threshold {threshold}: {count} objects")

    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Saved figure: {output_path}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
