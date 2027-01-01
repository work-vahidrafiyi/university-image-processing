
import cv2
import matplotlib.pyplot as plt

# Read images
faces = cv2.imread("faces.jpg")
objects = cv2.imread("objects.jpg")

if faces is None or objects is None:
    raise FileNotFoundError("Images not found!")

# 1. Edge Detection
face_gray = cv2.cvtColor(faces, cv2.COLOR_BGR2GRAY)
object_gray = cv2.cvtColor(objects, cv2.COLOR_BGR2GRAY)

face_edges = cv2.Canny(face_gray, 100, 200)
object_edges = cv2.Canny(object_gray, 100, 200)

# 2. Face Detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

detected_faces = face_cascade.detectMultiScale(
    face_gray, 1.1, 5
)

face_result = faces.copy()

for x, y, w, h in detected_faces:
    cv2.rectangle(
        face_result, (x, y), (x+w, y+h), (0, 255, 0), 2
    )


# 3. Object Detection
hsv = cv2.cvtColor(objects, cv2.COLOR_BGR2HSV)

# Separate colored objects from white background
mask = cv2.inRange(hsv, (0, 40, 40), (179, 255, 255))

# Connect small gaps in objects
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (7, 7)
)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


contours, _ = cv2.findContours(
    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

object_result = objects.copy()
count = 0

for contour in contours:
    if cv2.contourArea(contour) > 200:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            object_result, (x, y),
            (x+w, y+h), (0, 255, 0), 2
        )
        count += 1

# 4. Show Results
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

images = [
    faces, face_edges, face_result,
    objects, object_edges, object_result
]

titles = [
    "Original Faces",
    "Edge Detection",
    f"Faces Detected: {len(detected_faces)}",
    "Original Objects",
    "Edge Detection",
    f"Objects Detected: {count}"
]

for ax, image, title in zip(axes.flat, images, titles):
    if len(image.shape) == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig("result.png", dpi=150)
plt.show()
