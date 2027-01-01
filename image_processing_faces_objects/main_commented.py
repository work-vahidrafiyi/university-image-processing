import cv2
import matplotlib.pyplot as plt

# Load both inputs so the same run can analyze faces and colored objects.
faces = cv2.imread("faces.jpg")
objects = cv2.imread("objects.jpg")

# Stop early if an image is missing; later OpenCV calls need valid image data.
if faces is None or objects is None:
    raise FileNotFoundError("Images not found!")

# Convert to grayscale because Canny detects intensity changes, not colors.
face_gray = cv2.cvtColor(faces, cv2.COLOR_BGR2GRAY)
object_gray = cv2.cvtColor(objects, cv2.COLOR_BGR2GRAY)

# Canny marks sharp brightness changes as edges. Its two inputs here are
# grayscale images; the outputs are binary edge maps (edge or no edge).
# 100 is the lower gradient threshold: a weak edge is kept only when it
# connects to a strong edge. 200 is the upper threshold: gradients above it
# are strong edges. Lower values reveal more edges but can add noise; higher
# values keep fewer, stronger edges and may miss faint boundaries.
face_edges = cv2.Canny(face_gray, 100, 200)
object_edges = cv2.Canny(object_gray, 100, 200)

# Load a pretrained Haar cascade: it scans image regions for face-like patterns.
# The XML file supplies the learned patterns, so no training happens here.
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# detectMultiScale checks several window sizes in the grayscale face image.
# scaleFactor=1.1 makes each scan size 10% larger than the previous one:
# smaller steps can find more sizes but take longer to scan.
# minNeighbors=5 requires nearby detections to support a face candidate:
# raising it rejects more false positives but may also miss real faces.
detected_faces = face_cascade.detectMultiScale(
    face_gray, 1.1, 5
)

# Each detection is (x, y, width, height). Draw on a copy so the original
# remains available; (0, 255, 0) is green in OpenCV's BGR color order,
# and 2 is the rectangle border thickness in pixels.
face_result = faces.copy()

for x, y, w, h in detected_faces:
    cv2.rectangle(
        face_result, (x, y), (x+w, y+h), (0, 255, 0), 2
    )


# Convert objects from BGR to HSV. HSV separates hue (color), saturation
# (color intensity), and value (brightness), making a white background
# easier to exclude using saturation.
hsv = cv2.cvtColor(objects, cv2.COLOR_BGR2HSV)

# inRange creates a binary mask: matching pixels become 255, others 0.
# OpenCV HSV uses H=0..179 and S,V=0..255. H=0..179 accepts every hue;
# S>=40 keeps noticeably colored pixels, and V>=40 removes very dark ones.
# Increasing either minimum removes more pixels, including faint objects;
# decreasing them may include more background or shadow pixels.
mask = cv2.inRange(hsv, (0, 40, 40), (179, 255, 255))

# An elliptical 7x7 kernel defines the neighborhood used by morphology.
# A larger kernel bridges wider gaps but may merge separate nearby objects.
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (7, 7)
)
# MORPH_CLOSE dilates then erodes the mask to fill small holes and gaps.
# This helps one object produce one continuous outer boundary.
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


# Find outlines of the white regions in the mask. RETR_EXTERNAL returns only
# outer contours, avoiding inner holes; CHAIN_APPROX_SIMPLE stores fewer
# points by compressing straight contour segments.
contours, _ = cv2.findContours(
    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Work on a copy so the unmarked objects image can appear beside the result.
object_result = objects.copy()
count = 0

for contour in contours:
    # Area is measured in pixels squared. Ignore regions of 200 or fewer
    # pixels as likely noise; a higher cutoff can miss small real objects.
    if cv2.contourArea(contour) > 200:
        # boundingRect gives the smallest axis-aligned box around the contour.
        # Draw a green 2-pixel box and count this accepted region once.
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            object_result, (x, y),
            (x+w, y+h), (0, 255, 0), 2
        )
        count += 1

# Arrange originals, edges, and detections together for easy comparison.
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

# Show edge maps in grayscale and convert OpenCV's BGR colors for Matplotlib.
for ax, image, title in zip(axes.flat, images, titles):
    if len(image.shape) == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    ax.set_title(title)
    ax.axis("off")

# Save the comparison image and open the plot window.
plt.tight_layout()
plt.savefig("result.png", dpi=150)
plt.show()
