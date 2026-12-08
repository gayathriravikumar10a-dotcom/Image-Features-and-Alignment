import cv2
import numpy as np

from modules.feature_matching import match_features

# Create a synthetic image with distinctive shapes
image1 = np.zeros((400, 400, 3), dtype=np.uint8)

cv2.rectangle(image1, (50, 50), (200, 200), (255, 255, 255), 3)
cv2.circle(image1, (280, 120), 60, (255, 255, 255), 3)
cv2.line(image1, (50, 300), (350, 300), (255, 255, 255), 3)

cv2.putText(
    image1,
    "FEATURE MATCHING",
    (40, 250),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 255),
    2
)

# Create a slightly translated second image
matrix = np.float32([
    [1, 0, 10],
    [0, 1, 10]
])

image2 = cv2.warpAffine(
    image1,
    matrix,
    (400, 400)
)

print("Testing Feature Matching...")

results = match_features(
    image1,
    image2,
    ratio_threshold=0.75,
    nfeatures=1000
)

print("Image 1 keypoints:", len(results["keypoints1"]))
print("Image 2 keypoints:", len(results["keypoints2"]))
print("KNN matches:", len(results["knn_matches"]))
print("Good matches:", results["match_count"])

if results["visualization"] is not None:
    print("Visualization:", results["visualization"].shape)

    cv2.imwrite(
        "outputs/feature_matches.jpg",
        results["visualization"]
    )

    print("Visualization saved to outputs/feature_matches.jpg")

assert results["match_count"] > 0
assert results["visualization"] is not None

print("\nAll Feature Matching tests passed!")
