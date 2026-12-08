import cv2
import numpy as np

from modules.image_alignment import align_images


# Create a reference image with distinctive features
rng = np.random.default_rng(42)

reference = np.zeros((500, 500, 3), dtype=np.uint8)

# Add random circles and shapes
for _ in range(100):
    x = int(rng.integers(20, 480))
    y = int(rng.integers(20, 480))
    radius = int(rng.integers(5, 20))

    color = tuple(
        int(value) for value in rng.integers(50, 256, size=3)
    )

    cv2.circle(reference, (x, y), radius, color, -1)

cv2.putText(
    reference,
    "IMAGE ALIGNMENT",
    (70, 250),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.2,
    (255, 255, 255),
    3
)

# Create a perspective-distorted version
height, width = reference.shape[:2]

source_points = np.float32([
    [0, 0],
    [width - 1, 0],
    [width - 1, height - 1],
    [0, height - 1]
])

destination_points = np.float32([
    [30, 20],
    [width - 40, 40],
    [width - 20, height - 30],
    [40, height - 10]
])

distortion_matrix = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

distorted = cv2.warpPerspective(
    reference,
    distortion_matrix,
    (width, height)
)

print("Testing Feature-Based Image Alignment...")

results = align_images(
    reference,
    distorted,
    nfeatures=2000,
    ratio_threshold=0.75,
    ransac_threshold=5.0
)

aligned = results["aligned_image"]

print("Reference image:", reference.shape)
print("Input image:", distorted.shape)
print("Aligned image:", aligned.shape)

print("Good matches:", results["match_count"])
print("RANSAC inliers:", results["inlier_count"])
print("Inlier ratio:", round(results["inlier_ratio"], 4))

print("Homography matrix:")
print(results["homography"])

print("Match visualization:", results["match_visualization"].shape)

# Save outputs
cv2.imwrite("outputs/aligned_image.jpg", aligned)

cv2.imwrite(
    "outputs/alignment_matches.jpg",
    results["match_visualization"]
)

assert aligned.shape == reference.shape
assert results["homography"].shape == (3, 3)
assert results["match_count"] >= 4
assert results["inlier_count"] >= 4

print("\nAll Image Alignment tests passed!")
