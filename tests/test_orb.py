import cv2
import numpy as np

from modules.orb_features import (
    extract_orb_features,
    draw_orb_features,
    get_orb_results
)

# Create a sample image with different shapes
image = np.zeros((400, 400, 3), dtype=np.uint8)

cv2.rectangle(image, (50, 50), (200, 200), (255, 255, 255), 3)

cv2.circle(image, (280, 120), 60, (255, 255, 255), 3)

cv2.line(image, (50, 300), (350, 300), (255, 255, 255), 3)

cv2.putText(
    image,
    "ORB FEATURES",
    (60, 250),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

print("Testing ORB Feature Extraction...")

keypoints, descriptors = extract_orb_features(image)

print("Number of keypoints:", len(keypoints))

if descriptors is not None:
    print("Descriptor shape:", descriptors.shape)
    print("Descriptor data type:", descriptors.dtype)
else:
    print("No descriptors detected.")

visualization = draw_orb_features(image, keypoints)

print("Visualization shape:", visualization.shape)

results = get_orb_results(image)

print("Feature count:", results["feature_count"])
print("Available results:", list(results.keys()))

assert results["visualization"].shape == image.shape
assert results["feature_count"] == len(keypoints)

if descriptors is not None:
    assert descriptors.shape[1] == 32
    assert descriptors.dtype == np.uint8

print("\nAll ORB tests passed!")
