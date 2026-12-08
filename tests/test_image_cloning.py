import cv2
import numpy as np

from modules.image_cloning import (
    create_circular_mask,
    normal_clone,
    seamless_clone,
    get_cloning_results
)

# Create source image
source = np.zeros((300, 300, 3), dtype=np.uint8)
source[:] = (0, 0, 255)

cv2.circle(
    source,
    (150, 150),
    70,
    (255, 255, 255),
    -1
)

# Create destination image
destination = np.zeros((300, 300, 3), dtype=np.uint8)
destination[:] = (255, 0, 0)

cv2.rectangle(
    destination,
    (50, 50),
    (250, 250),
    (0, 255, 0),
    5
)

print("Testing Image Cloning...")

mask = create_circular_mask(
    source,
    center=(150, 150),
    radius=70
)

print("Mask shape:", mask.shape)

normal = normal_clone(
    source,
    destination,
    mask,
    center=(150, 150)
)

print("Normal cloning:", normal.shape)

seamless = seamless_clone(
    source,
    destination,
    mask,
    center=(150, 150),
    mode="normal"
)

print("Seamless cloning:", seamless.shape)

mixed = seamless_clone(
    source,
    destination,
    mask,
    center=(150, 150),
    mode="mixed"
)

print("Mixed cloning:", mixed.shape)

results = get_cloning_results(
    source,
    destination
)

print("Available results:", list(results.keys()))

for name, result in results.items():
    cv2.imwrite(
        f"outputs/{name}.jpg",
        result
    )

assert normal.shape == destination.shape
assert seamless.shape == destination.shape
assert mixed.shape == destination.shape

print("\nAll Image Cloning tests passed!")
