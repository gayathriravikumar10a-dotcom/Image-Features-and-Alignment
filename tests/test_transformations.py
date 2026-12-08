import numpy as np

from modules.transformations import (
    translate_image,
    rotate_image,
    scale_image,
    affine_transform,
    perspective_transform
)

image = np.zeros((300, 400, 3), dtype=np.uint8)

# Add a visible rectangle
image[80:220, 100:300] = (255, 255, 255)

print("Testing Image Transformations...")

translated = translate_image(image, 30, 40)
print("Translation:", translated.shape)

rotated = rotate_image(image, 45)
print("Rotation:", rotated.shape)

scaled = scale_image(image, 1.5, 1.5)
print("Scaling:", scaled.shape)

src_affine = [
    [50, 50],
    [300, 50],
    [50, 250]
]

dst_affine = [
    [70, 80],
    [280, 60],
    [100, 260]
]

affine = affine_transform(image, src_affine, dst_affine)
print("Affine transformation:", affine.shape)

src_perspective = [
    [50, 50],
    [350, 50],
    [350, 250],
    [50, 250]
]

dst_perspective = [
    [80, 70],
    [320, 90],
    [350, 230],
    [40, 260]
]

perspective = perspective_transform(
    image,
    src_perspective,
    dst_perspective
)

print("Perspective transformation:", perspective.shape)

print("\nAll transformation tests completed successfully!")
