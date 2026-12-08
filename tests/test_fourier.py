import cv2
import numpy as np

from modules.fourier_transform import (
    calculate_dft,
    calculate_magnitude_spectrum,
    apply_frequency_filter,
    get_fourier_results
)

# Generate a sample image
image = np.zeros((256, 256), dtype=np.uint8)

cv2.rectangle(image, (50, 50), (200, 200), 255, -1)
cv2.circle(image, (125, 125), 40, 0, -1)

print("Testing Fourier Transform...")

dft = calculate_dft(image)
print("DFT shape:", dft.shape)

magnitude = calculate_magnitude_spectrum(dft)
print("Magnitude spectrum shape:", magnitude.shape)

low_pass = apply_frequency_filter(
    image,
    filter_type="low",
    radius=30
)
print("Low-pass output:", low_pass.shape)

high_pass = apply_frequency_filter(
    image,
    filter_type="high",
    radius=30
)
print("High-pass output:", high_pass.shape)

results = get_fourier_results(image)

print("Available results:", list(results.keys()))

assert dft.shape == (256, 256, 2)
assert magnitude.shape == (256, 256)
assert low_pass.shape == image.shape
assert high_pass.shape == image.shape

print("\nAll Fourier Transform tests passed!")
