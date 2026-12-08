import cv2
import numpy as np

from modules.hough_transform import (
    detect_edges,
    detect_hough_lines,
    detect_probabilistic_lines,
    detect_hough_circles,
    get_hough_results
)

# Create a synthetic test image
image = np.zeros((400, 400, 3), dtype=np.uint8)

# Draw straight lines
cv2.line(image, (50, 50), (350, 50), (255, 255, 255), 3)
cv2.line(image, (50, 100), (350, 300), (255, 255, 255), 3)
cv2.line(image, (100, 50), (100, 350), (255, 255, 255), 3)

# Draw circles
cv2.circle(image, (200, 200), 50, (255, 255, 255), 3)
cv2.circle(image, (300, 300), 30, (255, 255, 255), 3)

print("Testing Hough Transform...")

edges = detect_edges(image)
print("Canny edges:", edges.shape)

standard_image, standard_lines = detect_hough_lines(image)
print("Standard Hough output:", standard_image.shape)
print("Standard lines detected:", 0 if standard_lines is None else len(standard_lines))

prob_image, segments = detect_probabilistic_lines(image)
print("Probabilistic Hough output:", prob_image.shape)
print("Line segments detected:", 0 if segments is None else len(segments))

circle_image, circles = detect_hough_circles(image)
print("Circle detection output:", circle_image.shape)
print("Circles detected:", 0 if circles is None else circles.shape[1])

results = get_hough_results(image)
print("Results:", list(results.keys()))

assert edges.shape == (400, 400)
assert standard_image.shape == image.shape
assert prob_image.shape == image.shape
assert circle_image.shape == image.shape

print("\nAll Hough Transform tests passed!")
