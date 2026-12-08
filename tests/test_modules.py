
import cv2
import numpy as np

from modules.transformations import (
    translate_image,
    rotate_image,
    scale_image,
    affine_transform,
    perspective_transform,
)
from modules.fourier_transform import get_fourier_results
from modules.hough_transform import get_hough_results
from modules.orb_features import get_orb_results
from modules.feature_matching import match_features
from modules.image_cloning import get_cloning_results
from modules.image_alignment import align_images


def create_test_image(size=300):
    """Create a synthetic image with enough visual features."""
    image = np.zeros((size, size, 3), dtype=np.uint8)

    cv2.rectangle(image, (40, 40), (120, 120), (255, 255, 255), -1)
    cv2.circle(image, (200, 100), 40, (0, 255, 0), -1)
    cv2.line(image, (30, 220), (260, 220), (255, 0, 0), 4)

    for i in range(10):
        cv2.circle(image, (50 + i * 20, 270), 5, (255, 255, 255), -1)

    return image


def test_transformations():
    image = create_test_image()

    assert translate_image(image, 20, 30).shape == image.shape
    assert rotate_image(image, 45).shape == image.shape
    assert scale_image(image, 1.5, 1.5).shape == (450, 450, 3)

    src = np.float32([[0, 0], [299, 0], [0, 299]])
    dst = np.float32([[10, 10], [280, 20], [20, 280]])

    assert affine_transform(image, src, dst).shape == image.shape

    src_p = np.float32([[0, 0], [299, 0], [299, 299], [0, 299]])
    dst_p = np.float32([[10, 10], [280, 20], [290, 280], [20, 290]])

    assert perspective_transform(image, src_p, dst_p).shape == image.shape


def test_fourier_transform():
    image = create_test_image()

    results = get_fourier_results(image)

    assert results is not None
    assert len(results) > 0


def test_hough_transform():
    image = create_test_image()

    results = get_hough_results(image)

    assert results is not None
    assert len(results) > 0


def test_orb_features():
    image = create_test_image()

    results = get_orb_results(image)

    assert results is not None
    assert len(results) > 0


def test_feature_matching():
    image1 = create_test_image()
    matrix = np.float32([[1, 0, 10], [0, 1, 10]])
    image2 = cv2.warpAffine(image1, matrix, (300, 300))

    results = match_features(image1, image2)

    assert results is not None
    assert results["match_count"] >= 0


def test_image_cloning():
    source = create_test_image()
    destination = np.full((300, 300, 3), 100, dtype=np.uint8)

    results = get_cloning_results(source, destination)

    assert results is not None
    assert len(results) > 0


def test_image_alignment():
    reference = create_test_image()

    matrix = np.float32([[1, 0, 8], [0, 1, 8]])
    image_to_align = cv2.warpAffine(reference, matrix, (300, 300))

    results = align_images(reference, image_to_align)

    assert results is not None
    assert results["aligned_image"].shape == reference.shape
    assert results["homography"].shape == (3, 3)
