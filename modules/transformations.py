import cv2
import numpy as np


def translate_image(image, tx, ty):
    """
    Move an image horizontally and vertically.

    tx: Horizontal movement (positive = right)
    ty: Vertical movement (positive = down)
    """
    height, width = image.shape[:2]

    matrix = np.float32([
        [1, 0, tx],
        [0, 1, ty]
    ])

    translated = cv2.warpAffine(
        image,
        matrix,
        (width, height)
    )

    return translated


def rotate_image(image, angle, scale=1.0):
    """
    Rotate an image around its center.

    angle: Rotation angle in degrees.
    scale: Scaling factor.
    """
    height, width = image.shape[:2]

    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        scale
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height)
    )

    return rotated


def scale_image(image, scale_x, scale_y):
    """
    Resize an image using horizontal and vertical scale factors.
    """
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("Scale factors must be greater than zero.")

    height, width = image.shape[:2]

    new_width = max(1, int(width * scale_x))
    new_height = max(1, int(height * scale_y))

    scaled = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    return scaled


def affine_transform(image, src_points, dst_points):
    """
    Apply an affine transformation using three corresponding points.
    """
    src_points = np.float32(src_points)
    dst_points = np.float32(dst_points)

    if src_points.shape != (3, 2) or dst_points.shape != (3, 2):
        raise ValueError("Affine transformation requires exactly 3 source and destination points.")

    matrix = cv2.getAffineTransform(
        src_points,
        dst_points
    )

    height, width = image.shape[:2]

    transformed = cv2.warpAffine(
        image,
        matrix,
        (width, height)
    )

    return transformed


def perspective_transform(image, src_points, dst_points):
    """
    Apply a perspective transformation using four corresponding points.
    """
    src_points = np.float32(src_points)
    dst_points = np.float32(dst_points)

    if src_points.shape != (4, 2) or dst_points.shape != (4, 2):
        raise ValueError("Perspective transformation requires exactly 4 source and destination points.")

    height, width = image.shape[:2]

    matrix = cv2.getPerspectiveTransform(
        src_points,
        dst_points
    )

    transformed = cv2.warpPerspective(
        image,
        matrix,
        (width, height)
    )

    return transformed
