import cv2
import numpy as np


def create_circular_mask(image, center=None, radius=None):
    """Create a circular binary mask for an image."""
    height, width = image.shape[:2]

    if center is None:
        center = (width // 2, height // 2)

    if radius is None:
        radius = min(height, width) // 4

    if radius <= 0:
        raise ValueError("Radius must be greater than zero.")

    mask = np.zeros((height, width), dtype=np.uint8)

    cv2.circle(
        mask,
        center,
        radius,
        255,
        -1
    )

    return mask


def normal_clone(source, destination, mask, center):
    """Copy the masked source region directly into destination."""
    if source is None or destination is None or mask is None:
        raise ValueError("Source, destination and mask are required.")

    if source.shape[:2] != mask.shape[:2]:
        raise ValueError("Mask dimensions must match source dimensions.")

    if source.ndim != 3 or destination.ndim != 3:
        raise ValueError("Source and destination must be color images.")

    if source.shape[2] != 3 or destination.shape[2] != 3:
        raise ValueError("Source and destination must have 3 color channels.")

    result = destination.copy()

    height, width = source.shape[:2]
    x, y = center

    x1 = max(0, x - width // 2)
    y1 = max(0, y - height // 2)

    x2 = min(destination.shape[1], x1 + width)
    y2 = min(destination.shape[0], y1 + height)

    source_crop = source[:y2 - y1, :x2 - x1]
    mask_crop = mask[:y2 - y1, :x2 - x1]

    destination_crop = result[y1:y2, x1:x2]

    destination_crop[mask_crop > 0] = source_crop[mask_crop > 0]

    return result


def seamless_clone(source, destination, mask, center, mode="normal"):
    """
    Blend source into destination using OpenCV seamless cloning.

    mode:
        normal  - NORMAL_CLONE
        mixed   - MIXED_CLONE
    """
    if source is None or destination is None or mask is None:
        raise ValueError("Source, destination and mask are required.")

    if source.ndim != 3 or destination.ndim != 3:
        raise ValueError("Source and destination must be color images.")

    if source.shape[2] != 3 or destination.shape[2] != 3:
        raise ValueError("Source and destination must have 3 channels.")

    if mask.shape != source.shape[:2]:
        raise ValueError("Mask dimensions must match source dimensions.")

    if not np.any(mask):
        raise ValueError("Mask must contain a non-empty region.")

    if mode == "normal":
        clone_mode = cv2.NORMAL_CLONE
    elif mode == "mixed":
        clone_mode = cv2.MIXED_CLONE
    else:
        raise ValueError("Mode must be 'normal' or 'mixed'.")

    return cv2.seamlessClone(
        source,
        destination,
        mask,
        center,
        clone_mode
    )


def get_cloning_results(source, destination):
    """Generate normal, seamless and mixed cloning results."""
    if source.shape[:2] != destination.shape[:2]:
        source = cv2.resize(
            source,
            (destination.shape[1], destination.shape[0])
        )

    height, width = destination.shape[:2]

    center = (width // 2, height // 2)

    mask = create_circular_mask(
        source,
        center,
        min(height, width) // 4
    )

    normal = normal_clone(
        source,
        destination,
        mask,
        center
    )

    seamless = seamless_clone(
        source,
        destination,
        mask,
        center,
        mode="normal"
    )

    mixed = seamless_clone(
        source,
        destination,
        mask,
        center,
        mode="mixed"
    )

    return {
        "mask": mask,
        "normal_clone": normal,
        "seamless_clone": seamless,
        "mixed_clone": mixed
    }
