import cv2
import numpy as np


def convert_to_grayscale(image):
    """Convert a color image to grayscale."""
    if image is None:
        raise ValueError("Input image cannot be None.")

    if len(image.shape) == 2:
        return image.astype(np.float32)

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def calculate_dft(image):
    """
    Calculate the 2D Discrete Fourier Transform.

    Returns the shifted Fourier spectrum.
    """
    gray = convert_to_grayscale(image)

    dft = cv2.dft(
        gray,
        flags=cv2.DFT_COMPLEX_OUTPUT
    )

    shifted_dft = np.fft.fftshift(dft, axes=(0, 1))

    return shifted_dft


def calculate_magnitude_spectrum(dft):
    """Calculate the logarithmic magnitude spectrum."""
    magnitude = cv2.magnitude(
        dft[:, :, 0],
        dft[:, :, 1]
    )

    magnitude_spectrum = 20 * np.log(magnitude + 1)

    return magnitude_spectrum


def create_low_pass_mask(shape, radius=30):
    """Create a circular low-pass frequency mask."""
    height, width = shape[:2]

    center_x = width // 2
    center_y = height // 2

    y, x = np.ogrid[:height, :width]

    distance = np.sqrt(
        (x - center_x) ** 2 +
        (y - center_y) ** 2
    )

    mask = np.zeros((height, width), dtype=np.float32)
    mask[distance <= radius] = 1

    return mask


def create_high_pass_mask(shape, radius=30):
    """Create a circular high-pass frequency mask."""
    return 1 - create_low_pass_mask(shape, radius)


def apply_frequency_filter(image, filter_type="low", radius=30):
    """
    Apply low-pass or high-pass frequency filtering.

    filter_type: 'low' or 'high'
    """
    if radius <= 0:
        raise ValueError("Radius must be greater than zero.")

    if filter_type not in ("low", "high"):
        raise ValueError("filter_type must be 'low' or 'high'.")

    gray = convert_to_grayscale(image)

    dft = calculate_dft(gray)

    if filter_type == "low":
        mask = create_low_pass_mask(gray.shape, radius)
    else:
        mask = create_high_pass_mask(gray.shape, radius)

    filtered_dft = dft * mask[:, :, np.newaxis]

    inverse_shift = np.fft.ifftshift(
        filtered_dft,
        axes=(0, 1)
    )

    reconstructed = cv2.idft(
        inverse_shift,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )

    return np.clip(reconstructed, 0, 255).astype(np.uint8)


def get_fourier_results(image):
    """
    Generate all Fourier Transform outputs.

    Returns:
        grayscale image
        magnitude spectrum
        low-pass filtered image
        high-pass filtered image
    """
    gray = convert_to_grayscale(image)

    dft = calculate_dft(gray)

    magnitude = calculate_magnitude_spectrum(dft)

    low_pass = apply_frequency_filter(
        gray,
        filter_type="low",
        radius=30
    )

    high_pass = apply_frequency_filter(
        gray,
        filter_type="high",
        radius=30
    )

    return {
        "grayscale": gray.astype(np.uint8),
        "magnitude_spectrum": magnitude,
        "low_pass": low_pass,
        "high_pass": high_pass
    }
