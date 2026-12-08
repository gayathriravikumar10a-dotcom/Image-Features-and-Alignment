import cv2


def convert_to_grayscale(image):
    """Convert an image to grayscale."""
    if image is None:
        raise ValueError("Input image cannot be None.")

    if len(image.shape) == 2:
        return image.copy()

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def extract_orb_features(image, nfeatures=1000):
    """
    Extract ORB keypoints and descriptors.

    Returns:
        keypoints: Detected feature points
        descriptors: Binary feature descriptors
    """
    if nfeatures <= 0:
        raise ValueError("nfeatures must be greater than zero.")

    gray = convert_to_grayscale(image)

    orb = cv2.ORB_create(nfeatures=nfeatures)

    keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    return keypoints, descriptors


def draw_orb_features(image, keypoints):
    """Draw detected ORB keypoints on the original image."""
    output = cv2.drawKeypoints(
        image,
        keypoints,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    return output


def get_orb_results(image, nfeatures=1000):
    """
    Extract ORB features and generate visualization.

    Returns:
        Dictionary containing keypoints, descriptors,
        feature count and visualization.
    """
    keypoints, descriptors = extract_orb_features(
        image,
        nfeatures
    )

    visualization = draw_orb_features(
        image,
        keypoints
    )

    return {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "feature_count": len(keypoints),
        "visualization": visualization
    }
