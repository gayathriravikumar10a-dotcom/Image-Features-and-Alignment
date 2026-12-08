import cv2
import numpy as np


def convert_to_grayscale(image):
    """Convert image to grayscale."""
    if image is None:
        raise ValueError("Input image cannot be None.")

    if len(image.shape) == 2:
        return image.copy()

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_edges(image, threshold1=50, threshold2=150):
    """Detect edges using Canny edge detection."""
    gray = convert_to_grayscale(image)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        threshold1,
        threshold2
    )

    return edges


def detect_hough_lines(image, threshold=100):
    """Detect lines using the standard Hough Line Transform."""
    edges = detect_edges(image)

    lines = cv2.HoughLines(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=threshold
    )

    output = image.copy()

    if lines is not None:
        for line in lines:
            rho, theta = line[0]

            a = np.cos(theta)
            b = np.sin(theta)

            x0 = a * rho
            y0 = b * rho

            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * a)

            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * a)

            cv2.line(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

    return output, lines


def detect_probabilistic_lines(
    image,
    threshold=50,
    min_line_length=50,
    max_line_gap=10
):
    """Detect line segments using probabilistic Hough Transform."""
    edges = detect_edges(image)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )

    output = image.copy()

    if lines is not None:
        lines = np.asarray(lines).reshape(-1, 4)

        for x1, y1, x2, y2 in lines:
            cv2.line(
                output,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

    return output, lines




def detect_hough_circles(
    image,
    dp=1.2,
    min_dist=30,
    param1=100,
    param2=30,
    min_radius=5,
    max_radius=100
):
    """Detect circles using the Hough Circle Transform."""
    gray = convert_to_grayscale(image)

    blurred = cv2.GaussianBlur(
        gray,
        (9, 9),
        2
    )

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius
    )

    output = image.copy()

    if circles is not None:
        circles = np.uint16(np.around(circles))

        for circle in circles[0, :]:
            x, y, radius = circle

            cv2.circle(
                output,
                (int(x), int(y)),
                int(radius),
                (0, 255, 0),
                2
            )

            cv2.circle(
                output,
                (int(x), int(y)),
                2,
                (0, 0, 255),
                3
            )

    return output, circles


def get_hough_results(image):
    """Generate all Hough Transform results."""
    edges = detect_edges(image)

    standard_image, standard_lines = detect_hough_lines(image)

    probabilistic_image, line_segments = detect_probabilistic_lines(image)

    circle_image, circles = detect_hough_circles(image)

    return {
        "edges": edges,
        "standard_lines": standard_image,
        "probabilistic_lines": probabilistic_image,
        "circles": circle_image,
        "line_data": standard_lines,
        "line_segments": line_segments,
        "circle_data": circles
    }
