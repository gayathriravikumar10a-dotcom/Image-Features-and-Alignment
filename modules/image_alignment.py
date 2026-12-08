import cv2
import numpy as np

from modules.orb_features import extract_orb_features


def align_images(
    reference_image,
    image_to_align,
    nfeatures=2000,
    ratio_threshold=0.75,
    ransac_threshold=5.0
):
    """
    Align image_to_align with reference_image using ORB,
    KNN matching, Lowe's ratio test and RANSAC homography.

    Returns a dictionary containing the aligned image,
    homography matrix, matches and diagnostics.
    """

    if reference_image is None or image_to_align is None:
        raise ValueError("Both input images are required.")

    if reference_image.ndim not in (2, 3) or image_to_align.ndim not in (2, 3):
        raise ValueError("Images must be grayscale or color images.")

    if not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold must be between 0 and 1.")

    if ransac_threshold <= 0:
        raise ValueError("ransac_threshold must be greater than zero.")

    # Extract ORB features from both images
    reference_keypoints, reference_descriptors = extract_orb_features(
        reference_image,
        nfeatures
    )

    input_keypoints, input_descriptors = extract_orb_features(
        image_to_align,
        nfeatures
    )

    if reference_descriptors is None or input_descriptors is None:
        raise ValueError("Not enough ORB features were detected in the images.")

    # Match binary descriptors using Hamming distance
    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False
    )

    knn_matches = matcher.knnMatch(
        input_descriptors,
        reference_descriptors,
        k=2
    )

    # Apply Lowe's ratio test
    good_matches = []

    for pair in knn_matches:
        if len(pair) == 2:
            best_match, second_match = pair

            if best_match.distance < ratio_threshold * second_match.distance:
                good_matches.append(best_match)

    if len(good_matches) < 4:
        raise ValueError(
            f"At least 4 good matches are required for homography. "
            f"Found {len(good_matches)}."
        )

    # Get corresponding points:
    # Source points come from the image being aligned.
    # Destination points come from the reference image.
    source_points = np.float32([
        input_keypoints[match.queryIdx].pt
        for match in good_matches
    ]).reshape(-1, 1, 2)

    destination_points = np.float32([
        reference_keypoints[match.trainIdx].pt
        for match in good_matches
    ]).reshape(-1, 1, 2)

    # Estimate homography using RANSAC
    homography, inlier_mask = cv2.findHomography(
        source_points,
        destination_points,
        cv2.RANSAC,
        ransac_threshold
    )

    if homography is None or inlier_mask is None:
        raise ValueError("Homography estimation failed.")

    # Warp input image into the reference image's coordinate system
    height, width = reference_image.shape[:2]

    aligned_image = cv2.warpPerspective(
        image_to_align,
        homography,
        (width, height)
    )

    # Visualize feature matches
    match_visualization = cv2.drawMatches(
        image_to_align,
        input_keypoints,
        reference_image,
        reference_keypoints,
        good_matches[:100],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    inlier_count = int(np.sum(inlier_mask))

    return {
        "aligned_image": aligned_image,
        "homography": homography,
        "good_matches": good_matches,
        "match_count": len(good_matches),
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_count / len(good_matches),
        "match_visualization": match_visualization,
        "reference_keypoints": reference_keypoints,
        "input_keypoints": input_keypoints
    }
