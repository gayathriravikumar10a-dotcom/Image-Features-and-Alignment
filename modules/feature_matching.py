import cv2

from modules.orb_features import extract_orb_features


def match_features(
    image1,
    image2,
    ratio_threshold=0.75,
    nfeatures=1000
):
    """
    Match ORB features between two images using:
    - Brute Force Matcher
    - Hamming distance
    - KNN matching
    - Lowe's ratio test

    Returns:
        Dictionary containing keypoints, matches and visualization.
    """
    if not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold must be between 0 and 1.")

    keypoints1, descriptors1 = extract_orb_features(
        image1,
        nfeatures
    )

    keypoints2, descriptors2 = extract_orb_features(
        image2,
        nfeatures
    )

    if descriptors1 is None or descriptors2 is None:
        return {
            "keypoints1": keypoints1,
            "keypoints2": keypoints2,
            "knn_matches": [],
            "good_matches": [],
            "match_count": 0,
            "visualization": None
        }

    # Brute Force Matcher using Hamming distance
    bf = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False
    )

    # KNN matching: find the two nearest neighbors
    knn_matches = bf.knnMatch(
        descriptors1,
        descriptors2,
        k=2
    )

    # Lowe's ratio test
    good_matches = []

    for pair in knn_matches:
        if len(pair) == 2:
            match1, match2 = pair

            if match1.distance < ratio_threshold * match2.distance:
                good_matches.append(match1)

    # Sort matches by distance
    good_matches = sorted(
        good_matches,
        key=lambda match: match.distance
    )

    # Draw feature matches
    visualization = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        good_matches[:100],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return {
        "keypoints1": keypoints1,
        "keypoints2": keypoints2,
        "knn_matches": knn_matches,
        "good_matches": good_matches,
        "match_count": len(good_matches),
        "visualization": visualization
    }
