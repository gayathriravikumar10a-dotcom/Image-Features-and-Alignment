import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

from modules.transformations import (
    translate_image,
    rotate_image,
    scale_image,
    affine_transform,
    perspective_transform
)

from modules.fourier_transform import get_fourier_results

from modules.hough_transform import get_hough_results

from modules.orb_features import get_orb_results

from modules.feature_matching import match_features

from modules.image_cloning import get_cloning_results

from modules.image_alignment import align_images


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Image Features and Alignment",
    page_icon="🖼️",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    text-align: center;
    color: #2563eb;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: gray;
}

.section-title {
    font-size: 24px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE UTILITIES
# --------------------------------------------------

def load_image(uploaded_file):
    """Convert uploaded image into OpenCV BGR format."""
    image = Image.open(uploaded_file).convert("RGB")
    image = np.array(image)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def display_image(image, caption):
    """Display an OpenCV image in Streamlit."""
    if image is None:
        st.warning("No image available.")
        return

    if len(image.shape) == 2:
        st.image(image, caption=caption, clamp=True)
    else:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(rgb_image, caption=caption)


def download_image(image, filename):
    """Provide an image download button."""
    if image is None:
        return

    if len(image.shape) == 2:
        image_to_save = image
        image_format = ".png"
    else:
        image_to_save = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
        image_format = ".png"

    pil_image = Image.fromarray(image_to_save)

    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")

    st.download_button(
        label=f"Download {filename}",
        data=buffer.getvalue(),
        file_name=filename + image_format,
        mime="image/png"
    )


def show_comparison(original, processed, original_caption, processed_caption):
    """Display original and processed images side by side."""
    col1, col2 = st.columns(2)

    with col1:
        display_image(original, original_caption)

    with col2:
        display_image(processed, processed_caption)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Image Features and Image Alignment</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Interactive Computer Vision and Digital Image Processing Laboratory</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

operation = st.sidebar.selectbox(
    "Select an Image Processing Operation",
    [
        "Home",
        "Image Transformations",
        "Fourier Transform",
        "Hough Transform",
        "ORB Feature Extraction",
        "Feature Matching",
        "Image Cloning",
        "Image Alignment"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Built using Python, OpenCV, NumPy and Streamlit."
)


# --------------------------------------------------
# HOME
# --------------------------------------------------

if operation == "Home":

    st.header("Welcome!")

    st.write(
        "This application demonstrates seven important "
        "computer vision and image processing techniques."
    )

    st.subheader("Available Modules")

    modules = [
        ("1. Image Transformations", "Translation, rotation, scaling, affine and perspective transformations."),
        ("2. Fourier Transform", "DFT, magnitude spectrum, low-pass and high-pass filtering."),
        ("3. Hough Transform", "Edge detection, line detection and circle detection."),
        ("4. ORB Feature Extraction", "Keypoint detection and binary descriptor extraction."),
        ("5. Feature Matching", "BFMatcher, Hamming distance, KNN and Lowe's ratio test."),
        ("6. Image Cloning", "Normal cloning, seamless cloning and mixed cloning."),
        ("7. Image Alignment", "Feature matching, RANSAC, homography and perspective warping.")
    ]

    for title, description in modules:
        with st.expander(title):
            st.write(description)

    st.success("Choose a module from the sidebar to get started.")


# --------------------------------------------------
# IMAGE TRANSFORMATIONS
# --------------------------------------------------

elif operation == "Image Transformations":

    st.header("Image Transformations")

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="transform_upload"
    )

    if uploaded:

        image = load_image(uploaded)

        transformation = st.selectbox(
            "Choose transformation",
            [
                "Translation",
                "Rotation",
                "Scaling",
                "Affine Transformation",
                "Perspective Transformation"
            ]
        )

        result = None

        if transformation == "Translation":

            tx = st.slider("Horizontal movement", -200, 200, 50)
            ty = st.slider("Vertical movement", -200, 200, 50)

            result = translate_image(image, tx, ty)

        elif transformation == "Rotation":

            angle = st.slider("Rotation angle", -180, 180, 45)

            result = rotate_image(image, angle)

        elif transformation == "Scaling":

            scale_x = st.slider("Horizontal scale", 0.2, 3.0, 1.5)
            scale_y = st.slider("Vertical scale", 0.2, 3.0, 1.5)

            result = scale_image(image, scale_x, scale_y)

        elif transformation == "Affine Transformation":

            height, width = image.shape[:2]

            src = np.float32([
                [0, 0],
                [width - 1, 0],
                [0, height - 1]
            ])

            dst = np.float32([
                [width * 0.1, height * 0.1],
                [width * 0.8, height * 0.2],
                [width * 0.2, height * 0.9]
            ])

            result = affine_transform(image, src, dst)

        elif transformation == "Perspective Transformation":

            height, width = image.shape[:2]

            src = np.float32([
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1]
            ])

            dst = np.float32([
                [width * 0.1, height * 0.1],
                [width * 0.9, height * 0.05],
                [width * 0.95, height * 0.9],
                [width * 0.05, height * 0.95]
            ])

            result = perspective_transform(image, src, dst)

        show_comparison(image, result, "Original Image", "Transformed Image")

        download_image(result, "transformed_image")


# --------------------------------------------------
# FOURIER TRANSFORM
# --------------------------------------------------

elif operation == "Fourier Transform":

    st.header("Fourier Transform")

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="fourier_upload"
    )

    if uploaded:

        image = load_image(uploaded)

        radius = st.slider(
            "Frequency filter radius",
            5,
            100,
            30
        )

        from modules.fourier_transform import (
            convert_to_grayscale,
            calculate_dft,
            calculate_magnitude_spectrum,
            apply_frequency_filter
        )

        gray = convert_to_grayscale(image)

        dft = calculate_dft(gray)

        magnitude = calculate_magnitude_spectrum(dft)

        low_pass = apply_frequency_filter(
            gray,
            "low",
            radius
        )

        high_pass = apply_frequency_filter(
            gray,
            "high",
            radius
        )

        st.subheader("Fourier Transform Results")

        col1, col2 = st.columns(2)

        with col1:
            display_image(gray.astype(np.uint8), "Grayscale Image")

        with col2:
            st.image(magnitude, caption="Magnitude Spectrum", clamp=True)

        col3, col4 = st.columns(2)

        with col3:
            display_image(low_pass, "Low-Pass Filter")

        with col4:
            display_image(high_pass, "High-Pass Filter")

        download_image(low_pass, "low_pass")
        download_image(high_pass, "high_pass")


# --------------------------------------------------
# HOUGH TRANSFORM
# --------------------------------------------------

elif operation == "Hough Transform":

    st.header("Hough Transform")

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="hough_upload"
    )

    if uploaded:

        image = load_image(uploaded)

        results = get_hough_results(image)

        col1, col2 = st.columns(2)

        with col1:
            display_image(image, "Original Image")

        with col2:
            display_image(results["edges"], "Canny Edges")

        col3, col4 = st.columns(2)

        with col3:
            display_image(
                results["standard_lines"],
                "Standard Hough Lines"
            )

        with col4:
            display_image(
                results["probabilistic_lines"],
                "Probabilistic Hough Lines"
            )

        display_image(
            results["circles"],
            "Detected Circles"
        )

        st.metric(
            "Detected standard lines",
            0 if results["line_data"] is None else len(results["line_data"])
        )

        st.metric(
            "Detected circles",
            0 if results["circle_data"] is None else results["circle_data"].shape[1]
        )

        download_image(results["probabilistic_lines"], "hough_lines")
        download_image(results["circles"], "hough_circles")


# --------------------------------------------------
# ORB FEATURE EXTRACTION
# --------------------------------------------------

elif operation == "ORB Feature Extraction":

    st.header("ORB Feature Extraction")

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="orb_upload"
    )

    if uploaded:

        image = load_image(uploaded)

        nfeatures = st.slider(
            "Maximum number of features",
            100,
            3000,
            1000
        )

        results = get_orb_results(image, nfeatures)

        display_image(
            results["visualization"],
            "ORB Keypoints"
        )

        st.metric(
            "Number of detected keypoints",
            results["feature_count"]
        )

        if results["descriptors"] is not None:
            st.write(
                "Descriptor shape:",
                results["descriptors"].shape
            )

            st.write(
                "Descriptor data type:",
                str(results["descriptors"].dtype)
            )

        download_image(
            results["visualization"],
            "orb_features"
        )


# --------------------------------------------------
# FEATURE MATCHING
# --------------------------------------------------

elif operation == "Feature Matching":

    st.header("Feature Matching")

    col1, col2 = st.columns(2)

    with col1:
        uploaded1 = st.file_uploader(
            "Upload first image",
            type=["jpg", "jpeg", "png"],
            key="match1"
        )

    with col2:
        uploaded2 = st.file_uploader(
            "Upload second image",
            type=["jpg", "jpeg", "png"],
            key="match2"
        )

    if uploaded1 and uploaded2:

        image1 = load_image(uploaded1)
        image2 = load_image(uploaded2)

        ratio = st.slider(
            "Lowe's ratio threshold",
            0.4,
            0.95,
            0.75
        )

        results = match_features(
            image1,
            image2,
            ratio_threshold=ratio
        )

        if results["visualization"] is not None:

            display_image(
                results["visualization"],
                "Feature Matching Visualization"
            )

            st.metric(
                "Good feature matches",
                results["match_count"]
            )

            download_image(
                results["visualization"],
                "feature_matches"
            )

        else:
            st.warning("No usable descriptors were found.")


# --------------------------------------------------
# IMAGE CLONING
# --------------------------------------------------

elif operation == "Image Cloning":

    st.header("Image Cloning and Poisson Blending")

    col1, col2 = st.columns(2)

    with col1:
        source_file = st.file_uploader(
            "Upload source image",
            type=["jpg", "jpeg", "png"],
            key="source_image"
        )

    with col2:
        destination_file = st.file_uploader(
            "Upload destination image",
            type=["jpg", "jpeg", "png"],
            key="destination_image"
        )

    if source_file and destination_file:

        source = load_image(source_file)
        destination = load_image(destination_file)

        if st.button("Perform Image Cloning"):

            with st.spinner("Performing image cloning..."):

                results = get_cloning_results(
                    source,
                    destination
                )

            col1, col2 = st.columns(2)

            with col1:
                display_image(
                    results["mask"],
                    "Cloning Mask"
                )

                display_image(
                    results["normal_clone"],
                    "Normal Cloning"
                )

            with col2:
                display_image(
                    results["seamless_clone"],
                    "Seamless Cloning"
                )

                display_image(
                    results["mixed_clone"],
                    "Mixed Cloning"
                )

            download_image(
                results["seamless_clone"],
                "seamless_clone"
            )

            download_image(
                results["mixed_clone"],
                "mixed_clone"
            )


# --------------------------------------------------
# IMAGE ALIGNMENT
# --------------------------------------------------

elif operation == "Image Alignment":

    st.header("Feature-Based Image Alignment")

    col1, col2 = st.columns(2)

    with col1:
        reference_file = st.file_uploader(
            "Upload reference image",
            type=["jpg", "jpeg", "png"],
            key="reference_image"
        )

    with col2:
        input_file = st.file_uploader(
            "Upload image to align",
            type=["jpg", "jpeg", "png"],
            key="input_image"
        )

    nfeatures = st.slider(
        "Maximum ORB features",
        500,
        5000,
        2000
    )

    ratio = st.slider(
        "Lowe's ratio threshold",
        0.4,
        0.95,
        0.75
    )

    ransac_threshold = st.slider(
        "RANSAC threshold",
        1.0,
        10.0,
        5.0
    )

    if reference_file and input_file:

        reference = load_image(reference_file)
        input_image = load_image(input_file)

        if st.button("Align Images"):

            try:

                with st.spinner("Aligning images..."):

                    results = align_images(
                        reference,
                        input_image,
                        nfeatures=nfeatures,
                        ratio_threshold=ratio,
                        ransac_threshold=ransac_threshold
                    )

                st.success("Image alignment completed!")

                col1, col2 = st.columns(2)

                with col1:
                    display_image(
                        reference,
                        "Reference Image"
                    )

                with col2:
                    display_image(
                        results["aligned_image"],
                        "Aligned Image"
                    )

                display_image(
                    results["match_visualization"],
                    "Feature Matches"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Good Matches",
                    results["match_count"]
                )

                col2.metric(
                    "RANSAC Inliers",
                    results["inlier_count"]
                )

                col3.metric(
                    "Inlier Ratio",
                    f"{results['inlier_ratio']:.2%}"
                )

                st.subheader("Homography Matrix")

                st.code(
                    np.array2string(
                        results["homography"],
                        precision=4
                    )
                )

                download_image(
                    results["aligned_image"],
                    "aligned_image"
                )

                download_image(
                    results["match_visualization"],
                    "alignment_matches"
                )

            except (ValueError, cv2.error) as error:

                st.error(f"Image alignment failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>Image Features and Image Alignment | "
    "Built with Python and OpenCV</center>",
    unsafe_allow_html=True
)
