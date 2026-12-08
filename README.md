# Image Features and Image Alignment



A computer vision project implementing fundamental and advanced image processing techniques using **Python, OpenCV, NumPy, and Streamlit**.



The application provides an interactive interface to experiment with image transformations, frequency-domain analysis, edge and shape detection, feature extraction, feature matching, image cloning, and image alignment.



## Features



### 1. Image Transformations

- Translation

- Rotation

- Scaling

- Affine transformation

- Perspective transformation



### 2. Fourier Transform

- Grayscale conversion

- Discrete Fourier Transform (DFT)

- Magnitude spectrum visualization

- Low-pass filtering

- High-pass filtering



### 3. Hough Transform

- Canny edge detection

- Standard Hough Line Transform

- Probabilistic Hough Line Transform

- Hough Circle Transform



### 4. ORB Feature Extraction

- Oriented FAST and Rotated BRIEF (ORB)

- Keypoint detection

- Feature descriptor extraction

- Keypoint visualization



### 5. Feature Matching

- ORB feature extraction

- Brute-Force Matcher

- Hamming distance

- K-nearest-neighbor matching

- Lowe's ratio test



### 6. Image Cloning

- Circular mask generation

- Normal cloning

- Seamless cloning

- Mixed cloning



### 7. Image Alignment

- ORB-based feature detection

- Feature matching

- Homography estimation

- RANSAC outlier rejection

- Perspective warping

- Alignment visualization



## Technologies Used



| Technology | Purpose |

|---|---|

| Python | Core programming |

| OpenCV | Image processing and computer vision |

| NumPy | Numerical operations |

| Matplotlib | Visualization support |

| Pillow | Image handling |

| Streamlit | Interactive web interface |

| Pytest | Automated testing |



## Project Structure



```text

Image-Features-and-Alignment/

â”‚

â”œâ”€â”€ app.py

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ README.md

â”‚

â”œâ”€â”€ modules/

â”‚   â”œâ”€â”€ __init__.py

â”‚   â”œâ”€â”€ transformations.py

â”‚   â”œâ”€â”€ fourier_transform.py

â”‚   â”œâ”€â”€ hough_transform.py

â”‚   â”œâ”€â”€ orb_features.py

â”‚   â”œâ”€â”€ feature_matching.py

â”‚   â”œâ”€â”€ image_cloning.py

â”‚   â””â”€â”€ image_alignment.py

â”‚

â”œâ”€â”€ utils/

â”‚   â”œâ”€â”€ __init__.py

â”‚   â””â”€â”€ image_utils.py

â”‚

â”œâ”€â”€ sample_images/

â”‚

â”œâ”€â”€ outputs/

â”‚

â””â”€â”€ tests/

&#x20;   â”œâ”€â”€ __init__.py

&#x20;   â””â”€â”€ test_modules.py

```



## Installation



### 1. Clone the repository



```bash

git clone https://github.com/YOUR_USERNAME/Image-Features-and-Alignment.git

cd Image-Features-and-Alignment

```



### 2. Create a virtual environment



```bash

python -m venv venv

```



### 3. Activate the environment



Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



### 4. Install dependencies



```bash

pip install -r requirements.txt

```



## Run the Application



```bash

streamlit run app.py

```



The application will open in your browser.



## Run Automated Tests



```bash

pytest -v

```



The test suite verifies the functionality of all seven image-processing modules.



## Algorithms and Concepts



| Algorithm | Application |

|---|---|

| Affine Transformation | Geometric image manipulation |

| Perspective Transformation | Perspective correction |

| Discrete Fourier Transform | Frequency-domain analysis |

| Canny Edge Detection | Edge extraction |

| Hough Transform | Line detection |

| Hough Circle Transform | Circle detection |

| ORB | Feature detection and description |

| Brute-Force Matcher | Feature correspondence |

| Lowe's Ratio Test | Ambiguous match filtering |

| Homography | Image alignment |

| RANSAC | Robust homography estimation |

| Seamless Cloning | Image blending |



## Applications



- Image registration and alignment

- Document image processing

- Panorama creation

- Object and shape detection

- Image stitching

- Image editing and blending

- Computer vision research



## Future Enhancements



- Real-time webcam processing

- Additional feature detectors such as SIFT

- Image stitching and panorama generation

- Automatic perspective correction

- Interactive image placement for cloning

- Advanced image registration techniques

- Performance comparison between feature detectors



## Author



**Gayathri R**



Computer Vision | Machine Learning | Generative AI



## License



This project is intended for educational and research purposes.




