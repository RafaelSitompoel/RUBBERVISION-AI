from typing import List, Tuple
import cv2
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from preprocessing.image_ops import segment_leaf_and_lesions


def get_feature_names() -> List[str]:
    names: List[str] = []
    names.extend([f"hsv_h_bin_{i}" for i in range(16)])
    names.extend([f"hsv_s_bin_{i}" for i in range(8)])
    names.extend([f"hsv_v_bin_{i}" for i in range(8)])
    names.extend([f"rgb_r_bin_{i}" for i in range(8)])
    names.extend([f"rgb_g_bin_{i}" for i in range(8)])
    names.extend([f"rgb_b_bin_{i}" for i in range(8)])
    names.extend([f"lbp_bin_{i}" for i in range(10)])
    names.extend([
        "glcm_contrast",
        "glcm_homogeneity",
        "glcm_energy",
        "glcm_correlation",
        "glcm_dissimilarity",
        "glcm_asm",
    ])
    names.extend([
        "lab_l_mean",
        "lab_l_std",
        "lab_a_mean",
        "lab_a_std",
        "lab_b_mean",
        "lab_b_std",
        "excess_green_mean",
        "lesion_area_ratio",
    ])
    return names


FEATURE_NAMES = get_feature_names()


def extract_image_features(image_bgr: np.ndarray, size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    Extract 80 engineered computer vision features from a rubber leaf image:
    - HSV Color Histogram (16 + 8 + 8 = 32)
    - RGB Color Histogram (8 + 8 + 8 = 24)
    - Local Binary Patterns (10)
    - Gray Level Co-occurrence Matrix (GLCM) properties (6)
    - CIELAB & Vegetation/Lesion statistics (8)
    """
    resized = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)

    # 1. HSV Color Histogram
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()

    h_hist = h_hist / (h_hist.sum() + 1e-7)
    s_hist = s_hist / (s_hist.sum() + 1e-7)
    v_hist = v_hist / (v_hist.sum() + 1e-7)

    # 2. RGB Color Histogram
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    r_hist = cv2.calcHist([rgb], [0], None, [8], [0, 256]).flatten()
    g_hist = cv2.calcHist([rgb], [1], None, [8], [0, 256]).flatten()
    b_hist = cv2.calcHist([rgb], [2], None, [8], [0, 256]).flatten()

    r_hist = r_hist / (r_hist.sum() + 1e-7)
    g_hist = g_hist / (g_hist.sum() + 1e-7)
    b_hist = b_hist / (b_hist.sum() + 1e-7)

    # 3. Local Binary Patterns (LBP)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float64) / (lbp_hist.sum() + 1e-7)

    # 4. GLCM Texture Features (quantized to 32 levels for speed & stability)
    gray_q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_feats = np.array([
        graycoprops(glcm, "contrast").mean(),
        graycoprops(glcm, "homogeneity").mean(),
        graycoprops(glcm, "energy").mean(),
        graycoprops(glcm, "correlation").mean(),
        graycoprops(glcm, "dissimilarity").mean(),
        graycoprops(glcm, "ASM").mean(),
    ], dtype=np.float64)

    # 5. CIELAB + Excess Green + Lesion Ratio
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float64)
    l_mean, l_std = lab[:, :, 0].mean(), lab[:, :, 0].std()
    a_mean, a_std = lab[:, :, 1].mean(), lab[:, :, 1].std()
    b_mean, b_std = lab[:, :, 2].mean(), lab[:, :, 2].std()

    rgb_f = rgb.astype(np.float64) / 255.0
    exg = (2.0 * rgb_f[:, :, 1] - rgb_f[:, :, 0] - rgb_f[:, :, 2]).mean()

    seg = segment_leaf_and_lesions(resized)
    lesion_ratio = seg["lesion_area_px"] / max(1.0, float(seg["leaf_area_px"]))

    extra_feats = np.array([
        l_mean, l_std, a_mean, a_std, b_mean, b_std, exg, lesion_ratio
    ], dtype=np.float64)

    features = np.concatenate([
        h_hist, s_hist, v_hist,
        r_hist, g_hist, b_hist,
        lbp_hist, glcm_feats, extra_feats,
    ]).astype(np.float64)

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
