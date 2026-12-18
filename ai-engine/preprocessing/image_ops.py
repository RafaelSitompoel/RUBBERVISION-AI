import hashlib
from pathlib import Path
from typing import Tuple, List, Dict, Any
import cv2
import numpy as np
from PIL import Image


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> str:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if v else "0" for v in diff.flatten())
    return f"{int(bits, 2):016x}"


def validate_image(filepath: Path) -> Tuple[bool, int, int, int, str, str]:
    """
    Validate an image file using PIL.verify() and OpenCV imread.
    Returns: (is_valid, width, height, file_size_bytes, sha256, dhash)
    """
    if not filepath.exists() or not filepath.is_file():
        return False, 0, 0, 0, "", ""
    file_size = filepath.stat().st_size
    if file_size == 0:
        return False, 0, 0, 0, "", ""
    try:
        with Image.open(filepath) as img:
            img.verify()
        img_bgr = cv2.imread(str(filepath))
        if img_bgr is None or img_bgr.size == 0:
            return False, 0, 0, file_size, "", ""
        h, w = img_bgr.shape[:2]
        if w < 16 or h < 16:
            return False, w, h, file_size, "", ""
        sha = compute_sha256(filepath)
        dh = compute_dhash(img_bgr)
        return True, int(w), int(h), int(file_size), sha, dh
    except Exception:
        return False, 0, 0, file_size, "", ""


def segment_leaf_and_lesions(image_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Segment the rubber tree leaf from background and identify diseased lesion regions
    (necrotic spots, chlorosis, powdery mildew, algal spots) using HSV + CIELAB color space
    and morphological contour filtering.
    Returns real pixel counts and normalized [cx, cy, w, h] bounding boxes.
    """
    h_img, w_img = image_bgr.shape[:2]
    total_px = h_img * w_img

    # Resize for fast, consistent segmentation then map normalized coords
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    # Leaf mask: non-uniform background removal (green + yellow-brown + white-ish mildew on leaf)
    # Exclude very dark shadow (<25 V) and bright neutral studio/sky background (low S, high V)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    h_ch = hsv[:, :, 0]

    # Foreground plant tissue typically has saturation > 25 or green/brown/yellow hue,
    # or is inside the central GrabCut-like Otsu mask on saturation/a-channel
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    # Combine saturation and color-opponent channels to separate leaf from neutral background
    _, s_mask = cv2.threshold(s_ch, 28, 255, cv2.THRESH_BINARY)
    green_mask = cv2.inRange(hsv, np.array([22, 25, 25]), np.array([95, 255, 255]))
    brown_yellow_mask = cv2.inRange(hsv, np.array([5, 30, 25]), np.array([30, 255, 240]))
    leaf_mask = cv2.bitwise_or(s_mask, cv2.bitwise_or(green_mask, brown_yellow_mask))

    # Morphological cleanup to fill holes inside leaf
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel_close)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel_open)

    # Keep significant leaf components (> 2% of image)
    contours_leaf, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_leaf_mask = np.zeros_like(leaf_mask)
    leaf_boxes: List[List[float]] = []
    for cnt in contours_leaf:
        area = cv2.contourArea(cnt)
        if area > total_px * 0.02:
            cv2.drawContours(clean_leaf_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            x, y, bw, bh = cv2.boundingRect(cnt)
            leaf_boxes.append([
                round((x + bw / 2) / w_img, 6),
                round((y + bh / 2) / h_img, 6),
                round(bw / w_img, 6),
                round(bh / h_img, 6),
            ])

    leaf_area_px = int(np.count_nonzero(clean_leaf_mask))
    if leaf_area_px == 0:
        # Fallback to central 70% if background has similar saturation
        clean_leaf_mask[:, :] = 255
        leaf_area_px = int(total_px)
        leaf_boxes = [[0.5, 0.5, 0.9, 0.9]]

    # Lesion detection inside the leaf mask:
    # 1. Brown/dark necrotic spots & rust/algal spots: hue 0..24 or high a-channel (>132)
    necrotic = cv2.inRange(hsv, np.array([0, 35, 20]), np.array([24, 255, 210]))
    # 2. Chlorotic yellow halos: hue 20..34, moderate-high value
    chlorotic = cv2.inRange(hsv, np.array([20, 45, 70]), np.array([33, 255, 255]))
    # 3. Powdery mildew / pale fungal patches inside leaf: low saturation, high L (>165)
    powdery = np.where((s_ch < 45) & (lab[:, :, 0] > 160), 255, 0).astype(np.uint8)

    lesion_raw = cv2.bitwise_or(necrotic, cv2.bitwise_or(chlorotic, powdery))
    lesion_mask = cv2.bitwise_and(lesion_raw, clean_leaf_mask)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    lesion_area_px = int(np.count_nonzero(lesion_mask))
    lesion_contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lesion_boxes: List[List[float]] = []
    min_lesion_area = max(36, total_px * 0.0005)
    for cnt in sorted(lesion_contours, key=cv2.contourArea, reverse=True)[:15]:
        area = cv2.contourArea(cnt)
        if area >= min_lesion_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            lesion_boxes.append([
                round((x + bw / 2) / w_img, 6),
                round((y + bh / 2) / h_img, 6),
                round(bw / w_img, 6),
                round(bh / h_img, 6),
            ])

    severity_pct = round(min(100.0, (lesion_area_px / max(1, leaf_area_px)) * 100.0), 2)

    return {
        "leaf_area_px": leaf_area_px,
        "lesion_area_px": lesion_area_px,
        "severity_pct": severity_pct,
        "leaf_boxes": leaf_boxes,
        "lesion_boxes": lesion_boxes,
    }
