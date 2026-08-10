"""
Streamlit Fingerprint Matcher
=============================
Replaces `03_predict.ipynb`. Loads the Siamese ResNet-18 trained in
`02_train_model.ipynb`, re-applies the exact preprocessing pipeline from
`01_preprocessing.ipynb` to two uploaded (raw) fingerprint images, fuses the
CNN similarity score with a classical SIFT keypoint-matching score, and
reports MATCH / NON-MATCH against the EER-optimal threshold saved during
training.

Run with:
    streamlit run app.py
"""

import os
import json

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Fingerprint Matcher", page_icon="🔒", layout="wide")

# --------------------------------------------------------------------------
# Constants (must match 01_preprocessing.ipynb / 02_train_model.ipynb)
# --------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)
SEGMENT_BLOCK_SIZE = 16
SEGMENT_MARGIN = 10
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID = (8, 8)
EMBEDDING_DIM = 128
DEFAULT_SIFT_WEIGHT = 0.1  # weight given to the classical SIFT score during fusion


# --------------------------------------------------------------------------
# Preprocessing (identical to 01_preprocessing.ipynb / 03_predict.ipynb)
# --------------------------------------------------------------------------
def local_std_map(image, block):
    img_f = image.astype(np.float32)
    mean = cv2.boxFilter(img_f, -1, (block, block))
    sq_mean = cv2.boxFilter(img_f * img_f, -1, (block, block))
    variance = np.maximum(sq_mean - mean * mean, 0)
    return np.sqrt(variance)


def segment_and_crop(image, block=SEGMENT_BLOCK_SIZE, margin=SEGMENT_MARGIN):
    if image is None:
        return None
    std_map = local_std_map(image, block)
    std_norm = cv2.normalize(std_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(std_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    largest = max(contours, key=cv2.contourArea)
    img_area = image.shape[0] * image.shape[1]
    if cv2.contourArea(largest) < 0.05 * img_area:
        return image
    x, y, w, h = cv2.boundingRect(largest)
    H, W = image.shape[:2]
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(W, x + w + margin), min(H, y + h + margin)
    return image[y0:y1, x0:x1]


def center_and_pad(image, target_size=IMAGE_SIZE):
    if image is None or image.size == 0:
        return np.zeros(target_size, dtype=np.uint8)
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros(target_size, dtype=np.uint8)
    pad_value = int(np.median(image))
    canvas = np.full(target_size, pad_value, dtype=np.uint8)
    scale = min(target_size[0] / h, target_size[1] / w)
    new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
    try:
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except cv2.error:
        return canvas
    pad_y, pad_x = (target_size[0] - new_h) // 2, (target_size[1] - new_w) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas


def enhance_contrast(image):
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(image)


def preprocess_fingerprint(image, target_size=IMAGE_SIZE):
    if image is None:
        return np.zeros(target_size, dtype=np.uint8)
    cropped = segment_and_crop(image)
    padded = center_and_pad(cropped, target_size)
    return enhance_contrast(padded)


# --------------------------------------------------------------------------
# Model (identical architecture to training)
# --------------------------------------------------------------------------
class SiameseResNet(nn.Module):
    def __init__(self, embedding_dim=EMBEDDING_DIM, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet18(weights=weights)
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, embedding_dim)
        self.fc_head = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward_once(self, x):
        return self.resnet(x)

    def forward(self, input1, input2):
        emb1, emb2 = self.forward_once(input1), self.forward_once(input2)
        diff = torch.abs(emb1 - emb2)
        score = self.fc_head(diff).squeeze(-1)
        if score.dim() == 0:
            score = score.unsqueeze(0)
        return score


eval_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def calculate_sift_score(img1_gray, img2_gray):
    sift = cv2.SIFT_create()
    _, des1 = sift.detectAndCompute(img1_gray, None)
    _, des2 = sift.detectAndCompute(img2_gray, None)
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0.0
    matches = cv2.BFMatcher().knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    return min(len(good) / 50.0, 1.0)


@st.cache_resource(show_spinner=False)
def load_model_and_threshold(model_path, results_path):
    """Loads the trained model + EER threshold once per session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")

    model = SiameseResNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with open(results_path, "r") as f:
        training_results = json.load(f)
    threshold = training_results.get("eer_threshold", 0.5)

    return model, threshold, training_results, device


def read_uploaded_image_grayscale(uploaded_file):
    """Reads a Streamlit UploadedFile into an OpenCV grayscale array."""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    return img


def predict_pair(model, device, threshold, sift_weight, img1_raw, img2_raw):
    img1_proc = preprocess_fingerprint(img1_raw)
    img2_proc = preprocess_fingerprint(img2_raw)

    t1 = eval_transform(img1_proc).unsqueeze(0).to(device)
    t2 = eval_transform(img2_proc).unsqueeze(0).to(device)

    with torch.no_grad():
        cnn_score = model(t1, t2).item()

    sift_score = calculate_sift_score(img1_raw, img2_raw)
    final_score = (1 - sift_weight) * cnn_score + sift_weight * sift_score
    decision = "MATCH" if final_score >= threshold else "NON-MATCH"

    return {
        "cnn_score": cnn_score,
        "sift_score": sift_score,
        "final_score": final_score,
        "threshold": threshold,
        "decision": decision,
        "img1_proc": img1_proc,
        "img2_proc": img2_proc,
    }


# --------------------------------------------------------------------------
# Sidebar — configuration
# --------------------------------------------------------------------------
st.sidebar.header("⚙️ Configuration")
st.sidebar.caption("Point these at the outputs of `02_train_model.ipynb`.")

model_path = st.sidebar.text_input(
    "Model file (.pth)",
    value=os.environ.get("FP_MODEL_PATH", r"E:\Mini Project\outputs\siamese_resnet_model.pth"),
)
results_path = st.sidebar.text_input(
    "Training results file (.json)",
    value=os.environ.get("FP_RESULTS_PATH", r"E:\Mini Project\outputs\training_results.json"),
)
sift_weight = st.sidebar.slider(
    "SIFT fusion weight",
    min_value=0.0, max_value=1.0, value=DEFAULT_SIFT_WEIGHT, step=0.05,
    help="Weight given to the classical SIFT score when fusing with the CNN score.",
)
threshold_override = st.sidebar.checkbox("Override decision threshold")
manual_threshold = None
if threshold_override:
    manual_threshold = st.sidebar.slider("Manual threshold", 0.0, 1.0, 0.5, 0.01)

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
st.title("🔒 Fingerprint Matcher")
st.write(
    "Upload two **raw** fingerprint images. The app re-applies the same "
    "segmentation → crop → center-pad → CLAHE pipeline used at training "
    "time, runs the Siamese ResNet-18, fuses it with a classical SIFT "
    "keypoint-matching score, and reports MATCH / NON-MATCH."
)

col_up1, col_up2 = st.columns(2)
with col_up1:
    file1 = st.file_uploader("Fingerprint image 1", type=["tif", "tiff", "png", "jpg", "jpeg", "bmp"], key="f1")
with col_up2:
    file2 = st.file_uploader("Fingerprint image 2", type=["tif", "tiff", "png", "jpg", "jpeg", "bmp"], key="f2")

run_clicked = st.button("Compare fingerprints", type="primary", disabled=not (file1 and file2))

if run_clicked:
    try:
        with st.spinner("Loading model..."):
            model, trained_threshold, training_results, device = load_model_and_threshold(model_path, results_path)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    threshold = manual_threshold if manual_threshold is not None else trained_threshold

    img1_raw = read_uploaded_image_grayscale(file1)
    img2_raw = read_uploaded_image_grayscale(file2)

    if img1_raw is None or img2_raw is None:
        st.error("Could not decode one or both uploaded images.")
        st.stop()

    with st.spinner("Running preprocessing + model inference..."):
        result = predict_pair(model, device, threshold, sift_weight, img1_raw, img2_raw)

    # ---- Result banner ----
    if result["decision"] == "MATCH":
        st.success(f"### ✅ MATCH  (final score {result['final_score']:.4f} ≥ threshold {threshold:.4f})")
    else:
        st.error(f"### ❌ NON-MATCH  (final score {result['final_score']:.4f} < threshold {threshold:.4f})")

    # ---- Score breakdown ----
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CNN score", f"{result['cnn_score']:.4f}")
    m2.metric("SIFT score", f"{result['sift_score']:.4f}")
    m3.metric("Final (fused) score", f"{result['final_score']:.4f}")
    m4.metric("Decision threshold", f"{threshold:.4f}")

    st.caption(
        f"Fusion: final = (1 − {sift_weight:.2f}) × CNN + {sift_weight:.2f} × SIFT."
    )

    # ---- Image views ----
    st.subheader("Images")
    raw_col1, raw_col2 = st.columns(2)
    with raw_col1:
        st.image(Image.open(file1), caption="Image 1 (raw)", use_container_width=True)
    with raw_col2:
        st.image(Image.open(file2), caption="Image 2 (raw)", use_container_width=True)

    with st.expander("Show preprocessed versions (what the model actually sees)"):
        proc_col1, proc_col2 = st.columns(2)
        with proc_col1:
            st.image(result["img1_proc"], caption="Image 1 (preprocessed)", use_container_width=True, clamp=True)
        with proc_col2:
            st.image(result["img2_proc"], caption="Image 2 (preprocessed)", use_container_width=True, clamp=True)

    # ---- Training context ----
    with st.expander("Model training details"):
        st.json(training_results)

elif not (file1 and file2):
    st.info("Upload two fingerprint images above, then click **Compare fingerprints**.")
