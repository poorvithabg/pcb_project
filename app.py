import streamlit as st
import cv2
import os
import yaml
import tempfile
from collections import Counter
from ultralytics import YOLO

# =========================
# CONFIGURATION
# =========================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(ROOT_DIR, "dataset1")  # dataset root (contains train/valid/test)
MODEL_PATH = os.path.join(ROOT_DIR, "runs", "detect", "dataset1_runs", "weights", "best.pt")
DATASET_YAML = os.path.join(BASE_DIR, "data.yaml")

# =========================
# LOAD MODEL + CLASS NAMES
# =========================
with open(DATASET_YAML, "r") as f:
    data_cfg = yaml.safe_load(f)
class_names = data_cfg["names"]

model = YOLO(MODEL_PATH)

# =========================
# HELPER FUNCTIONS
# =========================
def load_ground_truth(label_dir, image_filename, img_w, img_h):
    """Load YOLO txt and convert to [x1, y1, x2, y2, class_id]."""
    label_path = os.path.join(label_dir, os.path.splitext(image_filename)[0] + ".txt")
    if not os.path.exists(label_path):
        return []
    boxes = []
    with open(label_path, "r") as f:
        for line in f:
            cls, x, y, w, h = map(float, line.strip().split())
            x1 = int((x - w / 2.0) * img_w)
            y1 = int((y - h / 2.0) * img_h)
            x2 = int((x + w / 2.0) * img_w)
            y2 = int((y + h / 2.0) * img_h)
            boxes.append([x1, y1, x2, y2, int(cls)])
    return boxes

def draw_gt_boxes(image, gt_boxes):
    img = image.copy()
    for x1, y1, x2, y2, cls in gt_boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # green
        cv2.putText(img, class_names[cls], (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    return img

def draw_pred_boxes(image, pred_boxes):
    img = image.copy()
    for x1, y1, x2, y2, cls in pred_boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)  # red
        cv2.putText(img, class_names[cls], (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return img


# =========================
# STREAMLIT APP
# =========================
st.title("🔎 PCB Component Detection Viewer")

uploaded_file = st.file_uploader("Upload a test image", type=["jpg", "jpeg", "png"]) 
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
        tmp.write(uploaded_file.read())
        img_path = tmp.name

    image_bgr = cv2.imread(img_path)
    if image_bgr is None:
        st.error("Could not read the uploaded image.")
    else:
        img_h, img_w = image_bgr.shape[:2]

        # Ground truth from test/labels
        labels_dir = os.path.join(BASE_DIR, "test", "labels")
        gt_boxes = load_ground_truth(labels_dir, uploaded_file.name, img_w, img_h)

        # Inference
        results = model(img_path)[0]
        pred_boxes = []
        for b in results.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            cls_id = int(b.cls[0].item())
            pred_boxes.append([x1, y1, x2, y2, cls_id])

        # Draw
        gt_img = draw_gt_boxes(image_bgr, gt_boxes)
        pred_img = draw_pred_boxes(image_bgr, pred_boxes)

        # Show side by side
        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB),
                     caption="Ground Truth (green)", use_column_width=True)
        with col2:
            st.image(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB),
                     caption="Predictions (red)", use_column_width=True)

        # List of GT labels present in the image
        gt_label_names = [class_names[b[4]] for b in gt_boxes]
        if gt_label_names:
            counts = Counter(gt_label_names)
            st.subheader("Ground Truth Labels in Image")
            st.write(", ".join([f"{name} x{counts[name]}" for name in counts]))
        else:
            st.info("No ground truth label file found for this image in test/labels.")
