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
    """Load label .txt and convert to [x1, y1, x2, y2, class_id].

    Supports multiple formats per line:
    - 5 values:  class x y w h                (YOLO bbox, normalized)
    - 6+ values: class x y w h ...            (YOLO bbox + extras, ignore extras)
    - 9+ values: class x1 y1 x2 y2 ...        (polygon points, derive bbox)
    Coordinates are treated as normalized if they are in [0,1]; otherwise as pixels.
    """
    label_path = os.path.join(label_dir, os.path.splitext(image_filename)[0] + ".txt")
    if not os.path.exists(label_path):
        return []

    def to_pixels_x(value):
        return int(value * img_w) if 0.0 <= value <= 1.0 else int(value)

    def to_pixels_y(value):
        return int(value * img_h) if 0.0 <= value <= 1.0 else int(value)

    def xywh_to_xyxy(x_c, y_c, w, h):
        # Assume normalized if values are within [0,1]
        x1 = to_pixels_x(x_c - w / 2.0)
        y1 = to_pixels_y(y_c - h / 2.0)
        x2 = to_pixels_x(x_c + w / 2.0)
        y2 = to_pixels_y(y_c + h / 2.0)
        return [x1, y1, x2, y2]

    boxes = []
    with open(label_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cls_id = int(float(parts[0]))
            except Exception:
                continue

            # Parse remaining numeric values
            try:
                nums = list(map(float, parts[1:]))
            except Exception:
                continue

            x1 = y1 = x2 = y2 = None

            if len(nums) >= 4:
                # Heuristic: if we have exactly 4 numbers, or 5+ where first 4 look like xywh,
                # treat first 4 as YOLO xywh and ignore extras (e.g., confidence)
                # Otherwise, if we have an even number >= 8, treat as polygon points.
                if len(nums) == 4:
                    x_c, y_c, w, h = nums[:4]
                    x1, y1, x2, y2 = xywh_to_xyxy(x_c, y_c, w, h)
                elif len(nums) >= 8 and len(nums) % 2 == 0:
                    # Polygon: nums = [x1, y1, x2, y2, ...]
                    xs = [to_pixels_x(nums[i]) for i in range(0, len(nums), 2)]
                    ys = [to_pixels_y(nums[i]) for i in range(1, len(nums), 2)]
                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)
                else:
                    # Fallback: treat first 4 as xywh
                    x_c, y_c, w, h = nums[:4]
                    x1, y1, x2, y2 = xywh_to_xyxy(x_c, y_c, w, h)

            if None not in (x1, y1, x2, y2):
                boxes.append([x1, y1, x2, y2, cls_id])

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
                     caption="Ground Truth (green)", use_container_width=True)
        with col2:
            st.image(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB),
                     caption="Predictions (red)", use_container_width=True)

        # List of GT labels present in the image
        gt_label_names = [class_names[b[4]] for b in gt_boxes]
        if gt_label_names:
            counts = Counter(gt_label_names)
            st.subheader("Ground Truth Labels in Image")
            st.write(", ".join([f"{name} x{counts[name]}" for name in counts]))
        else:
            st.info("No ground truth label file found for this image in test/labels.")
