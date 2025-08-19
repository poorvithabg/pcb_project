# PCB Component Detection (YOLO + Streamlit)

A minimal Streamlit app to visualize ground-truth vs. YOLO predictions for PCB components.

## Setup

1. Install dependencies:
```bash
pip install -U ultralytics streamlit opencv-python pyyaml
```

2. Ensure `dataset1/data.yaml` exists with your class names.

3. Place your trained weights at:
```
runs/detect/dataset1_runs/weights/best.pt
```

## Run
```bash
streamlit run app.py
```

## Notes
- Large artifacts (datasets, images, runs, weights) are ignored by Git via `.gitignore`.
