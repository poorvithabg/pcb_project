from ultralytics import YOLO

model = YOLO("yolo11n.pt")  

model.train(
    data=r"D:\Pcb_project\dataset1\data.yaml",  # correct path
    epochs=2,
    imgsz=640,
    batch=16,
    device='cpu',
    name="dataset1_runs"
)
