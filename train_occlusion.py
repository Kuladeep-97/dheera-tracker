from ultralytics import YOLO

print("Starting YOLOv11 Nano training for occlusion robustness...")
# Fine-tune from the current best model to preserve existing knowledge
model = YOLO("best.pt")

results = model.train(
    data="dataset_occlusion_v1/data.yaml",
    epochs=10, 
    imgsz=640,
    project="runs",
    name="occlusion_glove_detection_v1",
    exist_ok=True
)

print("Training complete! Best model saved to runs/occlusion_glove_detection_v1/weights/best.pt")
