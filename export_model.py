from ultralytics import YOLO

# Load the PyTorch model
model = YOLO('best.pt')

# Export the model to OpenVINO format
print("Exporting model to OpenVINO format...")
model.export(format='openvino', imgsz=480, half=False)
print("Export complete!")
