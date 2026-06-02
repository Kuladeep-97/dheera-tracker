from ultralytics import YOLO

# Load the PyTorch model
model = YOLO('best.pt')

# Export the model to ONNX format with static INT8 quantization
print("Exporting model to INT8 ONNX format with static quantization...")
model.export(format='onnx', imgsz=320, simplify=True, dynamic=False, int8=True, data='/home/dmin/dheera/dataset_occlusion_v1/data.yaml')
print("Export complete!")
