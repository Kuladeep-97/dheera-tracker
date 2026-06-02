import os
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

# Utility function exactly matching the ONNXEngine preprocessing
def letterbox(im, new_shape=(320, 320), color=(114, 114, 114)):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = dw / 2, dh / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im

class YoloCalibrationDataReader(CalibrationDataReader):
    def __init__(self, image_folder, input_name, imgsz=320, num_samples=100):
        super().__init__()
        self.image_folder = image_folder
        self.input_name = input_name
        self.imgsz = imgsz
        
        # Get list of images
        valid_extensions = ('.jpg', '.jpeg', '.png')
        all_files = [f for f in os.listdir(image_folder) if f.lower().endswith(valid_extensions)]
        # Pick a random subset of num_samples
        np.random.seed(42) # For reproducibility
        self.image_files = np.random.choice(all_files, min(num_samples, len(all_files)), replace=False)
        self.enum_data = iter(self.image_files)

    def get_next(self):
        try:
            img_file = next(self.enum_data)
        except StopIteration:
            return None

        img_path = os.path.join(self.image_folder, img_file)
        frame = cv2.imread(img_path)
        if frame is None:
            return self.get_next()

        # Preprocess exactly as in ONNXEngine
        img = letterbox(frame, new_shape=self.imgsz)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blob = blob.transpose((2, 0, 1))  # HWC to CHW
        blob = np.ascontiguousarray(blob)
        blob = blob.astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        return {self.input_name: blob}

def main():
    model_fp32 = 'best.onnx'
    model_quant = 'best_int8.onnx'
    dataset_dir = '/home/dmin/dheera/dataset_occlusion_v1/images/train'

    if not os.path.exists(model_fp32):
        print(f"Error: {model_fp32} not found. Please export to standard ONNX first.")
        return

    # Get the input name from the ONNX model
    session = ort.InferenceSession(model_fp32, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print(f"Model Input Name: {input_name}")

    print(f"Initializing Calibration Data Reader with 100 images from {dataset_dir}...")
    dr = YoloCalibrationDataReader(dataset_dir, input_name, imgsz=320, num_samples=100)

    print("Starting Static Quantization (This will take a minute)...")
    quantize_static(
        model_input=model_fp32,
        model_output=model_quant,
        calibration_data_reader=dr,
        quant_format=QuantFormat.QDQ, # QDQ is standard for modern ONNX quantized models
        op_types_to_quantize=['Conv', 'MatMul', 'Add', 'Mul'],
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=ort.quantization.calibrate.CalibrationMethod.MinMax
    )
    print(f"Static Quantization Complete! Saved as {model_quant}")

if __name__ == '__main__':
    main()
