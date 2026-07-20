import os
from pathlib import Path
from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType

def main():
    project_root = Path(__file__).resolve().parents[1]
    weights_dir = project_root / "weights"
    pt_path = weights_dir / "best.pt"
    onnx_path = weights_dir / "best.onnx"
    int8_path = weights_dir / "best_int8.onnx"

    if not pt_path.exists():
        print(f"Error: {pt_path} not found.")
        return

    print(f"Loading YOLO model from {pt_path}...")
    model = YOLO(str(pt_path))

    print(f"Exporting to ONNX format (dynamic batching, 416x416 resolution)...")
    # Setting dynamic=True creates a dynamic batch axis
    model.export(format="onnx", imgsz=416, dynamic=True)

    if not onnx_path.exists():
        print(f"Error: Expected exported ONNX file at {onnx_path}, but it was not found.")
        return

    print(f"Quantizing ONNX model to INT8...")
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8
    )

    print(f"Success! Optimized model saved to: {int8_path}")
    print(f"Original PT size: {os.path.getsize(pt_path) / 1024 / 1024:.2f} MB")
    print(f"Original ONNX size: {os.path.getsize(onnx_path) / 1024 / 1024:.2f} MB")
    print(f"Quantized INT8 size: {os.path.getsize(int8_path) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    main()
