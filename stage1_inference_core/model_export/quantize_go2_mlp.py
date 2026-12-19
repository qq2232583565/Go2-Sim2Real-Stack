"""
对 Go2 45->12 策略模型做动态 INT8 权重量化，生成 go2_policy_dummy_int8.onnx，
用于与 FP32 模型在 C++17 ONNX Runtime 中做体积、精度误差与推理速度的真实对比。
"""

from __future__ import annotations

from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    models_dir = Path(__file__).resolve().parent / "models"
    fp32_path = models_dir / "go2_policy_dummy.onnx"
    int8_path = models_dir / "go2_policy_dummy_int8.onnx"

    if not fp32_path.exists():
        raise FileNotFoundError(f"请先运行 export_go2_mlp.py 生成 {fp32_path}")

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    fp32_kb = fp32_path.stat().st_size / 1024.0
    int8_kb = int8_path.stat().st_size / 1024.0
    print(f"FP32 model: {fp32_path.name} ({fp32_kb:.1f} KB)")
    print(f"INT8 model: {int8_path.name} ({int8_kb:.1f} KB, ratio={int8_kb / fp32_kb * 100:.1f}%)")


if __name__ == "__main__":
    main()
