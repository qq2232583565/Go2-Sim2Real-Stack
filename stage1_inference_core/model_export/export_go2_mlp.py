"""
导出对齐宇树 Go2 策略接口的 45 -> 12 维轻量 MLP 为 ONNX，并做数值精度对齐与黄金测试向量落盘。

Go2 unitree_rl_gym 典型 45 维观测向量 (obs) 组成：
  - base_ang_vel      (3)  : 机身角速度 (rad/s)
  - projected_gravity (3)  : 机身坐标系下的重力方向单位向量
  - velocity_commands (3)  : 期望线速度/角速度 (vx, vy, wz)
  - dof_pos - default (12) : 12 个关节相对默认站姿的角度偏差 (rad)
  - dof_vel           (12) : 12 个关节角速度 (rad/s)
  - last_actions      (12) : 上一拍策略输出的 12 维动作
合计：3 + 3 + 3 + 12 + 12 + 12 = 45 维 (float32)

输出 (action)：
  - 12 维关节目标角度偏移量 (float32)，下游经 q_des = default_dof_pos + action_scale * action 送给 500Hz PD。

说明：
  - 若当前环境已装 PyTorch，则直接走 PyTorch -> torch.onnx.export 标准导出链路；
  - 若当前环境未装 PyTorch（例如弱网下跳过 180MB torch 下载），则用 NumPy + onnx.helper 构造完全等价的
    45 -> 128 -> 128 -> 12 (ELU) 计算图，并用 NumPy 参考前向与 ONNX Runtime 做逐元素精度对齐。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

OBS_DIM = 45
HIDDEN_DIM = 128
ACTION_DIM = 12


def _elu_np(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    return np.where(x > 0.0, x, alpha * (np.exp(x) - 1.0)).astype(np.float32)


def build_via_pytorch(onnx_path: Path) -> tuple[str, Callable[[np.ndarray], np.ndarray]]:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)

    class Go2PolicyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(OBS_DIM, HIDDEN_DIM),
                nn.ELU(),
                nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
                nn.ELU(),
                nn.Linear(HIDDEN_DIM, ACTION_DIM),
            )

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.net(obs)

    model = Go2PolicyMLP().eval()
    dummy_obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)

    kwargs = dict(
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (dummy_obs,), str(onnx_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy_obs,), str(onnx_path), **kwargs)

    def ref_forward(obs_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(obs_np)).numpy()

    return f"PyTorch {torch.__version__}", ref_forward


def build_via_numpy_onnx(onnx_path: Path) -> tuple[str, Callable[[np.ndarray], np.ndarray]]:
    rng = np.random.default_rng(42)

    def init_linear(in_dim: int, out_dim: int) -> tuple[np.ndarray, np.ndarray]:
        bound = 1.0 / np.sqrt(in_dim)
        w = rng.uniform(-bound, bound, size=(out_dim, in_dim)).astype(np.float32)
        b = rng.uniform(-bound, bound, size=(out_dim,)).astype(np.float32)
        return w, b

    w1, b1 = init_linear(OBS_DIM, HIDDEN_DIM)
    w2, b2 = init_linear(HIDDEN_DIM, HIDDEN_DIM)
    w3, b3 = init_linear(HIDDEN_DIM, ACTION_DIM)

    obs_vi = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])
    act_vi = helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, ACTION_DIM])

    initializers = [
        numpy_helper.from_array(w1, name="fc1.weight"),
        numpy_helper.from_array(b1, name="fc1.bias"),
        numpy_helper.from_array(w2, name="fc2.weight"),
        numpy_helper.from_array(b2, name="fc2.bias"),
        numpy_helper.from_array(w3, name="fc3.weight"),
        numpy_helper.from_array(b3, name="fc3.bias"),
    ]

    nodes = [
        helper.make_node("Gemm", ["obs", "fc1.weight", "fc1.bias"], ["h1_pre"], transB=1),
        helper.make_node("Elu", ["h1_pre"], ["h1"], alpha=1.0),
        helper.make_node("Gemm", ["h1", "fc2.weight", "fc2.bias"], ["h2_pre"], transB=1),
        helper.make_node("Elu", ["h2_pre"], ["h2"], alpha=1.0),
        helper.make_node("Gemm", ["h2", "fc3.weight", "fc3.bias"], ["action"], transB=1),
    ]

    graph = helper.make_graph(nodes, "go2_policy_mlp", [obs_vi], [act_vi], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(onnx_path))

    def ref_forward(obs_np: np.ndarray) -> np.ndarray:
        h1 = _elu_np(obs_np @ w1.T + b1)
        h2 = _elu_np(h1 @ w2.T + b2)
        return (h2 @ w3.T + b3).astype(np.float32)

    return "NumPy + onnx.helper (PyTorch-equivalent Gemm+ELU MLP)", ref_forward


def main() -> None:
    rng = np.random.default_rng(123)

    out_dir = Path(__file__).resolve().parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "go2_policy_dummy.onnx"
    golden_obs_path = out_dir / "golden_obs.txt"
    golden_act_path = out_dir / "golden_action.txt"

    # 1. 导出 45 -> 128 -> 128 -> 12 (ELU) MLP 为 ONNX
    try:
        backend_name, ref_forward = build_via_pytorch(onnx_path)
    except ImportError:
        backend_name, ref_forward = build_via_numpy_onnx(onnx_path)

    # 2. 校验 ONNX 计算图结构合法性
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # 3. 用 ONNX Runtime (单线程 CPU) 推理并与参考前向逐元素比对
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    golden_obs_np = rng.standard_normal((1, OBS_DIM)).astype(np.float32)
    ref_golden_act = ref_forward(golden_obs_np)
    ort_golden_act = session.run(["action"], {"obs": golden_obs_np})[0]
    golden_max_err = float(np.max(np.abs(ref_golden_act - ort_golden_act)))

    batch_max_err = 0.0
    for _ in range(100):
        obs = rng.standard_normal((1, OBS_DIM)).astype(np.float32)
        ref_out = ref_forward(obs)
        ort_out = session.run(["action"], {"obs": obs})[0]
        batch_max_err = max(batch_max_err, float(np.max(np.abs(ref_out - ort_out))))

    assert golden_max_err < 1e-5 and batch_max_err < 1e-5, (
        f"精度对齐失败！golden_err={golden_max_err:.3e}, batch_err={batch_max_err:.3e}"
    )

    # 4. 保存黄金输入/输出向量，供后续 C++17 ONNX Runtime 做跨语言精度校验
    np.savetxt(golden_obs_path, golden_obs_np.reshape(-1), fmt="%.9g")
    np.savetxt(golden_act_path, ref_golden_act.reshape(-1), fmt="%.9g")

    # 5. 记录 Python 单线程 ORT 延迟基线（2000 帧，单位 us）
    for _ in range(100):
        session.run(["action"], {"obs": golden_obs_np})
    latencies_us = []
    for _ in range(2000):
        t0 = time.perf_counter_ns()
        session.run(["action"], {"obs": golden_obs_np})
        t1 = time.perf_counter_ns()
        latencies_us.append((t1 - t0) / 1000.0)
    lat = np.array(latencies_us)

    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print("=== Go2 45->12 ONNX Export & Verification ===")
    print(f"Export backend : {backend_name}")
    print(f"ONNX file      : {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    print(f"Input  tensor  : name='{inp.name}', shape={inp.shape}, dtype={inp.type}")
    print(f"Output tensor  : name='{out.name}', shape={out.shape}, dtype={out.type}")
    print(f"Golden max err : {golden_max_err:.3e} (< 1e-5 PASS)")
    print(f"100-run max err: {batch_max_err:.3e} (< 1e-5 PASS)")
    print(f"Python ORT (1T): P50={np.percentile(lat, 50):.1f} us, "
          f"P99={np.percentile(lat, 99):.1f} us, Max={np.max(lat):.1f} us")
    print(f"Golden vectors : {golden_obs_path.name}, {golden_act_path.name}")


if __name__ == "__main__":
    main()
