"""
云端 4090 训练完 unitree_rl_lab (rsl_rl) 后的一键 ONNX 标准化导出与黄金校验脚本。

输入：
  --pt         : unitree_rl_lab play.py 导出的 TorchScript policy.pt（或 actor 权重）
  --out-onnx   : 标准化输出路径（如 policy_baseline.onnx / policy_dr.onnx）
  --out-prefix : 同步保存 golden_obs.txt / golden_action.txt 供本地 C++17 跨语言精度对齐

输出契约（严格对齐本地 go2_dds_controller）：
  - Input : name='obs',    shape=[1, 45], dtype=float32
  - Output: name='action', shape=[1, 12], dtype=float32
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", required=True, help="Path to exported TorchScript policy.pt")
    parser.add_argument("--out-onnx", required=True, help="Target .onnx file path")
    parser.add_argument("--obs-dim", type=int, default=45)
    parser.add_argument("--action-dim", type=int, default=12)
    args = parser.parse_args()

    out_onnx = Path(args.out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    # 1. 加载 TorchScript / PyTorch Actor 到 CPU 并切 eval()
    policy = torch.jit.load(args.pt, map_location="cpu").eval()
    dummy_obs = torch.zeros(1, args.obs_dim, dtype=torch.float32)

    # 2. 导出静态 batch=1, opset 17, 固定张量名 obs -> action
    export_kwargs = dict(
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(policy, (dummy_obs,), str(out_onnx), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(policy, (dummy_obs,), str(out_onnx), **export_kwargs)

    # 3. 校验 ONNX 合法性与 PyTorch <-> ORT 数值一致性
    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    golden_obs = rng.standard_normal((1, args.obs_dim)).astype(np.float32)
    with torch.no_grad():
        pt_act = policy(torch.from_numpy(golden_obs)).cpu().numpy()
    ort_act = sess.run(["action"], {"obs": golden_obs})[0]

    assert pt_act.shape == (1, args.action_dim), f"Unexpected action shape: {pt_act.shape}"
    max_err = float(np.max(np.abs(pt_act - ort_act)))
    assert max_err < 1e-5, f"ONNX export mismatch: max_err={max_err:.3e}"

    golden_obs_path = out_onnx.with_name(f"{out_onnx.stem}_golden_obs.txt")
    golden_act_path = out_onnx.with_name(f"{out_onnx.stem}_golden_action.txt")
    np.savetxt(golden_obs_path, golden_obs.reshape(-1), fmt="%.9g")
    np.savetxt(golden_act_path, pt_act.reshape(-1), fmt="%.9g")

    print("=== Cloud 4090 -> Local C++17 ONNX Export PASS ===")
    print(f"ONNX file      : {out_onnx} ({out_onnx.stat().st_size / 1024:.1f} KB)")
    print(f"PT vs ORT err  : {max_err:.3e} (< 1e-5 PASS)")
    print(f"Golden vectors : {golden_obs_path.name}, {golden_act_path.name}")
    print("提示：请同时把云端 deploy.yaml 中的 joint_ids_map 抄到本地 deploy_go2_isaaclab.yaml！")


if __name__ == "__main__":
    main()
