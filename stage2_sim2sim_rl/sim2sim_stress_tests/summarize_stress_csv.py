"""
汇总多组 Sim2Sim 压测 CSV（由 go2_dds_controller --log-csv 生成），
输出可直接贴进实验报告 / GitHub PR 的 Markdown A/B 对照表。

用法示例：
  python3 summarize_stress_csv.py logs/groupA_ice_delay.csv logs/groupB_ice_delay.csv
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path


def analyze_csv(path: Path) -> dict[str, object]:
    policy_ticks = 0
    max_roll = 0.0
    max_pitch = 0.0
    infer_us: list[float] = []
    ended_by_estop = False
    prev_mode = ""

    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mode = row["mode"]
            if mode == "RL_POLICY":
                policy_ticks += 1
                max_roll = max(max_roll, abs(float(row["roll_deg"])))
                max_pitch = max(max_pitch, abs(float(row["pitch_deg"])))
                infer_us.append(float(row["infer_us"]))
            elif mode == "E_STOP" and prev_mode == "RL_POLICY":
                ended_by_estop = True
            prev_mode = mode

    infer_us.sort()
    p50 = infer_us[len(infer_us) // 2] if infer_us else 0.0
    p99 = infer_us[min(len(infer_us) - 1, math.floor(0.99 * len(infer_us)))] if infer_us else 0.0

    return {
        "name": path.stem,
        "survival_s": policy_ticks * 0.02,
        "ticks": policy_ticks,
        "max_roll_deg": max_roll,
        "max_pitch_deg": max_pitch,
        "infer_p50_us": p50,
        "infer_p99_us": p99,
        "estop": "YES" if ended_by_estop else "NO",
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 summarize_stress_csv.py <run1.csv> [run2.csv ...]")
        sys.exit(1)

    rows = [analyze_csv(Path(p)) for p in sys.argv[1:]]
    print(r"| 实验组 | RL 存活时长 (s) | 最大 \|Roll\| (°) | 最大 \|Pitch\| (°) | 推理 P50 / P99 (us) | 触发急停 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['name']} | {r['survival_s']:.2f} ({r['ticks']} ticks) | "
            f"{r['max_roll_deg']:.1f} | {r['max_pitch_deg']:.1f} | "
            f"{r['infer_p50_us']:.1f} / {r['infer_p99_us']:.1f} | {r['estop']} |"
        )


if __name__ == "__main__":
    main()
