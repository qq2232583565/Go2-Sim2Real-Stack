"""
云端 RTX 4090 (Isaac Lab / unitree_rl_lab) A/B 组对照训练参数清单。

设计目标（控制变量法，严格对齐 Sim2Sim 冰面 + 延迟 + 侧推压测）：
  - Group A (Baseline 裸训)：固定地面摩擦 1.0、关闭负重随机化、关闭随机侧推、关闭观测噪声、零延迟。
  - Group B (Sim2Real DR)  ：开启地面摩擦随机化 [0.20, 1.25]、机身负重 [-1.0, +3.0] kg、
                              周期性随机侧推、传感器噪声，以及 1-step (20ms，覆盖 15ms 目标) 动作延迟。

用法：
  在云端 4090 的 unitree_rl_lab 仓库中，参考本文件中的 A/B 组差异修改
  source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py，
  分别以 --run_name groupA_baseline 与 --run_name groupB_dr 启动 4096 环境并行训练。
"""

AB_EXPERIMENT_SPECS = {
    "groupA_baseline": {
        "description": "无域随机化裸训对照组（理想摩擦 1.0、无噪声、无负重、无外力侧推）",
        "num_envs": 4096,
        "max_iterations": 1500,
        "events": {
            "physics_material_static_friction_range": (1.0, 1.0),
            "physics_material_dynamic_friction_range": (1.0, 1.0),
            "add_base_mass_enabled": False,
            "push_robot_enabled": False,
        },
        "observations": {
            "enable_corruption": False,  # 关闭 IMU/编码器噪声
        },
        "action_delay_steps": 0,  # 0 ms 延迟
    },
    "groupB_dr": {
        "description": "Sim2Real 域随机化抗扰组（低摩擦覆盖 0.25 冰面 + 负重 + 噪声 + 侧推 + 延迟）",
        "num_envs": 4096,
        "max_iterations": 1500,
        "events": {
            "physics_material_static_friction_range": (0.20, 1.25),
            "physics_material_dynamic_friction_range": (0.20, 1.25),
            "add_base_mass_enabled": True,
            "add_base_mass_range_kg": (-1.0, 3.0),
            "push_robot_enabled": True,
            "push_robot_interval_s": (5.0, 10.0),
            "push_robot_vel_xy_mps": (-0.6, 0.6),
        },
        "observations": {
            "enable_corruption": True,  # 开启 ang_vel/gravity/dof_pos/dof_vel 噪声
        },
        "action_delay_steps": 1,  # 1 step @ 50Hz = 20ms（覆盖本地 15~20ms 延迟压测）
    },
}


if __name__ == "__main__":
    import json

    print(json.dumps(AB_EXPERIMENT_SPECS, indent=2, ensure_ascii=False))
