# 云端 RTX 4090 A/B 组对照训练与回本地压测操作手册

> 目标：花 1~2 小时云端 RTX 4090 算力，完成 Go2 45 维盲走策略的 **A 组（裸训 Baseline） vs B 组（域随机化 DR）** 训练，导出标准 `.onnx` 拉回本地 MuJoCo 做冰面（0.25）+ 延迟 + 侧推压测。

---

## 一、云端 4090 环境准备（建议租 AutoDL / 算力云带 Isaac Sim + Isaac Lab 预装镜像）

```bash
# 1. 拉取宇树官方 Isaac Lab 训练仓库
git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_lab.git
cd unitree_rl_lab
pip install -e source/unitree_rl_lab
```

确认 Go2 任务可列出：
```bash
python scripts/list_envs.py | grep -i go2
# 典型任务名：Unitree-Go2-Velocity
```

---

## 二、运行 A/B 组对照训练（控制变量：同架构、同 4096 环境、同 1500 轮）

对照本目录 `ab_env_overrides.py` 中的参数差异修改 `source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py`：

### 1. A 组（Baseline 裸训：无 DR、理想地面摩擦 1.0、无噪声/负重/侧推）
```bash
python scripts/rsl_rl/train.py \
  --task Unitree-Go2-Velocity \
  --num_envs 4096 \
  --max_iterations 1500 \
  --headless \
  --run_name groupA_baseline
```

### 2. B 组（Sim2Real DR：摩擦 `[0.20, 1.25]` + 负重 `[-1, +3] kg` + 噪声 + 侧推 + 1-step 延迟）
```bash
python scripts/rsl_rl/train.py \
  --task Unitree-Go2-Velocity \
  --num_envs 4096 \
  --max_iterations 1500 \
  --headless \
  --run_name groupB_dr
```

*(单组 4096 环境 × 1500 iterations 在 RTX 4090 上通常仅需约 15~25 分钟。)*

---

## 三、在云端导出标准 `.onnx` 并记录 `joint_ids_map`

```bash
# 1. 用官方 play.py 导出 policy.pt 与 deploy.yaml（内含精确的 joint_ids_map）
python scripts/rsl_rl/play.py --task Unitree-Go2-Velocity --num_envs 1 --headless \
  --load_run <groupA_run_dir>

# 2. 用本仓库脚本转成标准 obs[1,45] -> action[1,12] ONNX + 黄金向量
python export_isaaclab_to_onnx.py \
  --pt logs/rsl_rl/unitree_go2_velocity/<groupA_run_dir>/exported/policy.pt \
  --out-onnx exported_models/policy_baseline.onnx

python export_isaaclab_to_onnx.py \
  --pt logs/rsl_rl/unitree_go2_velocity/<groupB_run_dir>/exported/policy.pt \
  --out-onnx exported_models/policy_dr.onnx
```

将 `policy_baseline.onnx`、`policy_dr.onnx`、对应 `*_golden_*.txt` 和 `deploy.yaml` 下载回本地 WSL2（D 盘）：
`~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/rl_training_configs/exported_models/`

---

## 四、回本地 WSL2 做冰面 (0.25) + 延迟 + 侧推 A/B 压测

### 1. 先用 `v0.1` 的 `rt_policy_bench` 验跨语言精度（< 1e-5 PASS）
```bash
~/Go2-Sim2Real-Stack/stage1_inference_core/build/rt_policy_bench \
  --model ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/rl_training_configs/exported_models/policy_dr.onnx \
  --golden-obs ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/rl_training_configs/exported_models/policy_dr_golden_obs.txt \
  --golden-action ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/rl_training_configs/exported_models/policy_dr_golden_action.txt \
  --steps 100 --pin-core 2
```

### 2. 终端 1 启动本地冰面 MuJoCo 场景（摩擦 `0.25`）
```bash
bash ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/sim2sim_stress_tests/run_ice_sim.sh
```

### 3. 终端 2 分别跑 A 组与 B 组（开启 `--delay-steps 1` 注入 20ms 延迟 + 写 CSV）
```bash
cd ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/dds_bridge_controller

# A 组裸训 Baseline
./build/go2_dds_controller \
  --config configs/deploy_go2_isaaclab.yaml \
  --model ../rl_training_configs/exported_models/policy_baseline.onnx \
  --delay-steps 1 --cmd-vx 0.5 \
  --log-csv ../sim2sim_stress_tests/logs/groupA_ice_delay.csv

# B 组 Sim2Real DR
./build/go2_dds_controller \
  --config configs/deploy_go2_isaaclab.yaml \
  --model ../rl_training_configs/exported_models/policy_dr.onnx \
  --delay-steps 1 --cmd-vx 0.5 \
  --log-csv ../sim2sim_stress_tests/logs/groupB_ice_delay.csv
```

### 4. 一键生成 Markdown A/B 对照表
```bash
python3 ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/sim2sim_stress_tests/summarize_stress_csv.py \
  ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/sim2sim_stress_tests/logs/groupA_ice_delay.csv \
  ~/Go2-Sim2Real-Stack/stage2_sim2sim_rl/sim2sim_stress_tests/logs/groupB_ice_delay.csv
```
