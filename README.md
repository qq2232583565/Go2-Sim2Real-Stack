# Go2-Sim2Real-Stack

纯仿真全栈实战项目：打通宇树 Go2 四足机器人从底层 C++ 端侧推理、MuJoCo + CycloneDDS 跨进程运动控制、云端 RL 训练与 Sim2Sim 抗扰压测，到 ROS 2 + Nav2 避障与 FAST-LIO2 3D 建图的完整工程链路。

## 阶段规划

- `stage1_inference_core/` (`v0.1`)：L1 单关节 PD/QDD 直觉实验 + PyTorch→ONNX 45→12 导出 + C++17 ONNX Runtime 50Hz 绑核推理底座
- `stage2_sim2sim_rl/` (`v0.2`)：`unitree_mujoco` + CycloneDDS 闭环 + 安全状态机 + 云端 4090 A/B 域随机化训练与本地抗扰压测
- `stage3_ros2_nav_slam/` (`v0.3`)：ROS 2 Jazzy + Nav2 `/cmd_vel` 桥接 + FAST-LIO2 3D SLAM 故障对照实验
- `stage4_lerobot_system2/` (`v0.4`, 选修)：LeRobot ACT 仿真训练与静止帧清洗 + System 2 任务调度
