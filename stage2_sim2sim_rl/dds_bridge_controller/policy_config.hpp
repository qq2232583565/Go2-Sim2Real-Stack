#pragma once

#include <yaml-cpp/yaml.h>

#include <array>
#include <stdexcept>
#include <string>

#include "safety_fsm.hpp"

namespace go2 {

// 对齐 Isaac Lab (unitree_rl_lab) 与 Unitree SDK2 的策略部署契约
struct PolicyDeployConfig {
  std::string name = "default";
  std::string model_path =
      "../../stage1_inference_core/model_export/models/go2_policy_dummy.onnx";

  // 关节重映射表：policy_idx (0..11) -> sdk2_motor_idx (0..11)
  // SDK2 顺序: FR(0,1,2), FL(3,4,5), RR(6,7,8), RL(9,10,11)
  // 默认恒等映射 [0..11]；Isaac Lab USD 常见广度优先顺序可通过 YAML 覆盖
  std::array<int, 12> joint_ids_map = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

  // 默认站立关节角度（按 SDK2 顺序存储，避免与映射表混淆）
  std::array<float, 12> default_joint_pos_sdk = {
      -0.1f, 0.8f, -1.5f,  // FR
       0.1f, 0.8f, -1.5f,  // FL
      -0.1f, 1.0f, -1.5f,  // RR
       0.1f, 1.0f, -1.5f,  // RL
  };

  // 45 维观测各分段缩放系数（对齐 unitree_rl_lab velocity_env_cfg.py）
  float ang_vel_scale = 0.2f;
  std::array<float, 3> cmd_scale = {1.0f, 1.0f, 1.0f};
  float dof_pos_scale = 1.0f;
  float dof_vel_scale = 0.05f;
  float action_clip = 10.0f;
};

inline void ValidateJointMap(const std::array<int, 12>& map) {
  std::array<bool, 12> seen{};
  for (int idx : map) {
    if (idx < 0 || idx >= 12 || seen[idx]) {
      throw std::invalid_argument(
          "Invalid joint_ids_map: must be a permutation of 0..11 without duplicates.");
    }
    seen[idx] = true;
  }
}

inline PolicyDeployConfig LoadDeployYaml(const std::string& yaml_path, SafetyConfig& safety) {
  YAML::Node root = YAML::LoadFile(yaml_path);
  PolicyDeployConfig cfg{};

  if (root["name"]) cfg.name = root["name"].as<std::string>();
  if (root["model_path"]) cfg.model_path = root["model_path"].as<std::string>();

  if (root["joint_ids_map"]) {
    const auto node = root["joint_ids_map"];
    if (!node.IsSequence() || node.size() != 12) {
      throw std::invalid_argument("YAML joint_ids_map must contain exactly 12 integers.");
    }
    for (std::size_t i = 0; i < 12; ++i) {
      cfg.joint_ids_map[i] = node[i].as<int>();
    }
  }
  ValidateJointMap(cfg.joint_ids_map);

  if (root["default_joint_pos_sdk"]) {
    const auto node = root["default_joint_pos_sdk"];
    if (!node.IsSequence() || node.size() != 12) {
      throw std::invalid_argument("YAML default_joint_pos_sdk must contain exactly 12 floats.");
    }
    for (std::size_t i = 0; i < 12; ++i) {
      cfg.default_joint_pos_sdk[i] = node[i].as<float>();
    }
  }

  if (root["obs_scales"]) {
    const auto obs = root["obs_scales"];
    if (obs["ang_vel"]) cfg.ang_vel_scale = obs["ang_vel"].as<float>();
    if (obs["dof_pos"]) cfg.dof_pos_scale = obs["dof_pos"].as<float>();
    if (obs["dof_vel"]) cfg.dof_vel_scale = obs["dof_vel"].as<float>();
    if (obs["cmd"] && obs["cmd"].IsSequence() && obs["cmd"].size() == 3) {
      for (std::size_t i = 0; i < 3; ++i) {
        cfg.cmd_scale[i] = obs["cmd"][i].as<float>();
      }
    }
  }

  if (root["control"]) {
    const auto ctrl = root["control"];
    if (ctrl["stand_kp"]) safety.stand_kp = ctrl["stand_kp"].as<float>();
    if (ctrl["stand_kd"]) safety.stand_kd = ctrl["stand_kd"].as<float>();
    if (ctrl["policy_kp"]) safety.policy_kp = ctrl["policy_kp"].as<float>();
    if (ctrl["policy_kd"]) safety.policy_kd = ctrl["policy_kd"].as<float>();
    if (ctrl["damping_kd"]) safety.damping_kd = ctrl["damping_kd"].as<float>();
    if (ctrl["action_scale"]) safety.action_scale = ctrl["action_scale"].as<float>();
    if (ctrl["action_clip"]) cfg.action_clip = ctrl["action_clip"].as<float>();
  }

  if (root["safety"]) {
    const auto s = root["safety"];
    if (s["max_tilt_deg"]) {
      safety.max_tilt_rad = s["max_tilt_deg"].as<float>() * 3.14159265f / 180.0f;
    }
    if (s["state_timeout_ms"]) safety.state_timeout_ms = s["state_timeout_ms"].as<int64_t>();
  }

  return cfg;
}

}  // namespace go2
