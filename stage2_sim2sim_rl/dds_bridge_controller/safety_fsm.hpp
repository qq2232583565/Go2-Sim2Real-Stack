#pragma once

#include <array>
#include <cmath>
#include <string>

namespace go2 {

enum class ControlMode {
  DAMPING,   // 软阻尼保护态：kp=0, kd=3.5，安全上电/缓慢趴下
  STAND_UP,  // 缓启站立态：2.0s 平滑插值到默认站姿，避免瞬时大误差猛踹
  RL_POLICY, // 50Hz ONNX 策略接管态：由 v0.1 PolicyRunner 输出 12 维动作偏移
  E_STOP,    // 急停锁定态：倾角超限或 DDS 断流自动触发，强制回阻尼
};

inline const char* ModeToString(ControlMode mode) {
  switch (mode) {
    case ControlMode::DAMPING:
      return "DAMPING";
    case ControlMode::STAND_UP:
      return "STAND_UP";
    case ControlMode::RL_POLICY:
      return "RL_POLICY";
    case ControlMode::E_STOP:
      return "E_STOP";
  }
  return "UNKNOWN";
}

// 对齐 unitree_rl_gym / unitree_mujoco Go2 的 12 关节默认站立角度 (rad)
// 关节顺序: FR(hip,thigh,calf), FL(hip,thigh,calf), RR(hip,thigh,calf), RL(hip,thigh,calf)
inline constexpr std::array<float, 12> kDefaultStandPos = {
    0.0f,  0.8f, -1.5f,  // FR
    0.0f,  0.8f, -1.5f,  // FL
    0.0f,  0.8f, -1.5f,  // RR
    0.0f,  0.8f, -1.5f,  // RL
};

struct SafetyConfig {
  float max_tilt_rad = 0.85f;      // 约 48.7 度，roll 或 pitch 超过即触发 E_STOP
  int64_t state_timeout_ms = 200;  // 超过 200ms 未收到 rt/lowstate 即判定通信断流
  float stand_duration_sec = 2.0f; // 缓启站立插值时间
  float stand_kp = 45.0f;          // 站立阶段目标刚度（可从 CLI 故意调大演示震荡）
  float stand_kd = 3.0f;           // 站立阶段目标阻尼
  float policy_kp = 25.0f;         // RL 策略接管时的底层 PD 刚度
  float policy_kd = 0.8f;          // RL 策略接管时的底层 PD 阻尼
  float damping_kd = 3.5f;         // 阻尼/急停模式下的保护阻尼
  float action_scale = 0.25f;      // q_des = default_pos + action_scale * action
};

class SafetyFsm {
 public:
  explicit SafetyFsm(const SafetyConfig& cfg) : cfg_(cfg) {}

  ControlMode mode() const { return mode_; }
  const std::string& estop_reason() const { return estop_reason_; }

  // 每次 50Hz 控制循环先执行安全体检（大倾角 / 通信断流）
  void CheckSafety(float roll_rad, float pitch_rad, int64_t state_age_ms, bool has_received_state) {
    if (mode_ == ControlMode::DAMPING || mode_ == ControlMode::E_STOP) {
      return;
    }
    if (!has_received_state || state_age_ms > cfg_.state_timeout_ms) {
      TriggerEStop("rt/lowstate timeout (" + std::to_string(state_age_ms) + " ms)");
      return;
    }
    if (std::abs(roll_rad) > cfg_.max_tilt_rad || std::abs(pitch_rad) > cfg_.max_tilt_rad) {
      TriggerEStop("excessive body tilt (roll=" + std::to_string(roll_rad * 57.2958f) +
                   " deg, pitch=" + std::to_string(pitch_rad * 57.2958f) + " deg)");
    }
  }

  // 请求进入缓启站立（记录当前关节角作为插值起点）
  bool RequestStandUp(const std::array<float, 12>& current_q, double now_sec) {
    if (mode_ != ControlMode::DAMPING) {
      return false;
    }
    stand_start_q_ = current_q;
    stand_start_sec_ = now_sec;
    mode_ = ControlMode::STAND_UP;
    estop_reason_.clear();
    return true;
  }

  // 请求切入 RL 策略（仅允许在已站稳后切入，防止趴地时直接启策略猛踹）
  bool RequestPolicy(double now_sec) {
    if (mode_ != ControlMode::STAND_UP) {
      return false;
    }
    if (now_sec - stand_start_sec_ < cfg_.stand_duration_sec) {
      return false;
    }
    mode_ = ControlMode::RL_POLICY;
    return true;
  }

  // 主动切回软阻尼（也可用于确认安全后解除 E_STOP 锁定）
  void RequestDamping() {
    mode_ = ControlMode::DAMPING;
    estop_reason_.clear();
  }

  void TriggerEStop(const std::string& reason) {
    if (mode_ != ControlMode::E_STOP) {
      mode_ = ControlMode::E_STOP;
      estop_reason_ = reason;
    }
  }

  // 计算缓启站立阶段当前拍的目标角度与刚度（线性插值 + 限幅）
  float StandProgress(double now_sec) const {
    if (cfg_.stand_duration_sec <= 1e-3f) return 1.0f;
    const double p = (now_sec - stand_start_sec_) / cfg_.stand_duration_sec;
    if (p < 0.0) return 0.0f;
    if (p > 1.0) return 1.0f;
    return static_cast<float>(p);
  }

  const std::array<float, 12>& stand_start_q() const { return stand_start_q_; }

 private:
  SafetyConfig cfg_;
  ControlMode mode_ = ControlMode::DAMPING;
  std::string estop_reason_;
  std::array<float, 12> stand_start_q_{};
  double stand_start_sec_ = 0.0;
};

}  // namespace go2
