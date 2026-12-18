#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

// 对齐 Unitree Go2 底层 rt/lowcmd 中单个电机的 5 元组控制接口
struct MotorCmd {
  double q_des = 0.0;   // 目标关节角度 (rad)
  double dq_des = 0.0;  // 目标关节角速度 (rad/s)
  double kp = 0.0;      // 位置刚度增益 (N*m/rad)
  double kd = 0.0;      // 速度阻尼增益 (N*m*s/rad)
  double tau_ff = 0.0;  // 前馈力矩 (N*m)
};

// 关节实时状态（对应 rt/lowstate 反馈）
struct JointState {
  double q = 0.0;    // 当前角度 (rad)
  double dq = 0.0;   // 当前角速度 (rad/s)
  double tau = 0.0;  // 实际输出力矩 (N*m)
};

// 简化的单关节物理对象（参考 Go2 髋/大腿关节量级）
struct JointPlant {
  double inertia = 0.025;          // 等效转动惯量 J (kg*m^2)
  double viscous_damping = 0.05;   // 机械粘滞阻尼 b (N*m*s/rad)
  double max_torque = 23.7;        // Go2 峰值力矩限幅 (N*m)
  double external_load_tau = 2.0;  // 恒定外部重力/负载扰动力矩 (N*m)
};

struct ExperimentPreset {
  std::string name;
  double kp;
  double kd;
  double tau_ff;
};

struct SimMetrics {
  std::string name;
  double kp = 0.0;
  double kd = 0.0;
  double peak_q = 0.0;
  double overshoot_pct = 0.0;
  double final_error = 0.0;
  double max_abs_tau = 0.0;
  bool hit_torque_limit = false;
};

// 核心控制律：tau = Kp*(qd - q) + Kd*(dqd - dq) + tau_ff，再做力矩安全限幅
double ComputePdTorque(const MotorCmd& cmd, const JointState& state, double max_torque) {
  const double raw_tau =
      cmd.kp * (cmd.q_des - state.q) + cmd.kd * (cmd.dq_des - state.dq) + cmd.tau_ff;
  return std::clamp(raw_tau, -max_torque, max_torque);
}

// 半隐式欧拉积分推进一步单关节动力学：J * ddq = tau - b * dq - tau_load
void StepJointPhysics(const JointPlant& plant, double applied_tau, double dt, JointState& state) {
  const double ddq =
      (applied_tau - plant.viscous_damping * state.dq - plant.external_load_tau) / plant.inertia;
  state.dq += ddq * dt;
  state.q += state.dq * dt;
  state.tau = applied_tau;
}

}  // namespace

int main() {
  const JointPlant plant{};
  constexpr double kDt = 0.002;        // 500 Hz 底层控制周期（对齐 Go2 / unitree_mujoco）
  constexpr int kTotalSteps = 500;     // 仿真总时长 1.0 秒
  constexpr double kTargetQ = 0.8;     // 阶跃目标角度 0.8 rad (~45.8 度)
  constexpr double kTargetDq = 0.0;

  const std::vector<ExperimentPreset> presets = {
      {"soft_kp", 5.0, 0.5, 0.0},        // 刚度太小：软绵且扛不住外载重力
      {"balanced_pd", 25.0, 1.2, 0.0},   // 合理阻尼比：响应快、稳态较好
      {"high_kp_osc", 80.0, 0.3, 0.0},   // 刚度高+阻尼小：剧烈过冲与高频震荡
      {"overdamped", 25.0, 6.0, 0.0},    // 阻尼过大：像泡在糖浆里，响应迟钝
  };

  std::filesystem::path out_dir = "output";
  std::filesystem::create_directories(out_dir);
  std::ofstream csv(out_dir / "pd_curves.csv");
  if (!csv.is_open()) {
    std::cerr << "Failed to open output/pd_curves.csv for writing.\n";
    return 1;
  }
  csv << "preset,t_sec,q_des,q,dq,tau\n";

  std::vector<SimMetrics> summary;
  summary.reserve(presets.size());

  for (const auto& preset : presets) {
    JointState state{};
    MotorCmd cmd{};
    cmd.q_des = kTargetQ;
    cmd.dq_des = kTargetDq;
    cmd.kp = preset.kp;
    cmd.kd = preset.kd;
    cmd.tau_ff = preset.tau_ff;

    SimMetrics m{};
    m.name = preset.name;
    m.kp = preset.kp;
    m.kd = preset.kd;

    for (int step = 0; step <= kTotalSteps; ++step) {
      const double t = step * kDt;
      const double tau = ComputePdTorque(cmd, state, plant.max_torque);

      if (std::abs(tau) >= plant.max_torque - 1e-9) {
        m.hit_torque_limit = true;
      }
      m.max_abs_tau = std::max(m.max_abs_tau, std::abs(tau));
      m.peak_q = std::max(m.peak_q, state.q);

      csv << preset.name << ',' << std::fixed << std::setprecision(4) << t << ',' << cmd.q_des
          << ',' << state.q << ',' << state.dq << ',' << tau << '\n';

      StepJointPhysics(plant, tau, kDt, state);
    }

    m.overshoot_pct = std::max(0.0, (m.peak_q - kTargetQ) / kTargetQ * 100.0);
    m.final_error = kTargetQ - state.q;
    summary.push_back(m);
  }

  std::cout << "=== L1 Single-Joint PD Intuition Experiment (500 Hz, Target q = 0.80 rad, Load = 2.0 Nm) ===\n";
  std::cout << std::left << std::setw(14) << "Preset"
            << std::right << std::setw(8) << "Kp"
            << std::setw(8) << "Kd"
            << std::setw(11) << "Peak q"
            << std::setw(13) << "Overshoot%"
            << std::setw(13) << "FinalErr"
            << std::setw(12) << "Max|tau|"
            << std::setw(12) << "Saturated?" << '\n';
  std::cout << std::string(91, '-') << '\n';

  for (const auto& m : summary) {
    std::cout << std::left << std::setw(14) << m.name
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(8) << m.kp
              << std::setw(8) << m.kd
              << std::setprecision(3)
              << std::setw(11) << m.peak_q
              << std::setprecision(1)
              << std::setw(12) << m.overshoot_pct << '%'
              << std::setprecision(3)
              << std::setw(13) << m.final_error
              << std::setprecision(2)
              << std::setw(12) << m.max_abs_tau
              << std::setw(12) << (m.hit_torque_limit ? "YES" : "NO") << '\n';
  }
  std::cout << "\nCSV saved to: " << std::filesystem::absolute(out_dir / "pd_curves.csv") << '\n';
  return 0;
}
