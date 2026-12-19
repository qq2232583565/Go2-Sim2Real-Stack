#include <signal.h>
#include <sys/select.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "policy_config.hpp"
#include "policy_runner.hpp"
#include "safety_fsm.hpp"

namespace {

constexpr const char* kTopicLowCmd = "rt/lowcmd";
constexpr const char* kTopicLowState = "rt/lowstate";
constexpr int64_t kNsPerSec = 1000000000LL;
constexpr int64_t kPeriodNs50Hz = 20000000LL;  // 50 Hz = 20 ms
constexpr float kRad2Deg = 57.2957795f;

std::atomic<bool> g_stop_requested{false};

void HandleSigInt(int) { g_stop_requested.store(true); }

int64_t NowMonotonicNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * kNsPerSec + ts.tv_nsec;
}

timespec NsToTimespec(int64_t ns) {
  timespec ts{};
  ts.tv_sec = ns / kNsPerSec;
  ts.tv_nsec = ns % kNsPerSec;
  return ts;
}

uint32_t Crc32Core(const uint32_t* ptr, uint32_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  constexpr uint32_t kPoly = 0x04c11db7u;
  for (uint32_t i = 0; i < len; ++i) {
    uint32_t xbit = 1u << 31;
    uint32_t data = ptr[i];
    for (uint32_t bits = 0; bits < 32; ++bits) {
      if (crc & 0x80000000u) {
        crc = (crc << 1) ^ kPoly;
      } else {
        crc <<= 1;
      }
      if (data & xbit) {
        crc ^= kPoly;
      }
      xbit >>= 1;
    }
  }
  return crc;
}

std::array<float, 3> ComputeProjectedGravity(const std::array<float, 4>& q) {
  const float qw = q[0];
  const float qx = q[1];
  const float qy = q[2];
  const float qz = q[3];
  const float gx = -2.0f * (qx * qz - qw * qy);
  const float gy = -2.0f * (qy * qz + qw * qx);
  const float gz = -(1.0f - 2.0f * (qx * qx + qy * qy));
  return {gx, gy, gz};
}

class RawTerminalGuard {
 public:
  RawTerminalGuard() {
    if (isatty(STDIN_FILENO)) {
      tcgetattr(STDIN_FILENO, &orig_);
      termios raw = orig_;
      raw.c_lflag &= ~(ICANON | ECHO);
      raw.c_cc[VMIN] = 0;
      raw.c_cc[VTIME] = 0;
      tcsetattr(STDIN_FILENO, TCSANOW, &raw);
      active_ = true;
    }
  }
  ~RawTerminalGuard() {
    if (active_) {
      tcsetattr(STDIN_FILENO, TCSANOW, &orig_);
    }
  }
  bool PollChar(char& out) const {
    if (!active_) return false;
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(STDIN_FILENO, &fds);
    timeval tv{0, 0};
    if (select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv) > 0) {
      return read(STDIN_FILENO, &out, 1) == 1;
    }
    return false;
  }

 private:
  termios orig_{};
  bool active_ = false;
};

struct StateSnapshot {
  bool received = false;
  int64_t rx_time_ns = 0;
  std::array<float, 4> quat{1.0f, 0.0f, 0.0f, 0.0f};
  std::array<float, 3> gyro{0.0f, 0.0f, 0.0f};
  std::array<float, 3> rpy{0.0f, 0.0f, 0.0f};
  std::array<float, 12> q{};
  std::array<float, 12> dq{};
};

// Sim2Sim 抗扰压测自动指标统计（记录 RL_POLICY 运行期间的关键 KPI）
struct PolicyStressMetrics {
  int policy_ticks = 0;
  double max_abs_roll_deg = 0.0;
  double max_abs_pitch_deg = 0.0;
  double max_abs_action = 0.0;
  bool ended_by_estop = false;
  std::string estop_reason;
  std::vector<double> infer_us_samples;

  void Reset() {
    policy_ticks = 0;
    max_abs_roll_deg = 0.0;
    max_abs_pitch_deg = 0.0;
    max_abs_action = 0.0;
    ended_by_estop = false;
    estop_reason.clear();
    infer_us_samples.clear();
  }

  void PrintSummary(const std::string& cfg_name, int delay_steps) const {
    if (policy_ticks == 0) return;
    std::vector<double> sorted = infer_us_samples;
    std::sort(sorted.begin(), sorted.end());
    auto pct = [&](double p) -> double {
      if (sorted.empty()) return 0.0;
      const std::size_t idx =
          std::min(sorted.size() - 1, static_cast<std::size_t>(p * (sorted.size() - 1)));
      return sorted[idx];
    };
    const double survival_sec = static_cast<double>(policy_ticks) * 0.02;
    std::cout << "\n================ Sim2Sim Policy Run Summary ================\n"
              << "Config         : " << cfg_name << " (delay_steps=" << delay_steps << " -> ~"
              << (delay_steps * 20) << " ms)\n"
              << std::fixed << std::setprecision(2)
              << "Survival Time  : " << survival_sec << " s (" << policy_ticks << " ticks @ 50Hz)\n"
              << "Max |Roll|     : " << max_abs_roll_deg << " deg\n"
              << "Max |Pitch|    : " << max_abs_pitch_deg << " deg\n"
              << "Max |Action|   : " << max_abs_action << "\n"
              << "Infer P50/P99  : " << pct(0.50) << " us / " << pct(0.99) << " us\n"
              << "Ended by E-STOP: " << (ended_by_estop ? ("YES (" + estop_reason + ")") : "NO")
              << "\n============================================================\n";
  }
};

struct CliArgs {
  int domain_id = 1;
  std::string iface = "lo";
  std::string config_path;
  std::string model_override;
  std::string log_csv_path;
  int delay_steps = 0;
  float init_vx = 0.0f;
  bool auto_stand = false;
  bool auto_policy = false;

  // 允许 CLI 覆盖 YAML 关键增益，方便现场调参看震荡
  bool has_stand_kp = false;
  float stand_kp = 45.0f;
  bool has_stand_kd = false;
  float stand_kd = 3.0f;
  bool has_policy_kp = false;
  float policy_kp = 25.0f;
  bool has_policy_kd = false;
  float policy_kd = 0.5f;
  bool has_action_scale = false;
  float action_scale = 0.25f;
  bool has_max_tilt = false;
  float max_tilt_deg = 49.0f;
};

CliArgs ParseArgs(int argc, char** argv) {
  CliArgs a{};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&](const std::string& flag) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
      return argv[++i];
    };
    if (arg == "--domain") {
      a.domain_id = std::stoi(next(arg));
    } else if (arg == "--iface") {
      a.iface = next(arg);
    } else if (arg == "--config") {
      a.config_path = next(arg);
    } else if (arg == "--model") {
      a.model_override = next(arg);
    } else if (arg == "--log-csv") {
      a.log_csv_path = next(arg);
    } else if (arg == "--stand-kp") {
      a.has_stand_kp = true;
      a.stand_kp = std::stof(next(arg));
    } else if (arg == "--stand-kd") {
      a.has_stand_kd = true;
      a.stand_kd = std::stof(next(arg));
    } else if (arg == "--policy-kp") {
      a.has_policy_kp = true;
      a.policy_kp = std::stof(next(arg));
    } else if (arg == "--policy-kd") {
      a.has_policy_kd = true;
      a.policy_kd = std::stof(next(arg));
    } else if (arg == "--action-scale") {
      a.has_action_scale = true;
      a.action_scale = std::stof(next(arg));
    } else if (arg == "--max-tilt-deg") {
      a.has_max_tilt = true;
      a.max_tilt_deg = std::stof(next(arg));
    } else if (arg == "--delay-steps") {
      a.delay_steps = std::max(0, std::stoi(next(arg)));
    } else if (arg == "--cmd-vx") {
      a.init_vx = std::stof(next(arg));
    } else if (arg == "--auto-stand") {
      a.auto_stand = true;
    } else if (arg == "--auto-policy") {
      a.auto_stand = true;
      a.auto_policy = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: go2_dds_controller [--config YAML] [--model ONNX] [--domain 1] [--iface lo]\n"
                << "  [--stand-kp 45] [--stand-kd 3.0] [--policy-kp 25] [--policy-kd 0.5]\n"
                << "  [--action-scale 0.25] [--max-tilt-deg 49] [--delay-steps 0] [--cmd-vx 0.5]\n"
                << "  [--auto-stand] [--auto-policy] [--log-csv PATH]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + arg);
    }
  }
  return a;
}

void InitLowCmdHeader(unitree_go::msg::dds_::LowCmd_& cmd) {
  cmd.head()[0] = 0xFE;
  cmd.head()[1] = 0xEF;
  cmd.level_flag() = 0xFF;
  cmd.gpio() = 0;
  for (int i = 0; i < 20; ++i) {
    cmd.motor_cmd()[i].mode() = 0x01;
    cmd.motor_cmd()[i].q() = 0.0f;
    cmd.motor_cmd()[i].dq() = 0.0f;
    cmd.motor_cmd()[i].kp() = 0.0f;
    cmd.motor_cmd()[i].kd() = 0.0f;
    cmd.motor_cmd()[i].tau() = 0.0f;
  }
}

void FillDampingCmd(unitree_go::msg::dds_::LowCmd_& cmd, float damping_kd) {
  for (int i = 0; i < 12; ++i) {
    cmd.motor_cmd()[i].q() = 0.0f;
    cmd.motor_cmd()[i].dq() = 0.0f;
    cmd.motor_cmd()[i].kp() = 0.0f;
    cmd.motor_cmd()[i].kd() = damping_kd;
    cmd.motor_cmd()[i].tau() = 0.0f;
  }
}

}  // namespace

int main(int argc, char** argv) {
  signal(SIGINT, HandleSigInt);
  try {
    const CliArgs args = ParseArgs(argc, argv);

    // 1. 加载 YAML 部署契约（或使用默认配置）并应用 CLI 覆盖
    go2::SafetyConfig safety{};
    go2::PolicyDeployConfig deploy_cfg{};
    if (!args.config_path.empty()) {
      deploy_cfg = go2::LoadDeployYaml(args.config_path, safety);
    }
    if (!args.model_override.empty()) deploy_cfg.model_path = args.model_override;
    if (args.has_stand_kp) safety.stand_kp = args.stand_kp;
    if (args.has_stand_kd) safety.stand_kd = args.stand_kd;
    if (args.has_policy_kp) safety.policy_kp = args.policy_kp;
    if (args.has_policy_kd) safety.policy_kd = args.policy_kd;
    if (args.has_action_scale) safety.action_scale = args.action_scale;
    if (args.has_max_tilt) safety.max_tilt_rad = args.max_tilt_deg / kRad2Deg;

    // 2. 加载阶段 1 的 C++17 ONNX PolicyRunner
    go2::PolicyRunner policy(deploy_cfg.model_path, /*intra_op_threads=*/1);

    // 3. 可选打开 Sim2Sim 压测遥测 CSV
    std::ofstream csv_log;
    if (!args.log_csv_path.empty()) {
      const std::filesystem::path p(args.log_csv_path);
      if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
      }
      csv_log.open(p);
      if (!csv_log.is_open()) {
        throw std::runtime_error("Failed to open --log-csv: " + args.log_csv_path);
      }
      csv_log << "t_sec,mode,rx_age_ms,roll_deg,pitch_deg,cmd_vx,cmd_vy,cmd_wz,infer_us\n";
    }

    // 4. 初始化 CycloneDDS 通道
    unitree::robot::ChannelFactory::Instance()->Init(args.domain_id, args.iface);

    unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_> lowcmd_pub(kTopicLowCmd);
    lowcmd_pub.InitChannel();

    std::mutex state_mtx;
    StateSnapshot shared_state{};

    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_> lowstate_sub(kTopicLowState);
    lowstate_sub.InitChannel(
        [&](const void* msg_ptr) {
          const auto& msg = *static_cast<const unitree_go::msg::dds_::LowState_*>(msg_ptr);
          std::lock_guard<std::mutex> lock(state_mtx);
          shared_state.received = true;
          shared_state.rx_time_ns = NowMonotonicNs();
          shared_state.quat = msg.imu_state().quaternion();
          shared_state.gyro = msg.imu_state().gyroscope();
          shared_state.rpy = msg.imu_state().rpy();
          for (int i = 0; i < 12; ++i) {
            shared_state.q[i] = msg.motor_state()[i].q();
            shared_state.dq[i] = msg.motor_state()[i].dq();
          }
        },
        1);

    go2::SafetyFsm fsm(safety);
    unitree_go::msg::dds_::LowCmd_ low_cmd{};
    InitLowCmdHeader(low_cmd);

    std::array<float, go2::kObsDim> obs{};
    std::array<float, go2::kActionDim> last_action{};
    std::array<float, go2::kActionDim> current_action{};
    std::deque<std::array<float, go2::kActionDim>> delay_queue;
    PolicyStressMetrics metrics{};

    float cmd_vx = args.init_vx;
    float cmd_vy = 0.0f;
    float cmd_wz = 0.0f;

    std::cout << "=== Go2 CycloneDDS + ONNX 50Hz Controller (Stage 2 v0.2) ===\n";
    std::cout << "Deploy Config    : " << deploy_cfg.name
              << (args.config_path.empty() ? " (built-in default)" : (" [" + args.config_path + "]"))
              << "\n";
    std::cout << "DDS Domain/Iface : domain=" << args.domain_id << ", iface=" << args.iface << "\n";
    std::cout << "ONNX Policy      : " << deploy_cfg.model_path << "\n";
    std::cout << "Joint Map P->SDK : [";
    for (int i = 0; i < 12; ++i) {
      std::cout << deploy_cfg.joint_ids_map[i] << (i < 11 ? "," : "]\n");
    }
    std::cout << "Stand PD         : kp=" << safety.stand_kp << ", kd=" << safety.stand_kd << "\n";
    std::cout << "Policy PD        : kp=" << safety.policy_kp << ", kd=" << safety.policy_kd
              << ", action_scale=" << safety.action_scale
              << ", delay_steps=" << args.delay_steps << "\n";
    std::cout << "Controls (press key anytime):\n"
              << "  [s] 缓启站立 (DAMPING -> STAND_UP)\n"
              << "  [p] 切入 50Hz ONNX 策略 (STAND_UP -> RL_POLICY)\n"
              << "  [d] 安全软阻尼 / 复位急停 (Any -> DAMPING)\n"
              << "  [w/x] 调整前向速度 cmd_vx (+0.2 / -0.2 m/s), [a/e] 偏航 wz (+0.3 / -0.3)\n"
              << "  [q] 安全切阻尼并打印压测汇总后退出\n\n";

    RawTerminalGuard term_guard;
    const int64_t start_ns = NowMonotonicNs();
    int64_t next_deadline_ns = start_ns + kPeriodNs50Hz;
    int tick = 0;
    bool auto_stood = false;
    bool auto_policied = false;

    while (!g_stop_requested.load()) {
      const timespec ts = NsToTimespec(next_deadline_ns);
      while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
        if (g_stop_requested.load()) break;
      }
      if (g_stop_requested.load()) break;

      const int64_t now_ns = NowMonotonicNs();
      const double now_sec = static_cast<double>(now_ns - start_ns) / 1e9;

      StateSnapshot st{};
      {
        std::lock_guard<std::mutex> lock(state_mtx);
        st = shared_state;
      }
      const int64_t rx_age_ms = st.received ? (now_ns - st.rx_time_ns) / 1000000LL : 99999;

      char key = 0;
      while (term_guard.PollChar(key)) {
        if (key == 'q' || key == 'Q') {
          g_stop_requested.store(true);
        } else if (key == 'd' || key == 'D') {
          if (fsm.mode() == go2::ControlMode::RL_POLICY) {
            metrics.PrintSummary(deploy_cfg.name, args.delay_steps);
          }
          fsm.RequestDamping();
          delay_queue.clear();
          last_action.fill(0.0f);
          std::cout << "\n[CMD] Switched to DAMPING.\n";
        } else if (key == 's' || key == 'S') {
          if (!st.received) {
            std::cout << "\n[WARN] 尚未收到 unitree_mujoco 的 rt/lowstate，请先启动仿真器！\n";
          } else if (fsm.RequestStandUp(st.q, now_sec)) {
            std::cout << "\n[CMD] Transition DAMPING -> STAND_UP (2.0s smooth ramp).\n";
          }
        } else if (key == 'p' || key == 'P') {
          if (fsm.RequestPolicy(now_sec)) {
            last_action.fill(0.0f);
            delay_queue.clear();
            metrics.Reset();
            std::cout << "\n[CMD] Transition STAND_UP -> RL_POLICY (50Hz ONNX active).\n";
          } else {
            std::cout << "\n[WARN] 请先按 [s] 完成 2.0s 缓启站立，再按 [p] 切入策略。\n";
          }
        } else if (key == 'w' || key == 'W') {
          cmd_vx = std::min(1.5f, cmd_vx + 0.2f);
        } else if (key == 'x' || key == 'X') {
          cmd_vx = std::max(-1.0f, cmd_vx - 0.2f);
        } else if (key == 'a' || key == 'A') {
          cmd_wz = std::min(1.5f, cmd_wz + 0.3f);
        } else if (key == 'e' || key == 'E') {
          cmd_wz = std::max(-1.5f, cmd_wz - 0.3f);
        }
      }

      if (args.auto_stand && !auto_stood && st.received && rx_age_ms < 100) {
        if (fsm.RequestStandUp(st.q, now_sec)) {
          auto_stood = true;
          std::cout << "\n[AUTO] Received rt/lowstate -> starting STAND_UP.\n";
        }
      }
      if (args.auto_policy && auto_stood && !auto_policied &&
          fsm.mode() == go2::ControlMode::STAND_UP && fsm.StandProgress(now_sec) >= 1.0f) {
        if (fsm.RequestPolicy(now_sec)) {
          auto_policied = true;
          last_action.fill(0.0f);
          delay_queue.clear();
          metrics.Reset();
          std::cout << "\n[AUTO] Stand-up complete -> entering RL_POLICY.\n";
        }
      }

      const go2::ControlMode prev_mode = fsm.mode();
      fsm.CheckSafety(st.rpy[0], st.rpy[1], rx_age_ms, st.received);
      if (fsm.mode() == go2::ControlMode::E_STOP && prev_mode != go2::ControlMode::E_STOP) {
        std::cout << "\n[E-STOP TRIGGERED] " << fsm.estop_reason()
                  << " -> forced DAMPING! Press [d] to re-arm.\n";
        if (prev_mode == go2::ControlMode::RL_POLICY) {
          metrics.ended_by_estop = true;
          metrics.estop_reason = fsm.estop_reason();
          metrics.PrintSummary(deploy_cfg.name, args.delay_steps);
        }
      }

      double infer_us = 0.0;
      const double roll_deg = static_cast<double>(st.rpy[0]) * kRad2Deg;
      const double pitch_deg = static_cast<double>(st.rpy[1]) * kRad2Deg;

      switch (fsm.mode()) {
        case go2::ControlMode::DAMPING:
        case go2::ControlMode::E_STOP:
          FillDampingCmd(low_cmd, safety.damping_kd);
          break;

        case go2::ControlMode::STAND_UP: {
          const float p = fsm.StandProgress(now_sec);
          const auto& q0 = fsm.stand_start_q();
          const float kp = 20.0f + p * (safety.stand_kp - 20.0f);
          for (int i = 0; i < 12; ++i) {
            low_cmd.motor_cmd()[i].q() =
                (1.0f - p) * q0[i] + p * deploy_cfg.default_joint_pos_sdk[i];
            low_cmd.motor_cmd()[i].dq() = 0.0f;
            low_cmd.motor_cmd()[i].kp() = kp;
            low_cmd.motor_cmd()[i].kd() = safety.stand_kd;
            low_cmd.motor_cmd()[i].tau() = 0.0f;
          }
          break;
        }

        case go2::ControlMode::RL_POLICY: {
          // 1. 按部署 YAML 缩放系数 + 关节重映射表组装 45 维观测（策略顺序）
          const auto proj_g = ComputeProjectedGravity(st.quat);
          obs[0] = st.gyro[0] * deploy_cfg.ang_vel_scale;
          obs[1] = st.gyro[1] * deploy_cfg.ang_vel_scale;
          obs[2] = st.gyro[2] * deploy_cfg.ang_vel_scale;
          obs[3] = proj_g[0];
          obs[4] = proj_g[1];
          obs[5] = proj_g[2];
          obs[6] = cmd_vx * deploy_cfg.cmd_scale[0];
          obs[7] = cmd_vy * deploy_cfg.cmd_scale[1];
          obs[8] = cmd_wz * deploy_cfg.cmd_scale[2];
          for (int p_idx = 0; p_idx < 12; ++p_idx) {
            const int sdk_idx = deploy_cfg.joint_ids_map[p_idx];
            obs[9 + p_idx] =
                (st.q[sdk_idx] - deploy_cfg.default_joint_pos_sdk[sdk_idx]) *
                deploy_cfg.dof_pos_scale;
            obs[21 + p_idx] = st.dq[sdk_idx] * deploy_cfg.dof_vel_scale;
            obs[33 + p_idx] = last_action[p_idx];
          }

          // 2. 50Hz ONNX 推理
          const int64_t t0 = NowMonotonicNs();
          policy.Infer(obs, current_action);
          infer_us = static_cast<double>(NowMonotonicNs() - t0) / 1000.0;

          // 3. 可选动作延迟注入（模拟 20ms * delay_steps 通信/执行延迟）
          std::array<float, 12> applied_action = current_action;
          if (args.delay_steps > 0) {
            delay_queue.push_back(current_action);
            if (static_cast<int>(delay_queue.size()) > args.delay_steps) {
              applied_action = delay_queue.front();
              delay_queue.pop_front();
            } else {
              applied_action.fill(0.0f);
            }
          }
          last_action = current_action;

          // 4. 按重映射表反向写回 SDK2 的 12 个电机槽位
          for (int p_idx = 0; p_idx < 12; ++p_idx) {
            const int sdk_idx = deploy_cfg.joint_ids_map[p_idx];
            const float clipped =
                std::clamp(applied_action[p_idx], -deploy_cfg.action_clip, deploy_cfg.action_clip);
            metrics.max_abs_action =
                std::max(metrics.max_abs_action, static_cast<double>(std::abs(clipped)));
            low_cmd.motor_cmd()[sdk_idx].q() =
                deploy_cfg.default_joint_pos_sdk[sdk_idx] + safety.action_scale * clipped;
            low_cmd.motor_cmd()[sdk_idx].dq() = 0.0f;
            low_cmd.motor_cmd()[sdk_idx].kp() = safety.policy_kp;
            low_cmd.motor_cmd()[sdk_idx].kd() = safety.policy_kd;
            low_cmd.motor_cmd()[sdk_idx].tau() = 0.0f;
          }

          // 5. 累加 Sim2Sim 压测指标
          metrics.policy_ticks++;
          metrics.max_abs_roll_deg = std::max(metrics.max_abs_roll_deg, std::abs(roll_deg));
          metrics.max_abs_pitch_deg = std::max(metrics.max_abs_pitch_deg, std::abs(pitch_deg));
          metrics.infer_us_samples.push_back(infer_us);
          break;
        }
      }

      low_cmd.crc() = Crc32Core(reinterpret_cast<const uint32_t*>(&low_cmd),
                                (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);
      lowcmd_pub.Write(low_cmd);

      if (csv_log.is_open()) {
        csv_log << std::fixed << std::setprecision(4) << now_sec << ','
                << go2::ModeToString(fsm.mode()) << ',' << rx_age_ms << ',' << roll_deg << ','
                << pitch_deg << ',' << cmd_vx << ',' << cmd_vy << ',' << cmd_wz << ',' << infer_us
                << '\n';
      }

      if (++tick % 25 == 0) {
        std::cout << "\r[" << std::left << std::setw(9) << go2::ModeToString(fsm.mode()) << "] "
                  << "rx=" << (st.received ? (std::to_string(rx_age_ms) + "ms") : "WAIT") << " | "
                  << std::fixed << std::setprecision(1)
                  << "roll=" << std::setw(5) << roll_deg << "deg "
                  << "pitch=" << std::setw(5) << pitch_deg << "deg | "
                  << "infer=" << std::setw(5) << infer_us << "us | "
                  << "vx=" << std::setprecision(2) << cmd_vx << " wz=" << cmd_wz << "   "
                  << std::flush;
      }

      next_deadline_ns += kPeriodNs50Hz;
      if (next_deadline_ns < now_ns - kPeriodNs50Hz) {
        next_deadline_ns = now_ns + kPeriodNs50Hz;
      }
    }

    if (fsm.mode() == go2::ControlMode::RL_POLICY) {
      metrics.PrintSummary(deploy_cfg.name, args.delay_steps);
    }

    FillDampingCmd(low_cmd, safety.damping_kd);
    low_cmd.crc() = Crc32Core(reinterpret_cast<const uint32_t*>(&low_cmd),
                              (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);
    lowcmd_pub.Write(low_cmd);
    std::cout << "\n[EXIT] Sent final DAMPING command and exited safely.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "\n[ERROR] " << e.what() << "\n";
    return 1;
  }
}
