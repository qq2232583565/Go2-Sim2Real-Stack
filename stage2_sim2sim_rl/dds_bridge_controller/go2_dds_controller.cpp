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
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>

#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "policy_runner.hpp"
#include "safety_fsm.hpp"

namespace {

constexpr const char* kTopicLowCmd = "rt/lowcmd";
constexpr const char* kTopicLowState = "rt/lowstate";
constexpr int64_t kNsPerSec = 1000000000LL;
constexpr int64_t kPeriodNs50Hz = 20000000LL;  // 50 Hz = 20 ms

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

// 对齐宇树 Go2 底层通信协议的 CRC32 校验（真机必校验，仿真保持一致习惯）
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

// 用机身四元数 (w, x, y, z) 将世界系重力方向 (0, 0, -1) 投影到机身坐标系
std::array<float, 3> ComputeProjectedGravity(const std::array<float, 4>& q) {
  const float qw = q[0];
  const float qx = q[1];
  const float qy = q[2];
  const float qz = q[3];
  // R^T * [0, 0, -1]^T
  const float gx = -2.0f * (qx * qz - qw * qy);
  const float gy = -2.0f * (qy * qz + qw * qx);
  const float gz = -(1.0f - 2.0f * (qx * qx + qy * qy));
  return {gx, gy, gz};
}

// RAII 终端非阻塞单键监听（退出时自动恢复原终端设置，避免终端乱码）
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

struct CliArgs {
  int domain_id = 1;
  std::string iface = "lo";
  std::string model_path =
      "../../stage1_inference_core/model_export/models/go2_policy_dummy.onnx";
  go2::SafetyConfig safety{};
  int delay_steps = 0;  // 0=无延迟；设为 1 相当于人为注入 20ms(近似15~20ms) 动作延迟
  bool auto_stand = false;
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
    } else if (arg == "--model") {
      a.model_path = next(arg);
    } else if (arg == "--stand-kp") {
      a.safety.stand_kp = std::stof(next(arg));
    } else if (arg == "--stand-kd") {
      a.safety.stand_kd = std::stof(next(arg));
    } else if (arg == "--policy-kp") {
      a.safety.policy_kp = std::stof(next(arg));
    } else if (arg == "--policy-kd") {
      a.safety.policy_kd = std::stof(next(arg));
    } else if (arg == "--action-scale") {
      a.safety.action_scale = std::stof(next(arg));
    } else if (arg == "--max-tilt-deg") {
      a.safety.max_tilt_rad = std::stof(next(arg)) * 3.14159265f / 180.0f;
    } else if (arg == "--delay-steps") {
      a.delay_steps = std::max(0, std::stoi(next(arg)));
    } else if (arg == "--auto-stand") {
      a.auto_stand = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: go2_dds_controller [--domain 1] [--iface lo] [--model PATH]\n"
                << "  [--stand-kp 45] [--stand-kd 3.0] [--policy-kp 25] [--policy-kd 0.8]\n"
                << "  [--action-scale 0.25] [--max-tilt-deg 49] [--delay-steps 0] [--auto-stand]\n";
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
    cmd.motor_cmd()[i].mode() = 0x01;  // PMSM 伺服使能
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

    // 1. 加载阶段 1 的 C++17 ONNX PolicyRunner
    go2::PolicyRunner policy(args.model_path, /*intra_op_threads=*/1);

    // 2. 初始化 CycloneDDS 通道（默认 domain=1, interface="lo"，与 unitree_mujoco 对齐）
    unitree::robot::ChannelFactory::Instance()->Init(args.domain_id, args.iface);

    unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_> lowcmd_pub(kTopicLowCmd);
    lowcmd_pub.InitChannel();

    std::mutex state_mtx;
    StateSnapshot shared_state{};

    // DDS 回调线程只做快速拷贝，绝不在回调里跑模型推理或阻塞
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

    go2::SafetyFsm fsm(args.safety);
    unitree_go::msg::dds_::LowCmd_ low_cmd{};
    InitLowCmdHeader(low_cmd);

    std::array<float, go2::kObsDim> obs{};
    std::array<float, go2::kActionDim> last_action{};
    std::array<float, go2::kActionDim> current_action{};
    std::deque<std::array<float, go2::kActionDim>> delay_queue;

    float cmd_vx = 0.0f;
    float cmd_vy = 0.0f;
    float cmd_wz = 0.0f;

    std::cout << "=== Go2 CycloneDDS + ONNX 50Hz Controller (Stage 2 v0.2) ===\n";
    std::cout << "DDS Domain/Iface : domain=" << args.domain_id << ", iface=" << args.iface << "\n";
    std::cout << "ONNX Policy      : " << args.model_path << "\n";
    std::cout << "Stand PD         : kp=" << args.safety.stand_kp
              << ", kd=" << args.safety.stand_kd << "\n";
    std::cout << "Policy PD        : kp=" << args.safety.policy_kp
              << ", kd=" << args.safety.policy_kd << ", action_scale=" << args.safety.action_scale
              << ", delay_steps=" << args.delay_steps << "\n";
    std::cout << "Controls (press key anytime):\n"
              << "  [s] 缓启站立 (DAMPING -> STAND_UP)\n"
              << "  [p] 切入 50Hz ONNX 策略 (STAND_UP -> RL_POLICY)\n"
              << "  [d] 安全软阻尼 / 复位急停 (Any -> DAMPING)\n"
              << "  [w/x] 调整前向速度 cmd_vx (+0.2 / -0.2 m/s)\n"
              << "  [q] 安全切阻尼并退出\n\n";

    RawTerminalGuard term_guard;
    const int64_t start_ns = NowMonotonicNs();
    int64_t next_deadline_ns = start_ns + kPeriodNs50Hz;
    int tick = 0;
    bool auto_stood = false;

    while (!g_stop_requested.load()) {
      const timespec ts = NsToTimespec(next_deadline_ns);
      while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
        if (g_stop_requested.load()) break;
      }
      if (g_stop_requested.load()) break;

      const int64_t now_ns = NowMonotonicNs();
      const double now_sec = static_cast<double>(now_ns - start_ns) / 1e9;

      // 1. 拍快照（极短持锁）
      StateSnapshot st{};
      {
        std::lock_guard<std::mutex> lock(state_mtx);
        st = shared_state;
      }
      const int64_t rx_age_ms = st.received ? (now_ns - st.rx_time_ns) / 1000000LL : 99999;

      // 2. 处理键盘交互指令
      char key = 0;
      while (term_guard.PollChar(key)) {
        if (key == 'q' || key == 'Q') {
          g_stop_requested.store(true);
        } else if (key == 'd' || key == 'D') {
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
            std::cout << "\n[CMD] Transition STAND_UP -> RL_POLICY (50Hz ONNX active).\n";
          } else {
            std::cout << "\n[WARN] 请先按 [s] 完成 2.0s 缓启站立，再按 [p] 切入策略。\n";
          }
        } else if (key == 'w' || key == 'W') {
          cmd_vx = std::min(1.5f, cmd_vx + 0.2f);
        } else if (key == 'x' || key == 'X') {
          cmd_vx = std::max(-1.0f, cmd_vx - 0.2f);
        }
      }

      if (args.auto_stand && !auto_stood && st.received && rx_age_ms < 100) {
        if (fsm.RequestStandUp(st.q, now_sec)) {
          auto_stood = true;
          std::cout << "\n[AUTO] Received rt/lowstate -> starting STAND_UP.\n";
        }
      }

      // 3. 安全状态机体检（倾角超限 / DDS 断流）
      const go2::ControlMode prev_mode = fsm.mode();
      fsm.CheckSafety(st.rpy[0], st.rpy[1], rx_age_ms, st.received);
      if (fsm.mode() == go2::ControlMode::E_STOP && prev_mode != go2::ControlMode::E_STOP) {
        std::cout << "\n[E-STOP TRIGGERED] " << fsm.estop_reason()
                  << " -> forced DAMPING! Press [d] to re-arm.\n";
      }

      // 4. 按当前状态机模式计算 12 关节 MotorCmd
      double infer_us = 0.0;
      switch (fsm.mode()) {
        case go2::ControlMode::DAMPING:
        case go2::ControlMode::E_STOP:
          FillDampingCmd(low_cmd, args.safety.damping_kd);
          break;

        case go2::ControlMode::STAND_UP: {
          const float p = fsm.StandProgress(now_sec);
          const auto& q0 = fsm.stand_start_q();
          const float kp = 20.0f + p * (args.safety.stand_kp - 20.0f);
          for (int i = 0; i < 12; ++i) {
            low_cmd.motor_cmd()[i].q() = (1.0f - p) * q0[i] + p * go2::kDefaultStandPos[i];
            low_cmd.motor_cmd()[i].dq() = 0.0f;
            low_cmd.motor_cmd()[i].kp() = kp;
            low_cmd.motor_cmd()[i].kd() = args.safety.stand_kd;
            low_cmd.motor_cmd()[i].tau() = 0.0f;
          }
          break;
        }

        case go2::ControlMode::RL_POLICY: {
          // 组装 45 维观测: ang_vel(3) + proj_grav(3) + cmd(3) + dof_pos_err(12) + dof_vel(12) + last_act(12)
          const auto proj_g = ComputeProjectedGravity(st.quat);
          obs[0] = st.gyro[0] * 0.25f;
          obs[1] = st.gyro[1] * 0.25f;
          obs[2] = st.gyro[2] * 0.25f;
          obs[3] = proj_g[0];
          obs[4] = proj_g[1];
          obs[5] = proj_g[2];
          obs[6] = cmd_vx * 2.0f;
          obs[7] = cmd_vy * 2.0f;
          obs[8] = cmd_wz * 0.25f;
          for (int i = 0; i < 12; ++i) {
            obs[9 + i] = (st.q[i] - go2::kDefaultStandPos[i]) * 1.0f;
            obs[21 + i] = st.dq[i] * 0.05f;
            obs[33 + i] = last_action[i];
          }

          const int64_t t0 = NowMonotonicNs();
          policy.Infer(obs, current_action);
          infer_us = static_cast<double>(NowMonotonicNs() - t0) / 1000.0;

          // 可选人为注入通信/执行延迟（为阶段 2 15~20ms 抗扰压测预留）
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

          for (int i = 0; i < 12; ++i) {
            const float clipped = std::clamp(applied_action[i], -10.0f, 10.0f);
            low_cmd.motor_cmd()[i].q() =
                go2::kDefaultStandPos[i] + args.safety.action_scale * clipped;
            low_cmd.motor_cmd()[i].dq() = 0.0f;
            low_cmd.motor_cmd()[i].kp() = args.safety.policy_kp;
            low_cmd.motor_cmd()[i].kd() = args.safety.policy_kd;
            low_cmd.motor_cmd()[i].tau() = 0.0f;
          }
          break;
        }
      }

      // 5. 计算 CRC32 并通过 CycloneDDS 发布 rt/lowcmd
      low_cmd.crc() =
          Crc32Core(reinterpret_cast<const uint32_t*>(&low_cmd),
                    (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);
      lowcmd_pub.Write(low_cmd);

      // 6. 2 Hz 刷新一行简洁遥测
      if (++tick % 25 == 0) {
        std::cout << "\r[" << std::left << std::setw(9) << go2::ModeToString(fsm.mode()) << "] "
                  << "rx=" << (st.received ? (std::to_string(rx_age_ms) + "ms") : "WAIT") << " | "
                  << std::fixed << std::setprecision(1)
                  << "roll=" << std::setw(5) << (st.rpy[0] * 57.2958f) << "deg "
                  << "pitch=" << std::setw(5) << (st.rpy[1] * 57.2958f) << "deg | "
                  << "infer=" << std::setw(5) << infer_us << "us | "
                  << "vx=" << std::setprecision(2) << cmd_vx << "   " << std::flush;
      }

      next_deadline_ns += kPeriodNs50Hz;
      // 若曾严重超时，对齐到最新时间，避免连追多拍
      if (next_deadline_ns < now_ns - kPeriodNs50Hz) {
        next_deadline_ns = now_ns + kPeriodNs50Hz;
      }
    }

    // 退出前确保发出一帧软阻尼保护指令
    FillDampingCmd(low_cmd, args.safety.damping_kd);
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
