#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "policy_runner.hpp"

namespace {

constexpr int64_t kNsPerSec = 1000000000LL;
constexpr int64_t kPeriodNs50Hz = 20000000LL;  // 20 ms = 50 Hz

int64_t NowMonotonicNs() {
  timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    throw std::runtime_error("clock_gettime(CLOCK_MONOTONIC) failed");
  }
  return static_cast<int64_t>(ts.tv_sec) * kNsPerSec + ts.tv_nsec;
}

timespec NsToTimespec(int64_t ns) {
  timespec ts{};
  ts.tv_sec = ns / kNsPerSec;
  ts.tv_nsec = ns % kNsPerSec;
  return ts;
}

void PinCurrentThreadToCore(int core_id) {
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(core_id, &cpuset);
  const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
  if (rc != 0) {
    throw std::runtime_error("pthread_setaffinity_np failed with error code " +
                             std::to_string(rc));
  }
}

template <std::size_t N>
std::array<float, N> LoadFloatArray(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open vector file: " + path);
  }
  std::array<float, N> arr{};
  for (std::size_t i = 0; i < N; ++i) {
    if (!(ifs >> arr[i])) {
      throw std::runtime_error("Not enough float values in: " + path);
    }
  }
  return arr;
}

struct LatencyStats {
  double p50_us = 0.0;
  double p95_us = 0.0;
  double p99_us = 0.0;
  double max_us = 0.0;
};

LatencyStats ComputeStats(std::vector<double> samples_us) {
  if (samples_us.empty()) return {};
  std::sort(samples_us.begin(), samples_us.end());
  auto pct = [&](double p) -> double {
    const std::size_t idx =
        std::min(samples_us.size() - 1, static_cast<std::size_t>(p * (samples_us.size() - 1)));
    return samples_us[idx];
  };
  return {pct(0.50), pct(0.95), pct(0.99), samples_us.back()};
}

void PrintStats(const std::string& label, const LatencyStats& s) {
  std::cout << std::left << std::setw(28) << label << std::fixed << std::setprecision(2)
            << "P50=" << std::setw(7) << s.p50_us << " us | "
            << "P95=" << std::setw(7) << s.p95_us << " us | "
            << "P99=" << std::setw(7) << s.p99_us << " us | "
            << "Max=" << std::setw(8) << s.max_us << " us\n";
}

struct CliConfig {
  std::string model_path = "../model_export/models/go2_policy_dummy.onnx";
  std::string golden_obs_path = "../model_export/models/golden_obs.txt";
  std::string golden_act_path = "../model_export/models/golden_action.txt";
  int rt_steps = 250;       // 250 拍 @ 50Hz = 5.0 秒实时定频压测
  int micro_iters = 2000;   // 2000 帧连续纯推理耗时压测（与 Python ORT 同口径）
  int threads = 1;
  int pin_core = -1;        // < 0 表示不绑核
  double err_tol = 1e-5;
};

CliConfig ParseArgs(int argc, char** argv) {
  CliConfig cfg{};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&](const std::string& flag) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
      return argv[++i];
    };
    if (arg == "--model") {
      cfg.model_path = next_val(arg);
    } else if (arg == "--golden-obs") {
      cfg.golden_obs_path = next_val(arg);
    } else if (arg == "--golden-action") {
      cfg.golden_act_path = next_val(arg);
    } else if (arg == "--steps") {
      cfg.rt_steps = std::stoi(next_val(arg));
    } else if (arg == "--micro-iters") {
      cfg.micro_iters = std::stoi(next_val(arg));
    } else if (arg == "--threads") {
      cfg.threads = std::stoi(next_val(arg));
    } else if (arg == "--pin-core") {
      cfg.pin_core = std::stoi(next_val(arg));
    } else if (arg == "--tol") {
      cfg.err_tol = std::stod(next_val(arg));
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: rt_policy_bench [--model PATH] [--golden-obs PATH] "
                   "[--golden-action PATH] [--steps N] [--micro-iters N] "
                   "[--threads N] [--pin-core CORE_ID] [--tol FLOAT]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  return cfg;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const CliConfig cfg = ParseArgs(argc, argv);

    if (cfg.pin_core >= 0) {
      PinCurrentThreadToCore(cfg.pin_core);
    }

    go2::PolicyRunner runner(cfg.model_path, cfg.threads);
    const auto golden_obs = LoadFloatArray<go2::kObsDim>(cfg.golden_obs_path);
    const auto golden_act = LoadFloatArray<go2::kActionDim>(cfg.golden_act_path);

    // 1. 跨语言黄金样本精度校验（C++ ORT 输出 vs Python 参考输出）
    std::array<float, go2::kActionDim> cpp_act{};
    runner.Infer(golden_obs, cpp_act);

    double max_abs_err = 0.0;
    for (int i = 0; i < go2::kActionDim; ++i) {
      max_abs_err = std::max(max_abs_err, static_cast<double>(std::abs(cpp_act[i] - golden_act[i])));
    }

    // 2. 预热 + 连续纯计算推理微基准（直接与 Python ORT 2000 帧对比）
    for (int i = 0; i < 100; ++i) {
      runner.Infer(golden_obs, cpp_act);
    }
    std::vector<double> micro_infer_us;
    micro_infer_us.reserve(cfg.micro_iters);
    for (int i = 0; i < cfg.micro_iters; ++i) {
      const int64_t t0 = NowMonotonicNs();
      runner.Infer(golden_obs, cpp_act);
      const int64_t t1 = NowMonotonicNs();
      micro_infer_us.push_back(static_cast<double>(t1 - t0) / 1000.0);
    }

    // 3. 50Hz 绝对定时循环压测（CLOCK_MONOTONIC + TIMER_ABSTIME，消除累计时间漂移）
    std::vector<double> rt_infer_us;
    std::vector<double> wakeup_jitter_us;
    rt_infer_us.reserve(cfg.rt_steps);
    wakeup_jitter_us.reserve(cfg.rt_steps);

    int64_t next_deadline_ns = NowMonotonicNs() + kPeriodNs50Hz;
    int overrun_count = 0;

    for (int step = 0; step < cfg.rt_steps; ++step) {
      const timespec ts = NsToTimespec(next_deadline_ns);
      // 处理被信号打断的 EINTR 情况
      while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
      }

      const int64_t woke_ns = NowMonotonicNs();
      const double jitter_us = static_cast<double>(woke_ns - next_deadline_ns) / 1000.0;

      runner.Infer(golden_obs, cpp_act);
      const int64_t done_ns = NowMonotonicNs();
      const double infer_us = static_cast<double>(done_ns - woke_ns) / 1000.0;

      wakeup_jitter_us.push_back(jitter_us);
      rt_infer_us.push_back(infer_us);

      if (done_ns - next_deadline_ns > kPeriodNs50Hz) {
        ++overrun_count;
      }
      next_deadline_ns += kPeriodNs50Hz;
    }

    const bool pass = max_abs_err < cfg.err_tol;
    std::cout << "=== C++17 ONNX Runtime 50Hz Policy Engine Benchmark ===\n";
    std::cout << "Model          : " << cfg.model_path << "\n";
    std::cout << "Tensors        : '" << runner.input_name() << "' [1,45] -> '"
              << runner.output_name() << "' [1,12]\n";
    std::cout << "Threads / Core : intra_op=" << cfg.threads
              << ", pin_core=" << (cfg.pin_core >= 0 ? std::to_string(cfg.pin_core) : "unpinned")
              << "\n";
    std::cout << "Golden max err : " << std::scientific << std::setprecision(3) << max_abs_err
              << " (tol=" << cfg.err_tol << " -> " << (pass ? "PASS" : "WARN/EXCEED") << ")\n\n";

    PrintStats("Micro Infer (" + std::to_string(cfg.micro_iters) + " runs)",
               ComputeStats(micro_infer_us));
    PrintStats("50Hz Loop Infer (" + std::to_string(cfg.rt_steps) + " ticks)",
               ComputeStats(rt_infer_us));
    PrintStats("50Hz Wakeup Jitter", ComputeStats(wakeup_jitter_us));
    std::cout << "50Hz Deadline Overruns (>20ms): " << overrun_count << " / " << cfg.rt_steps
              << "\n";

    return pass ? 0 : 2;
  } catch (const std::exception& e) {
    std::cerr << "[ERROR] " << e.what() << "\n";
    return 1;
  }
}
