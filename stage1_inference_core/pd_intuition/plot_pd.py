import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "output" / "pd_curves.csv"
    out_png = base_dir / "output" / "pd_curves.png"

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到 {csv_path}，请先运行 C++ single_joint_pd 生成数据。")

    series = defaultdict(lambda: {"t": [], "q": [], "tau": [], "q_des": []})
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row["preset"]
            series[p]["t"].append(float(row["t_sec"]))
            series[p]["q"].append(float(row["q"]))
            series[p]["tau"].append(float(row["tau"]))
            series[p]["q_des"].append(float(row["q_des"]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    first = next(iter(series.values()))
    ax1.plot(first["t"], first["q_des"], "k--", linewidth=1.5, label="target q_des (0.8 rad)")

    for name, data in series.items():
        ax1.plot(data["t"], data["q"], linewidth=1.8, label=name)
        ax2.plot(data["t"], data["tau"], linewidth=1.6, label=name)

    ax1.set_ylabel("Joint Angle q (rad)")
    ax1.set_title("L1 Single-Joint PD Step Response (500 Hz, Load = 2.0 Nm)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    ax2.axhline(23.7, color="r", linestyle=":", linewidth=1.2, label="torque limit (+23.7 Nm)")
    ax2.axhline(-23.7, color="r", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Motor Torque tau (Nm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    print(f"Plot saved to: {out_png}")


if __name__ == "__main__":
    main()
