import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]


def profile_process(name, command):

    print(f"\nProfiling: {name}")

    start = time.perf_counter()

    process = subprocess.Popen(
        command,
        cwd=ROOT
    )

    peak_mb = 0.0
    samples = 0

    while process.poll() is None:

        command_ps = (
            f"(Get-Process -Id {process.pid} "
            "-ErrorAction SilentlyContinue).WorkingSet64"
        )

        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                command_ps
            ],
            capture_output=True,
            text=True
        )

        try:
            memory_bytes = int(
                result.stdout.strip()
            )

            memory_mb = (
                memory_bytes / (1024 ** 2)
            )

            peak_mb = max(
                peak_mb, memory_mb
            )

            samples += 1

        except ValueError:
            pass

        time.sleep(0.1)

    elapsed = time.perf_counter() - start

    return {
        "name": name,
        "exit_code": process.returncode,
        "elapsed_seconds": round(elapsed, 3),
        "peak_sampled_memory_mb": (
            round(peak_mb, 2)
            if samples else None
        ),
        "memory_samples": samples
    }


def main():

    import json

    print("=" * 65)
    print("GUARDEX EDGEVISION - RESOURCE PROFILE")
    print("=" * 65)

    task1 = profile_process(
        "Task 1 - Conveyor Processing",
        [
            sys.executable,
            "-m",
            "task1_conveyor.main",
            "--input",
            "assets/input/normal.mp4",
            "--calibration",
            "assets/ground_truth/calibration.json",
            "--output",
            "assets/output/normal_profiled.mp4"
        ]
    )

    task2 = profile_process(
        "Task 2 - Instance Recognition",
        [
            sys.executable,
            "-m",
            "task2_recognition.main",
            "--input",
            "assets/input/pens_normal.jpg",
            "--output-dir",
            "assets/output/task2/profile"
        ]
    )

    report = {
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "opencv_version": cv2.__version__,
        "profiles": [task1, task2],
        "limitations": [
            "Measured on development computer",
            "Memory values are sampled working sets",
            "Short-lived memory peaks may be missed",
            "Elapsed time includes process startup",
            "No dedicated edge hardware tested"
        ]
    }

    output_path = (
        ROOT / "benchmarks/resource_profile.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("RESOURCE PROFILE RESULTS")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print(f"\nSaved: {output_path}")

    if any(
        item["exit_code"] != 0
        for item in report["profiles"]
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()