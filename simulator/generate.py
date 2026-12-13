"""Stream synthetic footage and separate evaluation labels."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np

from .config import Config, SCENARIOS
from .conveyor import simulate
from .renderer import Renderer

ROOT = Path(__file__).resolve().parents[1]


def directory(path):
    target = (ROOT / path).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError("Outputs must stay inside the project")
    target.mkdir(parents=True, exist_ok=True)
    return target


def verify(path, cfg):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-cfg.fps) > .01:
            raise IOError(f"Cannot read expected frame rate from {path}")
        for i in range(cfg.frames):
            ok, frame = capture.read()
            if not ok or frame.shape != (cfg.height, cfg.width, 3):
                raise IOError(f"Invalid frame {i} in {path}")
        if capture.read()[0]:
            raise IOError(f"Extra frames in {path}")
    finally:
        capture.release()


def generate(name, cfg, videos="assets/input", truth="assets/ground_truth"):
    if name not in SCENARIOS:
        raise ValueError(name)
    videos, truth = directory(videos), directory(truth)
    if videos == truth:
        raise ValueError("Use separate directories for footage and ground truth")
    renderer = Renderer(cfg)
    image = str(videos / "calibration.png")
    if not cv2.imwrite(image, renderer.calibration_image()) or cv2.imread(image) is None:
        raise IOError(image)
    (truth / "calibration.json").write_text(json.dumps(renderer.calibration(),indent=2))
    path = videos / f"{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             cfg.fps, (cfg.width,cfg.height))
    if not writer.isOpened():
        raise IOError(f"Cannot open mp4v writer for {path}")
    count = 0
    speeds = {"belt": [], "object": []}
    try:
        with (truth / f"{name}.jsonl").open("w") as labels:
            for state in simulate(name,cfg):
                writer.write(renderer.render(state, name == "lighting"))
                labels.write(json.dumps(state,allow_nan=False)+"\n")
                count += len(state["crossings"])
                speeds["belt"].append(state["belt_speed_mps"])
                speeds["object"].extend(o["speed_mps"] for o in state["objects"])
    finally:
        writer.release()
    verify(path,cfg)
    row = dict(scenario=name,frames=cfg.frames,total_count=count)
    for key, values in speeds.items():
        for fn in (np.min,np.mean,np.max):
            row[f"{key}_{fn.__name__}_mps"] = round(float(fn(values)),8) if values else ""
    with (truth / f"{name}_summary.csv").open("w",newline="") as out:
        csv_writer = csv.DictWriter(out,fieldnames=row.keys())
        csv_writer.writeheader()
        csv_writer.writerow(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario",choices=("all",*SCENARIOS),default="all")
    parser.add_argument("--output-dir",default="assets/input")
    parser.add_argument("--ground-truth-dir",default="assets/ground_truth")
    for key,value in vars(Config()).items():
        parser.add_argument("--"+key,default=value,type=float if key=="duration" else type(value))
    args = vars(parser.parse_args())
    name = args.pop("scenario")
    videos, truth = args.pop("output_dir"), args.pop("ground_truth_dir")
    cfg = Config(**args)
    for scenario in SCENARIOS if name == "all" else (name,):
        print(generate(scenario,cfg,videos,truth),flush=True)


if __name__ == "__main__":
    main()
