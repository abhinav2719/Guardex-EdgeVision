"""Run from the repository root with python -m benchmarks.evaluate_counting."""
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from task1_conveyor.pipeline import process
from task1_conveyor.tracker import iou


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/"assets"


def xywh(box):
    x,y,r,b = box
    return x,y,r-x,b-y


def identities(labels, predictions):
    previous = {}
    switches = matches = 0
    for label, tracks in zip(labels,predictions):
        objects = [o for o in label["objects"] if o["visibility"] >= .8 and o["bbox_xyxy"]]
        current = {}
        if objects and tracks:
            ids = list(tracks)
            scores = np.array([[iou(xywh(o["bbox_xyxy"]),xywh(tracks[i]))
                                for i in ids] for o in objects])
            for i,j in zip(*linear_sum_assignment(np.where(scores>=.5,1-scores,1000))):
                if scores[i,j] >= .5:
                    oid = objects[i]["id"]
                    current[oid] = ids[j]
                    matches += 1
                    switches += int(oid in previous and previous[oid] != ids[j])
        previous = current
    return switches if matches else "",matches


def evaluate(path):
    truth = ASSETS/"ground_truth"
    output = ASSETS/"output"/(path.stem+"_annotated.mp4")
    times, predictions, events = [], [], []

    def observe(latency, boxes, crossings):
        times.append(latency*1000)
        predictions.append(boxes)
        events.extend(e["timestamp_s"] for e in crossings)

    start = perf_counter()
    result = process(path,truth/"calibration.json",output,observe=observe)
    wall = perf_counter()-start
    with (truth/(path.stem+".jsonl")).open() as stream:
        labels = [json.loads(s) for s in stream]
    if len(labels) != result["frames"]:
        raise ValueError("Label length mismatch")
    cap = cv2.VideoCapture(str(output))
    try:
        for i in range(len(labels)):
            ok,frame = cap.read()
            if not ok or frame.shape[:2] != (720,1280):
                raise IOError(f"Invalid output {output} frame {i}")
        if cap.read()[0]:
            raise IOError("Extra frames")
    finally:
        cap.release()
    actual = [r["timestamp_s"] for r in labels for _ in r["crossings"]]
    n,m = len(actual),len(events)
    tp = 0
    if n and m:
        delta = np.abs(np.subtract.outer(actual,events))
        pairs = linear_sum_assignment(np.where(delta <= .20,delta,1e6))
        tp = int((delta[pairs] <= .20).sum())
    switches,matches = identities(labels,predictions)
    return dict(scenario=path.stem,true_count=n,predicted_count=m,absolute_error=abs(n-m),
                accuracy_pct=round(100*max(0,1-abs(n-m)/n),3) if n else "",
                false_positives=m-tp,precision=round(tp/m,4) if m else "",
                recall=round(tp/n,4) if n else "",processing_fps=round(result["processing_fps"],2),
                mean_ms=round(np.mean(times),3),p95_ms=round(np.percentile(times,95),3),
                export_fps=round(len(labels)/wall,2),id_switches=switches,matched_boxes=matches)


def main():
    paths = sorted((ASSETS/"input").glob("*.mp4"),key=lambda p:(p.stem!="normal",p.name))
    with (ROOT/"benchmarks"/"counting_results.csv").open("w",newline="") as stream:
        for i,path in enumerate(paths):
            row = evaluate(path)
            if not i:
                writer = csv.DictWriter(stream,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row,flush=True)


if __name__ == "__main__":
    main()

