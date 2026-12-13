"""Offline Phase 4 evaluation. Run as python -m benchmarks.evaluate_speed."""
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.evaluate_counting import xywh
from task1_conveyor.pipeline import process
from task1_conveyor.tracker import iou

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent/"assets"


def matches(objects,tracks):
    if not objects or not tracks:
        return {}
    scores = np.array([[iou(xywh(o["bbox_xyxy"]),xywh(t["bbox_xyxy"]))
                        for t in tracks] for o in objects])
    pairs = linear_sum_assignment(np.where(scores>=.5,1-scores,1e6))
    return {i:tracks[j] for i,j in zip(*pairs) if scores[i,j]>=.5}


def ratio(a,b):
    return round(a/b,5) if b else None


def errors(prefix,values,total):
    out = {prefix+"_coverage":ratio(len(values),total),prefix+"_valid":len(values),
           prefix+"_eligible":total}
    for key,fn in [("mae",lambda x:np.mean(abs(x))),("rmse",lambda x:np.sqrt(np.mean(x*x))),
                   ("bias",np.mean)]:
        out[prefix+"_"+key] = round(float(fn(np.array(values))),6) if values else None
    return out


def evaluate(path):
    truth = ASSETS/"ground_truth"
    out = ASSETS/"output"/(path.stem+"_annotated.mp4")
    start = perf_counter()
    result = process(path,truth/"calibration.json",out)
    wall = perf_counter()-start
    belt,objects,latencies = [],[],[]
    true_count = eligible = matched = stopped = stop_hits = false_stops = unknown = 0
    tp = fp = fn = unmatched_warnings = 0
    was_stopped = None
    pending = None
    delays = {"STOPPED":[],"RUNNING":[]}
    transitions = 0
    with (out.with_suffix(".metrics.jsonl").open() as predictions,
          (truth/(path.stem+".jsonl")).open() as labels):
        for raw,label in zip(predictions,labels,strict=True):
            p,g = json.loads(raw),json.loads(label)
            if p["frame_index"]!=g["frame_index"] or abs(p["timestamp_s"]-g["timestamp_s"])>.001:
                raise ValueError("Source timestamps do not align")
            latencies.append(p["latency_ms"])
            true_count += len(g["crossings"])
            speed = g["belt_speed_mps"]
            if p["belt_valid"]:
                belt.append(p["belt_mps"]-speed)
            is_stopped = abs(speed)<1e-6
            stopped += is_stopped
            stop_hits += is_stopped and p["state"]=="STOPPED"
            false_stops += not is_stopped and p["state"]=="STOPPED"
            unknown += p["state"]=="UNKNOWN"
            if was_stopped is not None and was_stopped!=is_stopped:
                transitions += 1
                pending = ("STOPPED" if is_stopped else "RUNNING",g["timestamp_s"])
            if pending and p["state"]==pending[0]:
                delays[pending[0]].append(g["timestamp_s"]-pending[1])
                pending = None
            was_stopped = is_stopped
            visible = [o for o in g["objects"] if o["visibility"]>=.8 and o["bbox_xyxy"]]
            tracks = [t for t in p["tracks"] if t["track_state"]=="confirmed"]
            pairs = matches(visible,tracks)
            eligible += len(visible)
            matched += len(pairs)
            unmatched_warnings += sum(t["status"]=="POSSIBLE_SLIP" for t in tracks if t not in pairs.values())
            for i,obj in enumerate(visible):
                track = pairs.get(i)
                if track and track["valid"]:
                    objects.append(track["speed_mps"]-obj["speed_mps"])
                actual = abs(obj["speed_mps"]-speed)>.001
                alert = bool(track and track["status"]=="POSSIBLE_SLIP")
                tp += actual and alert
                fn += actual and not alert
                fp += alert and not actual
    cap = cv2.VideoCapture(str(out))
    try:
        for i in range(result["frames"]):
            if not cap.read()[0]:
                raise IOError(f"Unreadable export {out} at {i}")
        if cap.read()[0]:
            raise IOError("Unexpected extra frame")
    finally:
        cap.release()
    n = len(latencies)
    return dict(scenario=path.stem,frames=n,true_count=true_count,predicted_count=result["count"],
                absolute_error=abs(true_count-result["count"]),**errors("belt",belt,n),
                **errors("object",objects,eligible),matched=matched,
                stopped_frames=stopped,stop_hits=stop_hits,false_stops=false_stops,unknown=unknown,
                transitions=transitions,detected_transitions=sum(map(len,delays.values())),
                stop_delay_s=ratio(sum(delays["STOPPED"]),len(delays["STOPPED"])),
                restart_delay_s=ratio(sum(delays["RUNNING"]),len(delays["RUNNING"])),
                slip_tp=tp,slip_fp=fp,slip_fn=fn,unmatched_warnings=unmatched_warnings,
                slip_precision=ratio(tp,tp+fp),slip_recall=ratio(tp,tp+fn),
                fps=round(result["processing_fps"],2),mean_ms=round(float(np.mean(latencies)),3),
                p95_ms=round(float(np.percentile(latencies,95)),3),export_fps=round(n/wall,2))


def main():
    rows = []
    for path in sorted((ASSETS/"input").glob("*.mp4")):
        row = evaluate(path)
        print(row,flush=True)
        rows.append(row)
    with (HERE/"speed_results.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    totals = {key:sum(r[key] for r in rows) for key in
              ("frames","true_count","predicted_count","absolute_error","slip_tp","slip_fp","slip_fn",
               "false_stops","stop_hits","stopped_frames","unmatched_warnings")}
    for name in ("belt","object"):
        valid = sum(r[name+"_valid"] for r in rows)
        totals[name+"_coverage"] = ratio(valid,sum(r[name+"_eligible"] for r in rows))
        for metric in ("mae","bias","rmse"):
            power = 2 if metric=="rmse" else 1
            weighted = sum((r[name+"_"+metric] or 0)**power*r[name+"_valid"] for r in rows)
            totals[name+"_"+metric] = round((weighted/valid)**(1/power),6) if valid else None
    for key in ("fps","export_fps"):
        totals[key] = ratio(totals["frames"],sum(r["frames"]/r[key] for r in rows))
    (HERE/"task1_summary.json").write_text(json.dumps(dict(totals=totals,scenarios=rows),
                                                       indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

