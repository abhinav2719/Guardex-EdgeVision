import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .calibration import Calibration
from .config import Config
from .counter import Counter
from .detector import Detector
from .tracker import Tracker
from .visualization import annotate, pixel_box
from .motion_utils import MotionConfig
from .speed_estimator import SpeedEstimator
from .belt_monitor import BeltMonitor


def process(source, calibration, output, cfg=Config(), events_output=None,
            display=False, max_frames=None, observe=None, *, motion=MotionConfig(),
            show_motion=False, metrics_output=None, operational_output=None):
    source, output = Path(source), Path(output)
    events = Path(events_output) if events_output else output.with_suffix(".events.jsonl")
    if not source.is_file():
        raise FileNotFoundError(source)
    metrics = Path(metrics_output) if metrics_output else output.with_suffix(".metrics.jsonl")
    operational = Path(operational_output) if operational_output else output.with_suffix(".states.jsonl")
    if len({p.resolve() for p in (source,Path(calibration),output,events,metrics,operational)}) != 6:
        raise ValueError("Inputs and outputs must be distinct")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    camera = Calibration(calibration,cfg)
    detector,tracker = Detector(camera,cfg),Tracker(cfg)
    counter = Counter(camera.line,cfg)
    monitor = BeltMonitor(camera,motion)
    estimator = SpeedEstimator(motion)
    metrics.parent.mkdir(parents=True,exist_ok=True)
    operational.parent.mkdir(parents=True,exist_ok=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    events.parent.mkdir(parents=True,exist_ok=True)
    cap = cv2.VideoCapture(str(source))
    writer = None
    index = 0
    elapsed = 0.
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok,frame = cap.read()
        if not cap.isOpened() or not ok or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Unreadable video or FPS: {source}")
        if frame.shape[1::-1] != camera.size:
            raise ValueError("Video resolution differs from calibration")
        writer = cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"mp4v"),fps,camera.size)
        if not writer.isOpened():
            raise IOError(f"Cannot open video writer: {output}")
        last_time = -1.
        with (events.open("w",encoding="utf8") as stream, metrics.open("w") as log,
              operational.open("w") as transitions):
            while ok:
                start = perf_counter()
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not np.isfinite(timestamp) or timestamp <= last_time:
                    timestamp = max(index/fps,last_time+1/fps)
                last_time = timestamp
                tracks = tracker.update(detector.detect(frame))
                crossings = counter.update(tracks,index,timestamp)
                previous = monitor.state.value
                belt = monitor.update(detector.roi,timestamp,[tr.bbox for tr in tracks],detector.foreground)
                speeds = estimator.update(tracks,timestamp,belt["belt_mps"],detector.contacts)
                latency = perf_counter()-start
                elapsed += latency
                stamp = dict(frame_index=index,timestamp_s=timestamp)
                if previous != belt["state"]:
                    transitions.write(json.dumps(dict(**stamp,previous=previous,state=belt["state"]))+"\n")
                objects = [dict(track_id=tr.id,track_state=tr.state,bbox_xyxy=pixel_box(camera,tr.bbox),
                                **speeds[tr.id]) for tr in tracks]
                log.write(json.dumps(dict(**stamp,**belt,tracks=objects,latency_ms=1000*latency,
                                          total=counter.total),allow_nan=False)+"\n")
                if observe is not None:
                    observe(latency, {t.id:pixel_box(camera,t.bbox) for t in tracks
                                      if t.state=="confirmed"}, crossings)
                for event in crossings:
                    stream.write(json.dumps(event)+"\n")
                index += 1
                annotate(frame,camera,tracks,counter.total,timestamp,index/elapsed,
                         belt,speeds,monitor.points if show_motion else [])
                writer.write(frame)
                if display:
                    cv2.imshow("Guardex EdgeVision",frame)
                    if cv2.waitKey(1) & 255 in (27,ord("q")):
                        break
                if max_frames and index >= max_frames:
                    break
                ok,frame = cap.read()
            expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not ok and expected > index:
                raise IOError(f"Decode ended early at frame {index} of {expected}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    return dict(frames=index,count=counter.total,source_fps=fps,processing_fps=index/elapsed)

