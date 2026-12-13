from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotionConfig:
    window: int = 9
    min_samples: int = 5
    max_gap_s: float = .18
    max_speed: float = 3.
    object_alpha: float = .65
    belt_alpha: float = .55
    features: int = 100
    min_features: int = 6
    fb_px: float = .8
    margin_m: float = .1
    stop_mps: float = .035
    start_mps: float = .09
    state_frames: int = 3
    slip_mps: float = .115
    slip_fraction: float = .2
    slip_frames: int = 9

    def __post_init__(self):
        if not (3 <= self.min_samples <= self.window and 0 < self.object_alpha <= 1
                and 0 < self.belt_alpha <= 1 and 2 <= self.min_features <= self.features
                and 0 <= self.stop_mps < self.start_mps < self.max_speed
                and min(self.max_gap_s,self.fb_px,self.margin_m,self.slip_mps,
                        self.slip_fraction,self.slip_frames,self.state_frames) > 0):
            raise ValueError("Invalid motion configuration")

    @classmethod
    def load(cls,path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig"))) if path else cls()


def inliers(values, floor):
    deviation = np.abs(values-np.median(values))
    return deviation <= max(floor, 3*1.4826*np.median(deviation))


def smooth(old,new,alpha):
    return new if old is None else old+alpha*(new-old)


class State:
    def __init__(self,cfg):
        self.cfg = cfg
        self.value = "UNKNOWN"
        self.pending = None
        self.hits = 0

    def update(self,speed):
        if speed is None:
            self.value = "UNKNOWN"
            self.hits = 0
            return self.value
        target = ("STOPPED" if abs(speed) <= self.cfg.stop_mps else
                  "RUNNING" if abs(speed) >= self.cfg.start_mps else self.value)
        self.hits = self.hits+1 if target == self.pending else 1
        self.pending = target
        if self.hits >= self.cfg.state_frames:
            self.value = target
        return self.value

