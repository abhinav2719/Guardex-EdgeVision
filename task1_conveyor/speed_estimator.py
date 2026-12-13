from collections import deque
from statistics import median
from math import isfinite

from .motion_utils import MotionConfig, smooth


class History:
    def __init__(self,cfg):
        self.cfg = cfg
        self.samples = deque(maxlen=cfg.window)
        self.speed = None
        self.streak = 0

    def measure(self,t,x):
        cfg = self.cfg
        if x is None or not isfinite(t) or not isfinite(x):
            return None
        if self.samples:
            last,old = self.samples[-1]
            if t <= last:
                return None
            if t-last > cfg.max_gap_s:
                self.samples.clear()
                self.speed = None
            elif abs(x-old) > cfg.max_speed*(t-last)+.012:
                return None
        self.samples.append((t,x))
        if len(self.samples)<cfg.min_samples:
            return None
        # Median of long-baseline slopes suppresses pixel quantisation and single bad edges.
        half = len(self.samples)//2
        slopes = [(b-a)/(tb-ta) for i,(ta,a) in enumerate(self.samples)
                  for j,(tb,b) in enumerate(self.samples) if j-i>=half]
        raw = median(slopes)
        if abs(raw)>cfg.max_speed:
            return None
        self.speed = smooth(self.speed,raw,cfg.object_alpha)
        if abs(self.speed)<cfg.stop_mps:
            self.speed = 0.
        return self.speed

    def compare(self,speed,belt):
        cfg = self.cfg
        delta = pct = None
        status = "INSUFFICIENT"
        if speed is not None and belt is not None:
            delta = speed-belt
            if abs(belt)>=cfg.start_mps:
                pct = 100*delta/abs(belt)
            status = "STATIONARY" if speed==0 else "NORMAL"
        suspect = pct is not None and abs(delta)>=cfg.slip_mps and abs(pct)>=100*cfg.slip_fraction
        self.streak = self.streak+1 if suspect else 0
        if self.streak>=cfg.slip_frames:
            status = "POSSIBLE_SLIP"
        return dict(speed_mps=speed,valid=speed is not None,slip_delta=delta,slip_pct=pct,status=status)


class SpeedEstimator:
    def __init__(self,cfg=MotionConfig()):
        self.cfg = cfg
        self.histories = {}

    def update(self,tracks,t,belt,contacts):
        live = {tr.id for tr in tracks}
        self.histories = {i:h for i,h in self.histories.items() if i in live}
        measurements = {}
        for tr in tracks:
            if tr.id not in self.histories:
                self.histories[tr.id] = History(self.cfg)
            history = self.histories[tr.id]
            position = contacts.get(tr.bbox) if tr.state!="lost" else None
            speed = history.measure(t,position)
            measurements[tr.id] = history.compare(speed if tr.state=="confirmed" else None,belt)
        return measurements

