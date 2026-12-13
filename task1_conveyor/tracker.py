from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a,b):
    x,y,w,h = a
    u,v,s,t = b
    overlap = max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return overlap/(w*h+s*t-overlap)


class Track:
    def __init__(self, uid, det, cfg):
        self.id = uid
        self.x = np.array([*det.centroid,0.,0.])
        self.P = np.diag([cfg.measurement_noise]*2+[.01]*2)
        self.bbox = det.bbox
        self.history = deque([det.centroid],maxlen=cfg.trail)
        self.hits, self.missed = 1,0
        self.state = "confirmed" if cfg.min_hits == 1 else "tentative"

    @property
    def position(self):
        return tuple(self.x[:2])

    def predict(self, F, Q):
        x,y,w,h = self.bbox
        self.bbox = (x+self.x[2],y+self.x[3],w,h)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def correct(self, det, R, min_hits):
        gain = np.linalg.solve(self.P[:2,:2]+R,self.P[:2,:]).T
        self.x += gain @ (det.centroid-self.x[:2])
        self.P -= gain @ self.P[:2,:]
        self.bbox = det.bbox
        self.history.append(self.position)
        self.hits += 1
        self.missed = 0
        self.state = "confirmed" if self.hits >= min_hits else "tentative"


class Tracker:
    def __init__(self,cfg):
        self.cfg = cfg
        self.tracks = []
        self.next_id = 1
        self.F = np.eye(4)
        self.F[:2,2:] = np.eye(2)
        G = np.vstack((.5*np.eye(2),np.eye(2)))
        self.Q = cfg.process_noise * G @ G.T
        self.R = cfg.measurement_noise * np.eye(2)

    def update(self,detections):
        cfg = self.cfg
        cost = np.full((len(self.tracks),len(detections)),1e6)
        for i,tr in enumerate(self.tracks):
            tr.predict(self.F,self.Q)
            for j,det in enumerate(detections):
                distance = np.hypot(*(tr.x[:2]-det.centroid))
                if distance <= cfg.gate_m:
                    cost[i,j] = ((1-cfg.iou_weight)*distance/cfg.gate_m +
                                 cfg.iou_weight*(1-iou(tr.bbox,det.bbox)))
        matched = set()
        for tr in self.tracks:
            tr.missed += 1
            tr.state = "lost"
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j] <= 1:
                self.tracks[i].correct(detections[j],self.R,cfg.min_hits)
                matched.add(j)
        self.tracks = [t for t in self.tracks if t.missed <= cfg.max_missed]
        for j,det in enumerate(detections):
            if j not in matched:
                self.tracks.append(Track(self.next_id,det,cfg))
                self.next_id += 1
        return self.tracks

