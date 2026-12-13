import cv2
import numpy as np

from .motion_utils import MotionConfig, State, inliers, smooth


class BeltMonitor:
    def __init__(self, camera, cfg=MotionConfig()):
        self.cam, self.cfg = camera,cfg
        self.state = State(cfg)
        self.previous = None
        self.speed = None
        self.points = []

    def mask(self, boxes, foreground=None):
        valid = self.cam.roi_mask.copy()
        if foreground is not None:
            valid[foreground != 0] = 0
        s = self.cam.scale
        for x,y,w,h in boxes:
            cv2.rectangle(valid,(int(x*s),int(y*s)),(round((x+w)*s),round((y+h)*s)),0,-1)
        k = 2*max(12,round(s*self.cfg.margin_m))+1
        return cv2.erode(valid,np.ones((k,k),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)

    def flow(self, old, new, mask, dt):
        cfg = self.cfg
        pts = cv2.goodFeaturesToTrack(old,cfg.features,.012,9,mask=mask,blockSize=5)
        if pts is None or len(pts)<cfg.min_features:
            return None,0.
        opts = dict(winSize=(15,15),maxLevel=1,minEigThreshold=1e-5)
        nxt,a,_ = cv2.calcOpticalFlowPyrLK(old,new,pts,None,**opts)
        back,b,_ = cv2.calcOpticalFlowPyrLK(new,old,nxt,None,**opts)
        p,q,r = (v.reshape(-1,2) for v in (pts,nxt,back))
        x,y = np.rint(q).astype(int).T
        ok = (a*b).ravel().astype(bool) & (np.linalg.norm(p-r,axis=1)<cfg.fb_px)
        ok &= (x>=0)&(y>=0)&(x<mask.shape[1])&(y<mask.shape[0])
        ok[ok] &= mask[y[ok],x[ok]] != 0
        # Rectification already maps both endpoints to an isotropic metre grid.
        dx,dy = ((q-p)/self.cam.scale/dt).T
        ok &= (np.abs(dy)<.12)&(np.abs(dx)<=cfg.max_speed)
        if ok.sum()<cfg.min_features:
            return None,0.
        ok[ok] &= inliers(dx[ok],.055)
        if ok.sum()<cfg.min_features:
            return None,0.
        self.points = q[ok]/self.cam.scale
        return float(np.median(dx[ok])),float(min(1,ok.sum()/25)*ok.mean()**.5)

    def update(self,roi,t,boxes=(),foreground=None):
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        gray = cv2.addWeighted(gray,6,cv2.GaussianBlur(gray,(9,9),2),-6,128)
        mask = self.mask(boxes,foreground)
        raw,confidence = None,0.
        self.points = []
        if self.previous is not None:
            old,valid,time = self.previous
            if 0 < t-time <= self.cfg.max_gap_s:
                raw,confidence = self.flow(old,gray,cv2.bitwise_and(valid,mask),t-time)
        self.previous = gray,mask,t
        self.speed = None if raw is None else smooth(self.speed,raw,self.cfg.belt_alpha)
        if self.speed is not None and abs(self.speed)<self.cfg.stop_mps:
            self.speed = 0.
        return dict(belt_mps=self.speed,belt_valid=self.speed is not None,
                    confidence=confidence,state=self.state.update(self.speed),features=len(self.points))

