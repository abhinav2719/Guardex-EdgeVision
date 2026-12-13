from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple  # world x, y, width, height in metres
    centroid: tuple
    quality: float


class Detector:
    def __init__(self, camera, cfg):
        self.cam, self.cfg = camera, cfg
        self.kernel = np.ones((cfg.kernel,cfg.kernel), np.uint8)
        self.interior = cv2.erode(camera.roi_mask,np.ones((7,7),np.uint8),
                                  borderType=cv2.BORDER_CONSTANT,borderValue=0)

    def _parts(self, blob):
        h,w = blob.shape
        if w <= self.cfg.split_width*self.cam.scale:
            yield blob
            return
        # Flat-topped distance ridges need separate interior seeds even
        # when the contact seam has no background pixels.
        padded = np.pad(blob, 2)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
        markers = np.zeros_like(padded, np.int32)
        markers[padded == 0] = 1
        n = int(np.ceil(w/(self.cfg.split_width*self.cam.scale)))
        for i in range(n):
            a,b = 2+i*w//n, 2+(i+1)*w//n
            margin = (b-a)//5
            region = dist[:,a+margin:b-margin]
            markers[:,a+margin:b-margin][region > region.max()*self.cfg.seed_fraction] = i+2
        cv2.watershed(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR), markers)
        for i in range(n):
            yield np.uint8(markers[2:-2,2:-2] == i+2)*255

    def detect(self, frame):
        cfg, scale = self.cfg, self.cam.scale
        roi = self.cam.rectify(frame)
        self.roi = roi
        self.contacts = {}
        hsv = cv2.cvtColor(cv2.GaussianBlur(roi,(cfg.blur,cfg.blur),0), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,tuple(cfg.hsv_min),tuple(cfg.hsv_max))
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,self.kernel)
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,self.kernel)
        self.foreground = mask
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        result = []
        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            if w*h < cfg.min_area*scale**2:
                continue
            blob = np.zeros((h,w),np.uint8)
            # A cropped parent moves the watershed boundary of every child.
            # Keep detections for counting but withhold unstable contact points.
            complete = self.interior[[y,y,y+h-1,y+h-1],[x,x+w-1,x,x+w-1]].all()
            cv2.drawContours(blob,[contour],0,255,-1,offset=(-x,-y))
            for part in self._parts(blob):
                u,v,a,b = cv2.boundingRect(part)
                area = cv2.countNonZero(part)
                if not area or not cfg.min_area <= area/scale**2 <= cfg.max_area:
                    continue
                fill = area/(a*b)
                if fill < cfg.min_fill or not cfg.min_aspect <= a/b <= cfg.max_aspect:
                    continue
                m = cv2.moments(part, binaryImage=True)
                center = ((x+m["m10"]/area)/scale, (y+m["m01"]/area)/scale)
                box = ((x+u)/scale,(y+v)/scale,a/scale,b/scale)
                result.append(Detection(box,center,fill))
                # Near edge is on the belt plane. Skip the last few antialiased rows.
                strip = part[v+int(.84*b):v+max(1,int(.96*b))]
                left,_,width,_ = cv2.boundingRect(strip)
                if complete and width:
                    self.contacts[box] = (x+left+width/2)/scale
        return result

