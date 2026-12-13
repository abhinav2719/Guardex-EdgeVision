from math import sin, tau
import cv2
import numpy as np

from .config import LENGTH, WIDTH, LINE


class Renderer:
    def project(self, points):
        return cv2.perspectiveTransform(np.float32([points]), self.H)[0]

    def __init__(self, cfg):
        self.cfg = cfg
        w, h = cfg.width, cfg.height
        self.world = [[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]]
        corners = np.float32([[.085, .25], [.935, .16], [1.13, .83], [-.12, .98]])
        self.H = cv2.getPerspectiveTransform(np.float32(self.world),
                                             corners * np.float32([w, h]))
        self.markers = [[x, y] for y in (.08, WIDTH-.08) for x in (.55, 2., 3.45)]
        yy, xx = np.indices((h, w), dtype=np.float32)
        xy = cv2.perspectiveTransform(np.dstack((xx, yy)), np.linalg.inv(self.H))
        x, y = xy.transpose(2, 0, 1)
        self.mx, self.my = x * 360, y * 360
        rng = np.random.default_rng(cfg.seed)
        rubber = rng.normal(49, 7, (512, 1024)) + rng.normal(0, 3, (512, 1))
        rubber[:, :3] -= 15
        rubber[:, 3:5] += 9
        self.rubber = np.uint8(np.clip(rubber, 0, 255))
        d = np.maximum(-y, y-WIDTH)
        self.outside = np.uint8((d > 0) | (x < 0) | (x > LENGTH))
        metal = np.interp(d, [0,.012,.025,.032,.09,.105,.13,.135],
                          [25,37,113,223,133,191,60,35])
        base = np.uint8(np.clip(metal + rng.normal(0, 4, d.shape), 0, 255))
        self.static = cv2.merge((base+7, base+4, base))
        for side in (-.064, WIDTH+.064):
            for p in self.project([(a, side) for a in np.arange(0, LENGTH, .35)]):
                cv2.circle(self.static, tuple(p.astype(int)), max(1,w//280), (64,66,66), -1)
        self.noise = rng.normal(0, 2.4, (h*2, w*2)).astype(np.int16)
        self.rng = rng

    def calibration(self):
        return dict(world_to_pixel=self.H.tolist(), length_m=LENGTH, width_m=WIDTH,
                    counting_line_x_m=LINE, resolution=[self.cfg.width, self.cfg.height],
                    fps=self.cfg.fps, points=[dict(world_m=p, pixel=q.tolist())
                    for p, q in zip(self.markers, self.project(self.markers))])

    def box(self, img, obj):
        x, y = obj["x_m"], obj["y_m"]
        a, b = obj["length_m"]/2, obj["width_m"]/2
        base = self.project([(x-a,y-b),(x+a,y-b),(x+a,y+b),(x-a,y+b)])
        top = base.copy()
        top[:, 1] -= self.cfg.height * .082 * (1 + (y-.6)*.4)
        hull = cv2.convexHull(np.vstack((base, top)))
        area = cv2.contourArea(hull)
        # Clip to the physical belt ends and image.
        bounds = self.project(self.world)
        bounds[0:2] += (bounds[0:2] - bounds[[3,2]]) * .45
        _, poly = cv2.intersectConvexConvex(hull, bounds)
        h, w = img.shape[:2]
        screen = np.float32([[0,0],[w,0],[w,h],[0,h]])
        visible, poly = cv2.intersectConvexConvex(poly, screen) if poly is not None else (0,None)
        obj.update(visibility=0., bbox_xyxy=None)
        if visible <= 0:
            return
        points = poly.reshape(-1,2)
        obj.update(visibility=min(1.,visible/area),
                   bbox_xyxy=[*points.min(0).tolist(), *points.max(0).tolist()])
        # Draw in a small patch so clipping and shading stay local.
        left, upper = np.maximum(0, np.floor(hull.min(0)[0]-4).astype(int))
        right, lower = np.minimum([w,h], np.ceil(hull.max(0)[0]+w*.025).astype(int))
        patch = img[upper:lower,left:right]
        canvas = patch.copy()
        origin = [left,upper]

        def fill(p, color):
            cv2.fillConvexPoly(canvas, np.int32(p-origin), color, cv2.LINE_AA)

        shadow = np.int32(base-origin + [w*.009,h*.016])
        mask = np.zeros(patch.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, shadow, 255)
        cv2.copyTo(cv2.convertScaleAbs(patch, alpha=.53), mask, patch)
        rng = np.random.default_rng([self.cfg.seed, obj["id"], 17])
        color = np.array([102,163,209]) * rng.uniform(.83,1.08)
        for i,j,k in [(0,3,.61),(1,2,.71),(3,2,.79)]:
            fill(np.array([base[i],base[j],top[j],top[i]]), (color*k).tolist())
        fill(top, color.tolist())
        edges = top[[0,1]]
        delta = top[[3,2]]-edges
        fill(np.vstack((edges+.415*delta,(edges+.585*delta)[::-1])),
             (color*1.09).tolist())
        cv2.line(canvas, *np.int32(edges+.5*delta-origin), (84,119,145), 1, cv2.LINE_AA)
        cv2.polylines(canvas,[np.int32(top-origin)],True,(color*.68).tolist(),1,cv2.LINE_AA)
        grain = rng.normal(0, 3, mask.shape).astype(np.int16)
        canvas = cv2.add(canvas, cv2.merge([grain]*3), dtype=cv2.CV_8U)
        mask.fill(0)
        cv2.fillConvexPoly(mask, np.int32(points-origin),255)
        cv2.copyTo(canvas, mask, patch)

    def render(self, state, lighting=False):
        gray = cv2.remap(self.rubber, self.mx-state["belt_distance_m"]*360, self.my,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.copyTo(self.static, self.outside, img)
        for obj in sorted(state["objects"], key=lambda o:o["y_m"]):
            self.box(img,obj)
        gain = 1 + self.cfg.lighting*sin(tau*state["timestamp_s"]/5) if lighting else 1
        img = cv2.GaussianBlur(img,(3,3),.8)
        h,w = gray.shape
        y,x = self.rng.integers([h,w])
        noise = self.noise[y:y+h,x:x+w]
        return cv2.addWeighted(img,gain,cv2.merge([noise]*3),1,0,dtype=cv2.CV_8U)

    def calibration_image(self):
        img = self.render(dict(objects=[],belt_distance_m=0))
        for point in self.project(self.markers):
            cv2.drawMarker(img,tuple(np.rint(point).astype(int)),(0,230,255),
                           cv2.MARKER_CROSS,max(7,self.cfg.width//40),2)
        return img
