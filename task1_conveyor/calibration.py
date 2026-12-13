import json
from pathlib import Path

import cv2
import numpy as np


class Calibration:
    def __init__(self, path, cfg):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            self.H = np.asarray(data["world_to_pixel"], float)
            self.size = tuple(data["resolution"])
            self.length, self.width = float(data["length_m"]), float(data["width_m"])
            self.line = float(data["counting_line_x_m"] if cfg.line_m is None else cfg.line_m)
            world = np.asarray([p["world_m"] for p in data["points"]], float)
            pixels = np.asarray([p["pixel"] for p in data["points"]], float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid calibration data") from exc
        if (self.H.shape != (3,3) or not np.isfinite(self.H).all() or
                np.linalg.cond(self.H) > 1e10 or len(self.size) != 2 or
                not all(isinstance(v,int) and v > 0 for v in self.size) or
                not np.isfinite([self.width,self.length,self.line]).all() or
                self.width <= 0 or not cfg.band_m < self.line < self.length-cfg.band_m):
            raise ValueError("Invalid homography, resolution, belt or line")
        self.inverse = np.linalg.inv(self.H)
        if (world.ndim != 2 or world.shape[1] != 2 or len(world) < 4 or
                pixels.shape != world.shape or not np.isfinite(world).all() or
                np.any(world < 0) or np.any(world > [self.length,self.width]) or
                np.linalg.matrix_rank(world-world.mean(0)) < 2 or
                not np.allclose(self.world_to_image(world), pixels, atol=1, rtol=0)):
            raise ValueError("Invalid reference points")
        corners = np.array([[0,0],[self.length,0],[self.length,self.width],[0,self.width]])
        z = corners @ self.H[2,:2] + self.H[2,2]
        if z.min() <= 0 <= z.max():
            raise ValueError("Horizon intersects belt")
        self.mask = np.zeros(self.size[::-1], np.uint8)
        cv2.fillConvexPoly(self.mask, np.int32(self.world_to_image(corners)), 255)
        self.scale = cfg.roi_width / self.length
        self.roi_size = (cfg.roi_width, round(self.width*self.scale))
        transform = np.diag([self.scale,self.scale,1]) @ self.inverse
        self.roi_mask = cv2.warpPerspective(self.mask, transform, self.roi_size)
        self.transform = transform

    @staticmethod
    def _map(points, matrix):
        p = np.asarray(points, float)
        return cv2.perspectiveTransform(p.reshape(1,-1,2), matrix).reshape(p.shape)

    def world_to_image(self, points):
        return self._map(points, self.H)

    def image_to_world(self, points):
        return self._map(points, self.inverse)

    def rectify(self, frame):
        roi = cv2.warpPerspective(frame, self.transform, self.roi_size)
        return cv2.bitwise_and(roi, roi, mask=self.roi_mask)

