from pathlib import Path
import cv2
import numpy as np

from task1_conveyor.calibration import Calibration
from task1_conveyor.config import Config
from task1_conveyor.detector import Detector

ASSETS = Path(__file__).resolve().parents[1]/"assets"


def test_decoded_frame_and_stationary_detection():
    cfg = Config()
    detector = Detector(Calibration(ASSETS/"ground_truth/calibration.json",cfg),cfg)
    cap = cv2.VideoCapture(str(ASSETS/"input/normal.mp4"))
    try:
        ok,frame = cap.read()
        assert ok
        detections = detector.detect(frame)
        assert detections and detections == detector.detect(frame)
        assert all(0 < d.quality <= 1 for d in detections)
    finally:
        cap.release()


def test_joined_and_empty():
    cfg = Config()
    cam = Calibration(ASSETS/"ground_truth/calibration.json",cfg)
    frame = np.full((*cam.size[::-1],3),45,np.uint8)
    detector = Detector(cam,cfg)
    assert not detector.detect(frame)
    corners = cam.world_to_image([[1,.3],[1.94,.3],[1.94,.8],[1,.8]])
    cv2.fillConvexPoly(frame,np.int32(corners),(100,160,200))
    assert len(detector.detect(frame)) == 2

