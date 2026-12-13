import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from task1_conveyor.motion_utils import MotionConfig
from task1_conveyor.speed_estimator import History,SpeedEstimator
from task1_conveyor.pipeline import process


@pytest.mark.parametrize("v",[0.,-.42,.7])
def test_constant_irregular_trajectory(v):
    h = History(MotionConfig())
    for i in range(20):
        t = i*.03+(i%2)*.007
        result = h.measure(t,1+v*t)
        if i<4:
            assert result is None
    assert result==pytest.approx(v)


def test_changing_speed():
    h = History(MotionConfig())
    for i in range(48):
        v = h.measure(i/30,min(i,20)*.01+max(0,i-20)*.025)
        if i==19:
            assert v==pytest.approx(.3)
    assert v==pytest.approx(.75,abs=.001)


def test_missing_invalid_and_outlier():
    h = History(MotionConfig())
    for i in range(10):
        h.measure(i*.05,i*.025)
    for t,x in [(.45,1),(.44,.2),(float("nan"),1),(.5,None),(.5,5)]:
        assert h.measure(t,x) is None
    assert h.measure(.55,.275)==pytest.approx(.5)
    assert h.measure(1,.5) is None


def test_cleanup_and_prediction():
    s = SpeedEstimator()
    track = SimpleNamespace(id=8,bbox=(1,.2,.5,.5),state="confirmed")
    for i in range(8):
        result = s.update([track],i/30,.8,{track.bbox:1+i*.01})[8]
    assert result["speed_mps"]==pytest.approx(.3)
    track.state = "lost"
    assert not s.update([track],.3,.8,{})[8]["valid"]
    s.update([],.4,.8,{})
    assert not s.histories


def test_slip():
    h = History(MotionConfig(slip_frames=3))
    for _ in range(2):
        assert h.compare(.35,.5)["status"]=="NORMAL"
    r = h.compare(.35,.5)
    assert r["status"]=="POSSIBLE_SLIP"
    assert r["slip_pct"]==pytest.approx(-30)
    assert h.compare(0.,0.)["slip_pct"] is None
    assert h.compare(None,.5)["status"]=="INSUFFICIENT"


def test_motion_pipeline(tmp_path):
    root = Path(__file__).resolve().parents[1]/"assets"
    process(root/"input/normal.mp4",root/"ground_truth/calibration.json",
            tmp_path/"clip.mp4",max_frames=20,show_motion=True)
    rows = [json.loads(s) for s in (tmp_path/"clip.metrics.jsonl").read_text().splitlines()]
    assert len(rows)==20 and not rows[0]["belt_valid"]
    assert rows[-1]["timestamp_s"]==pytest.approx(19/30)
    assert rows[-1]["state"]=="RUNNING" and rows[-1]["belt_mps"]>0
    assert any(t["valid"] for t in rows[-1]["tracks"])
    assert (tmp_path/"clip.states.jsonl").stat().st_size>0



def test_cropped_pair_keeps_detections_without_unstable_contacts():
    from task1_conveyor.config import Config
    from task1_conveyor.detector import Detector
    camera = SimpleNamespace(scale=100.,roi_mask=np.full((120,400),255,np.uint8),
                             rectify=lambda image:image)
    detector = Detector(camera,Config())
    frame = np.zeros((120,400,3),np.uint8)
    frame[30:80,:92] = (100,160,200)
    assert len(detector.detect(frame))==2
    assert not detector.contacts
    assert len(detector.detect(np.roll(frame,40,axis=1)))==2
    assert len(detector.contacts)==2
