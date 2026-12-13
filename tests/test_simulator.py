import json
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pytest

from simulator.config import Config, LINE, SCENARIOS
from simulator.conveyor import simulate
from simulator.generate import ROOT, generate
from simulator.renderer import Renderer

CFG = Config(width=256, height=144, fps=10, duration=5)


def test_determinism():
    a, b = Renderer(CFG), Renderer(CFG)
    for sa, sb in zip(simulate("variable_speed", CFG), simulate("variable_speed", CFG)):
        np.testing.assert_array_equal(a.render(sa), b.render(sb))
        assert sa == sb


def test_calibration():
    renderer = Renderer(CFG)
    cal = renderer.calibration()
    H = np.array(cal["world_to_pixel"])
    assert abs(np.linalg.det(H)) > 1e-6
    pixels = np.float32([[p["pixel"] for p in cal["points"]]])
    world = cv2.perspectiveTransform(pixels, np.linalg.inv(H))
    np.testing.assert_allclose(world[0], renderer.markers, atol=1e-5)
    assert np.all(pixels >= 0) and np.all(pixels < [CFG.width, CFG.height])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_motion_and_events(scenario):
    frames = list(simulate(scenario, CFG))
    seen = set()
    for prev, cur in zip(frames, frames[1:]):
        dt = cur["timestamp_s"] - prev["timestamp_s"]
        assert dt == pytest.approx(1 / CFG.fps)
        assert cur["belt_distance_m"] - prev["belt_distance_m"] == pytest.approx(
            prev["belt_speed_mps"] * dt)
        before = {o["id"]: o for o in prev["objects"]}
        expected = []
        for obj in cur["objects"]:
            old = before.get(obj["id"])
            if old:
                assert obj["x_m"] - old["x_m"] == pytest.approx(old["speed_mps"] * dt)
                if old["x_m"] < LINE <= obj["x_m"]:
                    expected.append(obj["id"])
        assert cur["crossings"] == expected
        assert seen.isdisjoint(expected)
        seen.update(expected)
    assert bool(seen) == (scenario != "empty_belt")


def test_stop_and_restart():
    frames = list(simulate("stop_start", CFG))
    for state in frames[18:30]:
        assert state["belt_speed_mps"] == 0
        assert state["objects"] == frames[18]["objects"]
    assert frames[30]["belt_speed_mps"] > 0


def test_slip():
    first = next(simulate("object_slip", CFG))
    assert 0 < first["objects"][0]["speed_mps"] < first["belt_speed_mps"]


def test_touching():
    a, b = next(simulate("touching", CFG))["objects"][:2]
    assert a["y_m"] == b["y_m"]
    assert a["x_m"] - b["x_m"] == pytest.approx((a["length_m"]+b["length_m"])/2)


def test_video():
    cfg = Config(256, 144, 10, 1)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = ROOT / tmp
        row = generate("normal", cfg, folder/"video", folder/"truth")
        labels = (folder/"truth"/"normal.jsonl").read_text().splitlines()
        assert len(labels) == cfg.frames
        assert sum(len(json.loads(s)["crossings"]) for s in labels) == row["total_count"] == 1
        cap = cv2.VideoCapture(str(folder/"video"/"normal.mp4"))
        try:
            assert cap.read()[1].shape == (144,256,3)
        finally:
            cap.release()
