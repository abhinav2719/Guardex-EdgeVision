import json
from pathlib import Path

import numpy as np
import pytest

from task1_conveyor.calibration import Calibration
from task1_conveyor.config import Config

PATH = Path(__file__).resolve().parents[1]/"assets/ground_truth/calibration.json"


def test_roundtrip():
    cam = Calibration(PATH,Config(line_m=1.6))
    points = [[0,0],[1,.4],[3.9,.78]]
    np.testing.assert_allclose(cam.image_to_world(cam.world_to_image(points)),points,atol=1e-8)
    assert cam.line == 1.6 and cam.mask[0,0] == 0
    assert cam.rectify(np.zeros((*cam.size[::-1],3),np.uint8)).shape == (192,640,3)


@pytest.mark.parametrize("key,value",[("length_m",-1),("width_m",0),("points",[]),
                                      ("world_to_pixel",[[0]*3]*3),("counting_line_x_m",9)])
def test_invalid_calibration(key,value,tmp_path):
    data = json.loads(PATH.read_text())
    data[key] = value
    path = tmp_path/"bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Calibration(path,Config())

