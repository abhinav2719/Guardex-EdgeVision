import json
from pathlib import Path

import cv2
import pytest

from task1_conveyor.pipeline import process

ROOT = Path(__file__).resolve().parents[1]
CAM = ROOT/"assets/ground_truth/calibration.json"


@pytest.mark.parametrize("name",["normal","empty_belt"])
def test_video(name,tmp_path):
    output = tmp_path/"out.mp4"
    events = tmp_path/"events.jsonl"
    result = process(ROOT/"assets/input"/(name+".mp4"),CAM,output,
                     events_output=events,max_frames=40)
    rows = [json.loads(s) for s in events.read_text().splitlines()]
    assert len(rows)==result["count"]
    assert bool(rows)==(name=="normal")
    assert result["frames"]==40 and result["processing_fps"]>0
    cap = cv2.VideoCapture(str(output))
    try:
        assert cap.read()[0] and cap.get(cv2.CAP_PROP_FRAME_COUNT)==40
    finally:
        cap.release()


def test_invalid_video(tmp_path):
    source = tmp_path/"bad.mp4"
    with pytest.raises(FileNotFoundError):
        process(source,CAM,tmp_path/"out.mp4")
    source.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        process(source,CAM,tmp_path/"out.mp4")

