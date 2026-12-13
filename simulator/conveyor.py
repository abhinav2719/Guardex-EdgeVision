"""World dynamics. Speeds are held constant over each frame interval."""
from math import sin, tau
import numpy as np

from .config import LENGTH, LINE


def belt_speed(name, t, duration):
    phase = t / duration
    if name == "stop_start" and 0.35 <= phase < 0.6:
        return 0.0
    if name == "variable_speed":
        return 0.55 + 0.30 * sin(tau * phase * 2)
    return 0.55


def simulate(name, cfg):
    rng = np.random.default_rng(cfg.seed)
    boxes = []
    x = 1.65
    while name != "empty_belt" and x > -cfg.duration - 1:
        i = len(boxes)
        length, width = rng.uniform([0.32, 0.26], [0.54, 0.43])
        y = rng.uniform(0.46, 0.74)
        if name == "touching":
            length, width, y = 0.44, 0.36, 0.6
        ratio = 0.64 if name == "object_slip" and i == 0 else 1.0
        boxes.append((i, x, y, length, width, ratio))
        if name == "touching":
            x -= length if i % 2 == 0 else 1.15
        elif name == "uneven_spacing":
            x -= rng.uniform(0.57, 1.67)
        elif name == "object_slip" and i == 0:
            x -= 1 + 0.36 * 0.55 * cfg.duration
        else:
            x -= 1.05

    distance = 0.0
    previous = 0.0
    for frame in range(cfg.frames):
        t = frame / cfg.fps
        speed = belt_speed(name, t, cfg.duration)
        objects, events = [], []
        for i, start, y, length, width, ratio in boxes:
            x = start + ratio * distance
            if start + ratio * previous < LINE <= x:
                events.append(i)
            if x + length / 2 <= 0 or x - length / 2 >= LENGTH:
                continue
            objects.append(dict(id=i, x_m=x, y_m=y, length_m=length,
                                width_m=width, speed_mps=speed * ratio))
        yield dict(frame_index=frame, timestamp_s=t, belt_speed_mps=speed,
                   belt_distance_m=distance, objects=objects, crossings=events)
        previous, distance = distance, distance + speed / cfg.fps
