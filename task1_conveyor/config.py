from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Config:
    roi_width: int = 640
    line_m: float | None = None
    direction: int = 1
    band_m: float = .018
    hsv_min: tuple = (5, 65, 65)
    hsv_max: tuple = (35, 255, 255)
    blur: int = 3
    kernel: int = 3
    min_area: float = .04
    max_area: float = .65
    min_aspect: float = .25
    max_aspect: float = 2.4
    min_fill: float = .55
    split_width: float = .72
    seed_fraction: float = .68
    gate_m: float = .32
    iou_weight: float = .35
    min_hits: int = 3
    max_missed: int = 10
    trail: int = 20
    process_noise: float = .00004
    measurement_noise: float = .0004

    def __post_init__(self):
        if (self.direction not in (-1, 1) or self.roi_width < 64 or
                self.min_hits < 1 or self.max_missed < 0 or self.trail < 1 or
                self.band_m < 0 or self.gate_m <= 0 or self.split_width <= 0 or
                not 0 < self.seed_fraction < 1 or not 0 <= self.iou_weight <= 1 or
                any(n < 1 or n % 2 == 0 for n in (self.kernel, self.blur))):
            raise ValueError("Invalid pipeline settings")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig"))) if path else cls()

