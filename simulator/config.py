from dataclasses import dataclass

SCENARIOS = ("normal", "touching", "uneven_spacing", "variable_speed",
             "stop_start", "empty_belt", "lighting", "object_slip")
LENGTH, WIDTH = 4.0, 1.2
LINE = LENGTH / 2


@dataclass(frozen=True)
class Config:
    width: int = 1280
    height: int = 720
    fps: int = 30
    duration: float = 15
    seed: int = 42
    lighting: float = 0.24

    def __post_init__(self):
        if any(n < 64 or n % 2 for n in (self.width, self.height)):
            raise ValueError("MP4 dimensions must be even and >= 64")
        if self.fps <= 0 or self.frames < 1 or self.seed < 0 or not 0 <= self.lighting <= 1:
            raise ValueError("Invalid fps, duration, seed or lighting amplitude")

    @property
    def frames(self):
        return round(self.duration * self.fps)
