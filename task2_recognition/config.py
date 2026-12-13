from dataclasses import dataclass


@dataclass
class RecognitionConfig:
    max_image_dimension: int = 1600

    # Noise reduction
    gaussian_kernel: int = 3

    # Foreground segmentation
    background_distance_threshold: float = 25.0
    min_area_ratio: float = 0.0015
    max_area_ratio: float = 0.10

    # Elongated object filtering
    min_aspect_ratio: float = 3.5
    max_aspect_ratio: float = 35.0
    min_solidity: float = 0.40

    # Morphological operations
    morphology_kernel: int = 3

    # Reference matching
    color_weight: float = 0.70
    shape_weight: float = 0.20
    texture_weight: float = 0.10
    unknown_threshold: float = 0.55


CONFIG = RecognitionConfig()