import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


INSTANCE_DIR = Path(
    "assets/output/task2/instances"
)

REFERENCE_DIR = Path("assets/references")


def register_reference(category, instance_id):

    category = category.strip()

    if not category:
        raise ValueError("Category cannot be empty.")

    crop_path = INSTANCE_DIR / (
        f"pen_{instance_id:02d}.png"
    )

    mask_path = INSTANCE_DIR / (
        f"pen_{instance_id:02d}_mask.png"
    )

    if not crop_path.exists():
        raise FileNotFoundError(crop_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    image = cv2.imread(str(crop_path))

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise ValueError("Invalid reference image.")

    if image.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions differ.")

    if np.count_nonzero(mask) == 0:
        raise ValueError("Reference mask is empty.")

    safe_name = "".join(
        c if c.isalnum() else "_"
        for c in category.lower()
    )

    category_dir = REFERENCE_DIR / safe_name

    category_dir.mkdir(
        parents=True, exist_ok=True
    )

    reference_name = f"reference_{instance_id:02d}"

    destination_image = (
        category_dir / f"{reference_name}.png"
    )

    destination_mask = (
        category_dir / f"{reference_name}_mask.png"
    )

    shutil.copy2(crop_path, destination_image)
    shutil.copy2(mask_path, destination_mask)

    metadata = {
        "category": category,
        "instance_id": instance_id,
        "image": str(destination_image),
        "mask": str(destination_mask),
        "source": "pens_normal.jpg"
    }

    metadata_path = (
        category_dir / f"{reference_name}.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print(
        f"Registered {category}: "
        f"instance {instance_id:02d}"
    )

    return metadata


def load_references():

    references = []

    for metadata_path in sorted(
        REFERENCE_DIR.rglob("reference_*.json")
    ):

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        image = cv2.imread(metadata["image"])

        mask = cv2.imread(
            metadata["mask"],
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise ValueError(
                f"Invalid reference: {metadata_path}"
            )

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Reference dimensions differ: "
                f"{metadata_path}"
            )

        if np.count_nonzero(mask) == 0:
            raise ValueError(
                f"Empty reference mask: {metadata_path}"
            )

        references.append({
            **metadata,
            "image_data": image,
            "mask_data": mask
        })

    return references


def main():

    parser = argparse.ArgumentParser(
        description="Register visual object references"
    )

    parser.add_argument(
        "--category",
        type=str
    )

    parser.add_argument(
        "--id",
        type=int
    )

    parser.add_argument(
        "--list",
        action="store_true"
    )

    args = parser.parse_args()

    if args.list:

        references = load_references()

        print("=" * 50)
        print("REGISTERED REFERENCES")
        print("=" * 50)

        for reference in references:
            print(
                f"{reference['category']} | "
                f"Instance {reference['instance_id']:02d}"
            )

        print(
            f"Total references: {len(references)}"
        )

    elif args.category and args.id is not None:

        register_reference(
            args.category,
            args.id
        )

    else:
        parser.error(
            "Provide --category and --id, or --list"
        )


if __name__ == "__main__":
    main()