import argparse

from .config import Config
from .pipeline import process
from .motion_utils import MotionConfig


def main():
    parser = argparse.ArgumentParser(description="Guardex EdgeVision conveyor counting")
    for name in ("input","calibration","output"):
        parser.add_argument("--"+name,required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--display", action="store_true")
    group.add_argument("--headless",action="store_true")
    parser.add_argument("--max-frames",type=int)
    parser.add_argument("--config")
    parser.add_argument("--events-output")
    parser.add_argument("--speed-config")
    parser.add_argument("--show-motion",action="store_true")
    parser.add_argument("--metrics-output")
    parser.add_argument("--operational-events-output")
    args = parser.parse_args()
    print(process(args.input,args.calibration,args.output,Config.load(args.config),
                  args.events_output,args.display,args.max_frames,
                  motion=MotionConfig.load(args.speed_config),show_motion=args.show_motion,
                  metrics_output=args.metrics_output,operational_output=args.operational_events_output))


if __name__ == "__main__":
    main()

