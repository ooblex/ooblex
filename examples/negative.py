"""Run with python examples/negative.py INPUT_ID OUTPUT_ID."""

import os
import sys

from ooblex import VideoProcessor


def process(frame):
    # Replace this line with your own OpenCV operation or model.
    return 255 - frame


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    VideoProcessor(sys.argv[1], sys.argv[2], process, password=os.getenv("OOBLEX_PASSWORD")).run()
