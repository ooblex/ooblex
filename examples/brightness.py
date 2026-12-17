"""Run these commands in separate terminals.

python examples/brightness.py INPUT_ID OUTPUT_ID
python examples/brightness.py OUTPUT_ID
"""

import asyncio
import os
import sys

from vdoninja import StreamNotYetAvailable, VDONinja

from ooblex import VideoProcessor


def brightness(frame):
    # Sample every eighth pixel. Convert NumPy scalars to JSON-friendly values.
    return {"brightness": round(float(frame[::8, ::8].mean()) / 255, 3)}


async def watch(stream_id, password):
    viewer = VDONinja(password=password)
    viewer.on("dataReceived", lambda event: print(event.data, flush=True))
    await viewer.connect()
    try:
        try:
            await viewer.view(stream_id, audio=False, video=False)
        except StreamNotYetAvailable:
            print("Waiting for the processor")
        await asyncio.Event().wait()
    finally:
        await viewer.disconnect()


if __name__ == "__main__":
    password = os.getenv("OOBLEX_PASSWORD")
    if len(sys.argv) == 3:
        VideoProcessor(sys.argv[1], sys.argv[2], brightness, data_only=True,
                       password=password).run()
    elif len(sys.argv) == 2:
        try:
            asyncio.run(watch(sys.argv[1], password))
        except KeyboardInterrupt:
            pass
    else:
        raise SystemExit(__doc__)
