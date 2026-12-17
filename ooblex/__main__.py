import argparse
import logging
import os
import secrets

from vdoninja import DEFAULT_HOST, VDONinjaError

from . import VideoProcessor


def main():
    parser = argparse.ArgumentParser(description="Run a live VDO.Ninja video effect.")
    parser.add_argument("--view", help="input stream ID (default: random)")
    parser.add_argument("--push", help="processed stream ID (default: random)")
    parser.add_argument("--effect", choices=["mirror", "night"], default="mirror")
    parser.add_argument("--host", default=DEFAULT_HOST, help="signaling WebSocket URL")
    parser.add_argument("--lan", action="store_true", help="disable hosted STUN and TURN")
    parser.add_argument(
        "--password",
        default=os.getenv("OOBLEX_PASSWORD"),
        help="shared stream password (default: OOBLEX_PASSWORD)",
    )
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("ooblex").setLevel(logging.INFO)

    def mirror(frame):
        return frame[:, ::-1]

    process = mirror
    if args.effect == "night":
        try:
            from .night import Night
        except ImportError:
            parser.error("Install the night effect with pip install '.[gpu]'")
        process = Night()

    try:
        processor = VideoProcessor(
            args.view if args.view is not None else secrets.token_hex(8),
            args.push if args.push is not None else secrets.token_hex(8),
            process,
            password=args.password,
            host=args.host,
            lan=args.lan,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.host == DEFAULT_HOST:
        suffix = "&password" if args.password else ""
        print(f"Camera  https://vdo.ninja/?push={processor.source}&noaudio{suffix}")
        print(f"Viewer  https://vdo.ninja/?view={processor.output}{suffix}", flush=True)
    else:
        print(f"Camera stream ID  {processor.source}")
        print(f"Viewer stream ID  {processor.output}", flush=True)
    try:
        processor.run()
    except (OSError, VDONinjaError) as exc:
        parser.exit(1, f"ooblex: {exc}\n")


if __name__ == "__main__":
    main()
