"""Command-line interface for collection, preparation and training."""
import argparse

from .collect import collect_fastf1, collect_jolpica, collect_openf1, write_collection_manifest
from .config import CANONICAL_DATA
from .model import train_model
from .prepare import prepare_data


def main():
    parser = argparse.ArgumentParser(prog="pitwall", description="PitWall AI F1 strategy pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect", help="download public F1 data")
    collect.add_argument("--source", choices=("fastf1", "openf1", "jolpica"), required=True)
    collect.add_argument("--seasons", nargs="+", type=int, default=[])
    collect.add_argument("--session-key", type=int)
    sub.add_parser("prepare", help="combine raw timing into canonical lap table")
    train = sub.add_parser("train", help="compare and train pace models")
    train.add_argument("--data", default=str(CANONICAL_DATA))
    args = parser.parse_args()
    if args.command == "collect":
        if args.source == "openf1":
            if args.session_key is None:
                parser.error("--session-key is required for OpenF1")
            rows = collect_openf1(args.session_key)
        elif args.source == "fastf1":
            rows = collect_fastf1(args.seasons)
        else:
            rows = collect_jolpica(args.seasons)
        write_collection_manifest(args.source, {"seasons": args.seasons, "session_key": args.session_key, "rows": rows})
    elif args.command == "prepare":
        frame = prepare_data()
        print(f"Prepared {len(frame):,} rows → {CANONICAL_DATA}")
    elif args.command == "train":
        import json
        from pathlib import Path
        print(json.dumps(train_model(Path(args.data)), indent=2))


if __name__ == "__main__":
    main()
