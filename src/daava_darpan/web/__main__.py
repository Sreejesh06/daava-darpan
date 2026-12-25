"""Run the web app.

python -m daava_darpan.web                      # sample families, read from answer keys
python -m daava_darpan.web --recordings F.jsonl # replay recorded Patram reads
python -m daava_darpan.web --live --recordings F.jsonl  # read with Patram on a GPU
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from .app import SAMPLE_COUNT, SAMPLE_SEED, Checker, SampleLibrary
from .server import serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the Daava-Darpan web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path(tempfile.gettempdir())
        / f"daava-darpan-samples-s{SAMPLE_SEED}-n{SAMPLE_COUNT}",
        help="folder for the synthetic sample families (generated if empty)",
    )
    parser.add_argument("--recordings", type=Path, help="recorded Patram outputs to replay")
    parser.add_argument("--live", action="store_true", help="read pages with Patram (GPU)")
    parser.add_argument("--quant", choices=("nf4", "int8", "fp16"), default="nf4")
    args = parser.parse_args(argv)

    if args.live and args.recordings is None:
        print("--live needs --recordings FILE.jsonl to save what the model read", file=sys.stderr)
        return 1
    if args.recordings is not None and not args.live and not args.recordings.is_file():
        print(f"recordings file not found: {args.recordings}", file=sys.stderr)
        return 1

    live = None
    if args.live:
        from ..reader import PatramBackend, RecordingBackend, RecordingStore

        store = RecordingStore(args.recordings, tag=f"patram-{args.quant}")
        live = RecordingBackend(PatramBackend(quant=args.quant), store)

    samples = SampleLibrary(args.samples)
    print("Preparing sample families...", flush=True)
    samples.ensure()
    server = serve(Checker(samples, args.recordings, live), args.host, args.port)
    print(f"Daava-Darpan is running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
