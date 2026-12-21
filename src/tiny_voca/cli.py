"""Unified command-line entry points for local and socket inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _text(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    return args.text_file.read_text(encoding="utf-8")


def _add_text_source(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to synthesize")
    source.add_argument("--text-file", type=Path, help="Read UTF-8 text from a file")


def _add_synthesis_options(parser: argparse.ArgumentParser, *, socket_mode: bool) -> None:
    parser.add_argument("--voice", help="Voice name, defaulting to the first checkpoint voice")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0)
    parser.add_argument("--pitch-range", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--peak", type=float, default=0.99,
                        help="Whole-clip peak limit, or use --raw for model output")
    parser.add_argument("--raw", action="store_true", help="Do not apply the 0.99 peak limit")
    if socket_mode:
        parser.add_argument("--session", help="Persist synthesis defaults for later requests")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tiny-voca", description="Small Mandarin text-to-speech inference tools")
    commands = parser.add_subparsers(dest="command", required=True)

    speak = commands.add_parser("speak", help="Synthesize text locally or through a Unix daemon")
    backend = speak.add_mutually_exclusive_group(required=True)
    backend.add_argument("--checkpoint", type=Path, help="Load this checkpoint in the current process")
    backend.add_argument("--socket", type=Path, help="Use an already running Unix daemon")
    _add_text_source(speak)
    speak.add_argument("--output", type=Path, required=True, help="Output WAV path")
    speak.add_argument("--device", default="cpu")
    speak.add_argument("--frontend", help="Optional front-end override")
    speak.add_argument("--allow-frontend-mismatch", action="store_true")
    speak.add_argument("--timeout", type=float, default=120.0, help="Socket response timeout in seconds")
    _add_synthesis_options(speak, socket_mode=True)

    serve = commands.add_parser("serve", help="Keep a checkpoint loaded behind a Unix socket")
    serve.add_argument("--checkpoint", type=Path, required=True)
    serve.add_argument("--socket", type=Path, required=True)
    serve.add_argument("--device", default="cpu")
    serve.add_argument("--frontend")
    serve.add_argument("--allow-frontend-mismatch", action="store_true")

    info = commands.add_parser("info", help="Inspect a local checkpoint or a running daemon")
    info_backend = info.add_mutually_exclusive_group(required=True)
    info_backend.add_argument("--checkpoint", type=Path)
    info_backend.add_argument("--socket", type=Path)
    info.add_argument("--device", default="cpu")
    info.add_argument("--frontend")
    info.add_argument("--timeout", type=float, default=120.0)

    return parser


def _request_options(args: argparse.Namespace) -> dict[str, Any]:
    return {"voice": args.voice, "speed": args.speed, "pitch_shift": args.pitch_shift,
            "pitch_range": args.pitch_range, "seed": args.seed,
            "peak": None if args.raw else args.peak,
            **({"session": args.session} if args.session is not None else {})}


def _speak_local(args: argparse.Namespace, text: str) -> int:
    from .runtime import InferenceEngine

    engine = InferenceEngine(args.checkpoint, device=args.device, frontend=args.frontend,
                             allow_frontend_mismatch=args.allow_frontend_mismatch)
    result = engine.speak(text, voice=args.voice, speed=args.speed, pitch_shift=args.pitch_shift,
                          pitch_range=args.pitch_range, seed=args.seed,
                          peak=None if args.raw else args.peak)
    result.write(args.output)
    print(json.dumps({"output": str(args.output), "sample_rate": result.sample_rate,
                      "duration": result.duration, "utterances": len(result.phonemes)}, ensure_ascii=False))
    return 0


def _speak_socket(args: argparse.Namespace, text: str) -> int:
    from .daemon import UnixClient

    options = _request_options(args)
    session = options.pop("session", None)
    if session is not None:
        options["session"] = session
    with UnixClient(args.socket, timeout=args.timeout) as client:
        response = client.call({"action": "speak", "text": text, **options})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import base64
    args.output.write_bytes(base64.b64decode(response["audio"]))
    print(json.dumps({"output": str(args.output), "sample_rate": response["sample_rate"],
                      "duration": response["duration"], "utterances": response["utterances"]}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "speak":
            return _speak_local(args, _text(parser, args)) if args.checkpoint else _speak_socket(args, _text(parser, args))
        if args.command == "serve":
            from .daemon import serve
            from .runtime import InferenceEngine
            engine = InferenceEngine(args.checkpoint, device=args.device, frontend=args.frontend,
                                     allow_frontend_mismatch=args.allow_frontend_mismatch)
            print(f"tiny-voca daemon listening on {args.socket}", flush=True)
            serve(engine, args.socket)
            return 0
        if args.command == "info":
            if args.socket:
                from .daemon import UnixClient
                with UnixClient(args.socket, timeout=args.timeout) as client:
                    payload = client.info()
            else:
                from .runtime import InferenceEngine
                payload = InferenceEngine(args.checkpoint, device=args.device, frontend=args.frontend).info()
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"tiny-voca: {error}\n")
    return 2


def client_main(argv: list[str] | None = None) -> int:
    """Convenience entry point whose arguments are implicitly ``speak --socket``."""
    values = list(sys.argv[1:] if argv is None else argv)
    if values in (["--help"], ["-h"]):
        return main(["speak", "--help"])
    return main(["speak", "--socket", *values])


def legacy_speak_main() -> int:
    """Compatibility entry point for ``tiny-voca-speak`` with auto language selection."""
    # Keep the established flags and help text while routing through the deep
    # engine interface. This also detects a Mandarin checkpoint before import.
    argv = sys.argv[1:]
    if "--checkpoint" not in argv:
        return main(["speak", *argv])
    parser = argparse.ArgumentParser(prog="tiny-voca-speak", description="Generate speech from a tiny-voca checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path)
    parser.add_argument("--voice")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0)
    parser.add_argument("--pitch-range", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frontend")
    parser.add_argument("--allow-frontend-mismatch", action="store_true")
    args = parser.parse_args(argv)
    try:
        from .runtime import InferenceEngine
        text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
        result = InferenceEngine(args.checkpoint, device=args.device, frontend=args.frontend,
                                 allow_frontend_mismatch=args.allow_frontend_mismatch).speak(
                                     text, voice=args.voice, speed=args.speed,
                                     pitch_shift=args.pitch_shift, pitch_range=args.pitch_range, seed=args.seed)
        result.write(args.output)
        for phones in result.phonemes:
            print(phones)
        print(f"Saved {result.duration:.2f}s in {len(result.phonemes)} utterance{'s' if len(result.phonemes) != 1 else ''}")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"tiny-voca: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
