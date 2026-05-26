"""CLI entry point: `python -m audio_pipeline <audio-file>`.

Loads the OpenAI client from OPENAI_API_KEY, runs the iterative search, and
prints the winning config + transcript to stdout. Per-candidate scores go to
stderr at INFO level.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .api_client import WhisperClient
from .optimizer import clean_and_transcribe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m audio_pipeline",
        description="Iteratively clean and transcribe an audio file via OpenAI Whisper.",
    )
    parser.add_argument("audio_file", help="Path to the input audio file.")
    parser.add_argument(
        "--language",
        default=None,
        help="ISO language code (e.g. 'en'). Defaults to auto-detect.",
    )
    parser.add_argument(
        "--segment-threshold",
        type=float,
        default=600.0,
        help="Files longer than this (seconds) are processed in chunks.",
    )
    parser.add_argument(
        "--segment-length",
        type=float,
        default=300.0,
        help="Chunk length in seconds for long files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a JSON object with the full optimization detail.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Log per-candidate scores to stderr.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help=(
            "After picking the base winner, recursively stack refinement "
            "filters (declick, declip, afftdn-track, anlmdn, dynaudnorm, "
            "loudnorm) and keep whichever stack improves the score by more "
            "than --min-improvement."
        ),
    )
    parser.add_argument(
        "--max-recursion-depth",
        type=int,
        default=3,
        help="Max recursion depth for --recursive (default: 3).",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.02,
        help=(
            "Minimum composite-score gain required to accept a refinement "
            "step (default: 0.02)."
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )

    client = WhisperClient()
    result = clean_and_transcribe(
        args.audio_file,
        client=client,
        language=args.language,
        segment_threshold_sec=args.segment_threshold,
        segment_length_sec=args.segment_length,
        recursive=args.recursive,
        max_recursion_depth=args.max_recursion_depth,
        min_improvement=args.min_improvement,
    )

    if args.json:
        payload = {
            "winning_config": result.winning_config,
            "score": {
                "composite": result.score.composite,
                "mean_logprob": result.score.mean_logprob,
                "mean_no_speech": result.score.mean_no_speech,
                "max_compression": result.score.max_compression,
                "bad_segments": result.score.bad_segment_count,
                "total_segments": result.score.total_segments,
            },
            "language": result.language,
            "duration": result.duration,
            "text": result.text,
            "per_candidate": [
                {
                    "config": c.config_name,
                    "composite": c.score.composite,
                    "bad_segments": c.score.bad_segment_count,
                }
                for c in result.per_candidate
            ],
            "per_chunk": [
                {
                    "index": c.chunk_index,
                    "config": c.winning_config,
                    "composite": c.score.composite,
                }
                for c in result.per_chunk
            ],
            "refinement_history": [
                {
                    "depth": step.depth,
                    "config": step.config_name,
                    "composite": step.score.composite,
                    "mean_logprob": step.score.mean_logprob,
                    "mean_no_speech": step.score.mean_no_speech,
                    "accepted": step.accepted,
                }
                for step in result.refinement_history
            ],
        }
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"# winning config: {result.winning_config}", file=sys.stderr)
        print(f"# composite score: {result.score.composite:.3f}", file=sys.stderr)
        print(
            f"# mean_logprob={result.score.mean_logprob:.3f} "
            f"mean_no_speech={result.score.mean_no_speech:.3f} "
            f"max_compression={result.score.max_compression:.2f} "
            f"bad_segments={result.score.bad_segment_count}/{result.score.total_segments}",
            file=sys.stderr,
        )
        print("# ranked candidates:", file=sys.stderr)
        for i, c in enumerate(result.per_candidate, start=1):
            print(
                f"#  {i:>2}. {c.config_name:<28} "
                f"score={c.score.composite:+.3f} "
                f"logprob={c.score.mean_logprob:+.3f} "
                f"no_speech={c.score.mean_no_speech:.3f} "
                f"bad={c.score.bad_segment_count}/{c.score.total_segments}",
                file=sys.stderr,
            )
        if result.refinement_history:
            print("# recursive refinement history:", file=sys.stderr)
            for step in result.refinement_history:
                marker = "✓" if step.accepted else " "
                print(
                    f"#  [{marker}] depth={step.depth} {step.config_name:<40} "
                    f"score={step.score.composite:+.3f} "
                    f"logprob={step.score.mean_logprob:+.3f} "
                    f"no_speech={step.score.mean_no_speech:.3f}",
                    file=sys.stderr,
                )
        sys.stdout.write(result.text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
