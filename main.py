#!/usr/bin/env python3
"""CLI entry point for TRT Radyo Analyzer."""

# CRITICAL: Set environment variables BEFORE any imports
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Allow PyTorch to use GPU too

import warnings
warnings.filterwarnings('ignore')

import argparse
import sys
from pathlib import Path

from src.trt_radyo import transcribe_from_file, ask_openai
from src.trt_radyo.config import OUTPUT_DIR


def main():
    """Main CLI entry point for transcribing and analyzing Turkish radio programs."""
    parser = argparse.ArgumentParser(
        description="Analyze Turkish radio programs - transcribe speech and identify music",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transcribe only
  python main.py data/short.aac

  # Transcribe and analyze with LLM
  python main.py data/short.aac --analyze

  # Use CPU instead of GPU
  python main.py data/short.aac --device cpu

  # Clean up segment files after transcription
  python main.py data/short.aac --cleanup

  # Custom output directory
  python main.py data/short.aac --output-dir my_results

  # Save final analysis to file
  python main.py data/short.aac --analyze --save results.txt
        """
    )

    parser.add_argument(
        "audio_file",
        type=str,
        help="Path to audio file (AAC, MP3, WAV, etc.)"
    )

    parser.add_argument(
        "-a", "--analyze",
        action="store_true",
        help="Run LLM analysis to identify music and summarize content"
    )

    parser.add_argument(
        "-m", "--model",
        type=str,
        default="gpt-5-nano",
        help="LLM model to use for analysis (default: gpt-5-nano)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR,
        help=f"Directory for output files (default: {OUTPUT_DIR})"
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device to use for transcription (default: auto)"
    )

    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete intermediate audio segment files after transcription"
    )

    parser.add_argument(
        "--save",
        type=str,
        help="Save final output to file instead of printing to stdout"
    )

    args = parser.parse_args()

    # Validate audio file exists
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {args.audio_file}", file=sys.stderr)
        sys.exit(1)

    # Determine device
    device = None if args.device == "auto" else args.device

    try:
        # Step 1: Transcribe audio
        print("=" * 80)
        print("TRT RADYO ANALYZER")
        print("=" * 80)

        transcripts = transcribe_from_file(
            str(audio_path),
            output_dir=args.output_dir,
            cleanup=args.cleanup,
            device=device
        )

        # Format transcripts
        full_transcript = "\n".join(transcripts)
        output_lines = [
            "\n" + "=" * 80,
            "TRANSCRIPTION RESULTS",
            "=" * 80,
            full_transcript
        ]

        # Step 2: Run LLM analysis if requested
        if args.analyze:
            print("\n" + "=" * 80)
            print("RUNNING LLM ANALYSIS")
            print("=" * 80)
            print(f"Using model: {args.model}")

            try:
                analysis = ask_openai(full_transcript, model_name=args.model)
                output_lines.extend([
                    "\n" + "=" * 80,
                    "LLM ANALYSIS",
                    "=" * 80,
                    analysis
                ])
            except Exception as e:
                error_msg = f"\nWarning: LLM analysis failed: {e}"
                print(error_msg, file=sys.stderr)
                output_lines.append(error_msg)

        # Output results
        output_text = "\n".join(output_lines)

        if args.save:
            output_file = Path(args.save)
            output_file.write_text(output_text, encoding="utf-8")
            print(f"\n✓ Results saved to: {args.save}")
        else:
            print(output_text)

        print("\n" + "=" * 80)
        print("✓ COMPLETE")
        print("=" * 80)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
