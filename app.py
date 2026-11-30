"""
MoodRAG command line app.

Examples:
    python app.py "Love sitting in traffic for two hours"
    python app.py --json "dis food slaps fr"
    python app.py --engine claude "nervous about the interview but kinda excited"
    python app.py            # interactive mode
"""

import argparse
import json
import sys

from moodrag.pipeline import MoodPipeline, configure_logging


def render(result) -> str:
    lines = [f'Input:      "{result.text}"']
    if result.suggested_label and result.suggested_label != result.label:
        lines.append(f"Label:      {result.label}  (model suggested: {result.suggested_label})")
    else:
        lines.append(f"Label:      {result.label}")
    lines.append(f"Confidence: {result.confidence:.2f}")
    lines.append(f"Engine:     {result.engine}")
    if result.fallback_reason:
        lines.append(f"Fallback:   {result.fallback_reason}")
    lines.append(f"Why:        {result.rationale}")
    if result.evidence:
        lines.append("Evidence:")
        for e in result.evidence:
            mark = "*" if e["cited"] else " "
            lines.append(f'  {mark} [{e["id"]}] "{e["text"]}" -> {e["label"]} (sim {e["similarity"]:.2f})')
    if result.glossary_terms:
        lines.append(f"Glossary:   {', '.join(result.glossary_terms)}")
    if result.flags:
        lines.append(f"Flags:      {', '.join(result.flags)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Classify the mood of a short post with retrieval + guardrails.")
    parser.add_argument("text", nargs="*", help="post to classify (omit for interactive mode)")
    parser.add_argument("--engine", choices=["auto", "claude", "local"], default="auto",
                        help="auto uses Claude when an API key is set, otherwise the local evidence engine")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--verbose", action="store_true", help="also print log lines to the terminal")
    args = parser.parse_args(argv)

    configure_logging(verbose=args.verbose)
    pipeline = MoodPipeline(engine=args.engine)

    def show(text: str) -> None:
        result = pipeline.analyze(text)
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) if args.json else render(result))

    if args.text:
        show(" ".join(args.text))
        return 0

    print(f"MoodRAG interactive mode (engine: {pipeline.primary.name}). Empty line to quit.")
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("> "), ""):
        line = line.rstrip("\n")
        if not line and sys.stdin.isatty():
            break
        show(line)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
