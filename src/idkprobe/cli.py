"""Command line. Model-loading commands are meant to run through the shared heavy queue."""

import argparse
import logging
import sys

MODELS = ("qwen2.5-0.5b", "qwen2.5-1.5b")
AGAIN = 3  # exit code: capture stopped at its time limit, run it again to continue


def _freeze(_: argparse.Namespace) -> int:
    from idkprobe.build import build_all
    from idkprobe.freeze import freeze

    print(f"frozen: {freeze(build_all())}")
    return 0


def _capture(args: argparse.Namespace) -> int:
    from idkprobe.capture import capture
    from idkprobe.freeze import load_frozen
    from idkprobe.mlx_reader import MLXReader

    questions = load_frozen()
    progress = capture(MLXReader.load(args.model), questions, args.minutes)
    print(f"{args.model}: {progress.done}/{progress.total} (+{progress.this_chunk})")
    return 0 if progress.finished else AGAIN


def _analyse(args: argparse.Namespace) -> int:
    from idkprobe.analysis import analyse_model

    for model in args.models:
        path = analyse_model(model)
        print(f"{model}: {path if path else 'no captured rows yet'}")
    return 0


def _report(_: argparse.Namespace) -> int:
    from idkprobe.report import write_report

    for path in write_report(MODELS):
        print(f"wrote {path}")
    return 0


def _demo(args: argparse.Namespace) -> int:
    from idkprobe.demo import replay

    print(replay(args.model, args.count))
    return 0


def _ask(args: argparse.Namespace) -> int:
    from idkprobe.demo import ask_live

    print(ask_live(args.model, args.question))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="idkprobe", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze", help="build the questions, assign splits, record the hash")
    cap = sub.add_parser("capture", help="answer questions and store hidden states (resumable)")
    cap.add_argument("--model", choices=MODELS, required=True)
    cap.add_argument("--minutes", type=float, default=6.5)
    ana = sub.add_parser("analyse", help="fit probes and baselines on stored readings")
    ana.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    sub.add_parser("report", help="rebuild results/RESULTS.md and the README table")
    demo = sub.add_parser("demo", help="replay the gate on stored test answers (offline)")
    demo.add_argument("--model", choices=MODELS, default=MODELS[0])
    demo.add_argument("--count", type=int, default=8)
    ask = sub.add_parser("ask", help="score one question with the saved probe (loads the model)")
    ask.add_argument("--model", choices=MODELS, default=MODELS[0])
    ask.add_argument("question")
    args = parser.parse_args(argv)
    handlers = {
        "freeze": _freeze,
        "capture": _capture,
        "analyse": _analyse,
        "report": _report,
        "demo": _demo,
        "ask": _ask,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
