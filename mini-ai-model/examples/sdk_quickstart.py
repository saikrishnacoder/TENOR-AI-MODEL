"""Run the MIE SDK end to end, with no REST API or frontend involved.

Usage (from the repository root, after installing the package)::

    python examples/sdk_quickstart.py
    python examples/sdk_quickstart.py --model default --max-tokens 128 --stream

The script needs the model installed locally (``mie models download <id>``).
It never downloads anything itself and never fabricates output: a missing
runtime or model is reported and the exit code is 1.
"""

from __future__ import annotations

import argparse
import sys

from mie import MIEEngine, MieError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MIE SDK quickstart")
    parser.add_argument("--model", default="default", help="model id, or 'default'")
    parser.add_argument("--prompt", default="Explain artificial intelligence in two sentences.")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--stream", action="store_true", help="stream tokens instead of one shot")
    args = parser.parse_args(argv)

    try:
        with MIEEngine() as engine:
            model = engine.load_model(args.model)
            print(f"loaded {model.model_id} on {model.device} ({model.state})")

            if args.stream:
                collected = []
                for event in engine.stream(args.prompt, max_tokens=args.max_tokens):
                    if event.delta:
                        print(event.delta, end="", flush=True)
                        collected.append(event.delta)
                    if event.done:
                        print()
                        if event.stats is not None:
                            print(
                                f"[{event.stats.completion_tokens} tokens, "
                                f"{event.stats.duration_ms:.0f} ms, "
                                f"{event.stats.tokens_per_second:.1f} tok/s]"
                            )
                return 0 if collected else 1

            response = engine.generate(args.prompt, max_tokens=args.max_tokens)
            print(response.text)
            print(
                f"[{response.model_id} | {response.finish_reason} | "
                f"{response.stats.completion_tokens} tokens | "
                f"{response.stats.duration_ms:.0f} ms]"
            )
            status = engine.status()
            print(f"backend={status.backend} device={response.device} model_dir={status.model_dir}")
            return 0
    except MieError as exc:
        print(f"MIE error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
