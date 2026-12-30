"""python -m chiku_support app              open the tool in a browser
python -m chiku_support score FILE FORM    score one EDF file with the answers in a JSON file"""

import argparse
import json
import sys
from pathlib import Path

from . import app, decision, signals


def main():
    parser = argparse.ArgumentParser(
        prog="python -m chiku_support", description="Research use only."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    page = commands.add_parser("app", help="start the web page on this computer")
    page.add_argument("--port", type=int, default=8765)
    one = commands.add_parser("score", help="score one recording and print the result")
    one.add_argument("edf", type=Path)
    one.add_argument("form", type=Path, help="answers as JSON, see examples/answers.json")
    args = parser.parse_args()
    if args.command == "app":
        return app.serve(args.port)
    try:
        form = json.loads(args.form.read_text())
        result = decision.report(*decision.load(), form, signals.features(args.edf))
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"The answers could not be read: {e}")
    except signals.Problem as e:
        sys.exit(str(e))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
