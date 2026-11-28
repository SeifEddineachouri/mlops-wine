import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Parcours MLOps Wine")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Racine du projet")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "prepare", "train", "simulate"):
        commands.add_parser(name)
    for name in ("promote", "activate", "evaluate", "monitor"):
        command = commands.add_parser(name)
        command.add_argument("--version", required=True)
        if name == "monitor":
            command.add_argument("--batch", type=Path, required=True)
    commands.add_parser("extend").add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    from wine_mlops import data, monitor, release, train

    handlers = {
        "ingest": data.ingest, "prepare": data.prepare, "train": train.train,
        "simulate": monitor.simulate, "promote": release.promote, "activate": release.activate,
        "evaluate": release.evaluate, "monitor": monitor.monitor, "extend": data.extend,
    }
    arguments = [root]
    if hasattr(args, "version"):
        arguments.append(args.version)
    if hasattr(args, "batch"):
        arguments.append(root / args.batch)
    try:
        result = handlers[args.command](*arguments)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{args.command} : {error}\n")
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
