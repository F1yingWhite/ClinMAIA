import argparse
import importlib
import sys

COMMANDS = {
    "train": "training",
    "balance": "data",
    "infer": "inference",
    "generate": "generation",
    "generate-lora": "generation_lora",
    "evaluate": "evaluation",
    "continuous": "continuous",
    "demo": "demo",
}
SERVERS = {
    "transformer": "servers.transformer_server",
    "metrics": "servers.metrics_server",
    "continuous": "servers.continuous_server",
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="clinmaia text", description=__doc__)
    parser.add_argument("command", choices=[*COMMANDS, "server"])
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return 0

    command = args[0]
    if command == "server":
        server_parser = argparse.ArgumentParser(prog="clinmaia text server")
        server_parser.add_argument("service", choices=SERVERS)
        options = server_parser.parse_args(args[1:])
        module_name = SERVERS[options.service]
        remaining = []
    elif command in COMMANDS:
        module_name = COMMANDS[command]
        remaining = args[1:]
    else:
        parser.error(f"Unknown command: {command}")

    module = importlib.import_module(f"clinmaia.text.{module_name}")
    original_argv = sys.argv
    try:
        sys.argv = [f"clinmaia text {command}", *remaining]
        result = module.main()
    finally:
        sys.argv = original_argv
    return result if isinstance(result, int) else 0
