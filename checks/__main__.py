import subprocess
import sys

from .naming import test_path_errors


def main() -> int:
    errors = test_path_errors()
    for error in errors:
        print(error, file=sys.stderr)

    failed = bool(errors)
    for command in (["ruff", "check"], ["ruff", "format", "--check"], ["ty", "check"]):
        if subprocess.run(command).returncode:
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
