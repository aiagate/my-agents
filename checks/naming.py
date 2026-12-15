from pathlib import Path


def test_path_errors() -> list[str]:
    errors = []
    for test in sorted(Path("tests").rglob("*.py")):
        if test.is_relative_to("tests/e2e"):
            continue
        if test.name.startswith("test_"):
            module = test.relative_to("tests").with_name(test.name.removeprefix("test_"))
            source = Path("src/my_agents") / module
            if not source.is_file():
                errors.append(f"{test} has no matching source file at {source}")
        elif test.name.endswith("_test.py"):
            errors.append(f"{test} must use the test_<module>.py naming convention")
    return errors
