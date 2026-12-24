"""Both examples of the README, run exactly as they are printed there, with the published weights.

CI also runs this file alone after the README's install command, with the newest version of every package.
"""
import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), flags=re.S)


@pytest.mark.parametrize("code", EXAMPLES, ids=[f"example {i + 1}" for i in range(len(EXAMPLES))])
def test_the_example_prints_what_the_readme_says(code, monkeypatch):
    monkeypatch.chdir(ROOT)
    expected = [line.removeprefix("# ") for line in code.splitlines() if line.startswith("# ")]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "README.md", "exec"), {})
    assert expected and printed.getvalue().splitlines() == expected


def test_the_readme_has_two_examples():
    assert len(EXAMPLES) == 2
