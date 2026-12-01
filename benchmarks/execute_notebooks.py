"""Execute authored notebook code sequentially and preserve genuine text output.

This deliberately small CPU runner needs no Jupyter dependency. Only run notebooks
you trust: their Python code executes with the invoking user's permissions.
"""

import argparse
import contextlib
import io
import json
import platform
from pathlib import Path


def execute(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    scope = {"__name__": "__main__"}
    count = 0
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            exec(compile("".join(cell["source"]), str(path), "exec"), scope)  # noqa: S102 - explicit trusted-notebook runner
        cell["execution_count"] = count
        cell["outputs"] = (
            [
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": output.getvalue().splitlines(True),
                }
            ]
            if output.getvalue()
            else []
        )
    document["metadata"]["execution_method"] = (
        "Trusted sequential Python execution with captured stdout; no Jupyter kernel protocol."
    )
    document["metadata"]["language_info"] = {"name": "python", "version": platform.python_version()}
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {count} code cells executed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebooks", nargs="+", type=Path)
    args = parser.parse_args()
    for notebook in args.notebooks:
        execute(notebook)
