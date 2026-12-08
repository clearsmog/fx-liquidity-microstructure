"""Bundle the analysis functions from futures.py with qc/driver.py into one paste-able
notebook cell, qc/6e_notebook.py. QuantConnect runs it without installing this package.

uv run python qc/build.py
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src/fx_liquidity_microstructure/futures.py"
KEEP = {"split_qc_ticks", "lee_ready", "markouts", "size_bucket", "decomposition", "kyle_lambda", "HORIZONS_S"}


def main() -> None:
    src = SRC.read_text()
    tree = ast.parse(src)
    chunks = []
    for node in tree.body:
        name = getattr(node, "name", None) or (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
        )
        if name in KEEP:
            chunks.append(ast.get_source_segment(src, node))
    header = "# Built by qc/build.py from src/fx_liquidity_microstructure/futures.py and qc/driver.py. Do not edit.\n"
    body = "import numpy as np\nimport pandas as pd\nfrom datetime import timedelta\n\n" + "\n\n\n".join(chunks)
    out = ROOT / "qc/6e_notebook.py"
    out.write_text(header + body + "\n\n\n" + (ROOT / "qc/driver.py").read_text())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
