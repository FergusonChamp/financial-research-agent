"""启动 LangGraph RAG（FastAPI + 静态页）。

用法（项目根目录）:
  pip install -e ".[web,retrieval,workflow,dev]"
  python scripts/run_app.py

浏览器: http://localhost:8000
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> int:
    try:
        import uvicorn
    except ImportError as exc:
        print(
            '缺少 uvicorn。请执行: pip install -e ".[web]"',
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    uvicorn.run(
        "rag_app.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(SRC / "rag_app")],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
