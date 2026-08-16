"""python -m research_api"""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run(
        "research_api.server:app",
        host="127.0.0.1",
        port=8787,
        reload=False,
    )


if __name__ == "__main__":
    main()
