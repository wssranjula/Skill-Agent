"""Entry point: start the Skill Orchestrator HTTP API.

    python main.py                         # http://0.0.0.0:8000  (docs at /docs)

Environment:
    HOST    bind address        (default 0.0.0.0)
    PORT    listen port         (default 8000)
    RELOAD  auto-reload on code changes: 1/true/yes (default off)

The FastAPI app itself lives in server.py; the interactive terminal chat is cli.py.
"""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    main()
