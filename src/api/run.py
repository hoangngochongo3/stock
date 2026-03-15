"""
Run the Factors API server (PROD entrypoint).

Usage:
  python -m src.api.run
  python -m src.api.run --host 0.0.0.0 --port 8000

Environment:
  STOCK_ANALYSIS_CONFIG  Optional path to config.yaml (e.g. /etc/stock_analysis/config.yaml)
  HOST                   Host to bind (default 0.0.0.0)
  PORT                   Port (default 8000)
"""
import os
import sys

# Ensure project root is on path when run as python -m src.api.run
if __name__ == "__main__":
    project_root = __file__
    for _ in range(3):  # src/api/run.py -> project root
        project_root = os.path.dirname(project_root)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        reload=os.environ.get("RELOAD", "").lower() in ("1", "true", "yes"),
    )
