"""FastAPI app for the __ENV_TITLE__ environment (OpenEnv HTTP + WebSocket API).

    uvicorn server.app:app --host 0.0.0.0 --port 8000     # from the env root
    uv run --project . server                             # or via the script entry
"""

from openenv.core.env_server.http_server import create_app

try:
    from ..models import __ENV_CLASS__Action, __ENV_CLASS__Observation
    from .environment import __ENV_CLASS__Environment
except ImportError:  # running as a top-level module
    from models import __ENV_CLASS__Action, __ENV_CLASS__Observation
    from server.environment import __ENV_CLASS__Environment

app = create_app(
    __ENV_CLASS__Environment,
    __ENV_CLASS__Action,
    __ENV_CLASS__Observation,
    env_name="__ENV_NAME__",
    max_concurrent_envs=1,   # one world per process; scale out with more containers
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(host=args.host, port=args.port)
