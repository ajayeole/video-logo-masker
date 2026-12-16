"""python -m video_logo_masker.studio {api|worker} ..."""
import sys


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("api", "worker"):
        print("usage: python -m video_logo_masker.studio api [--host H --port P] | worker --queue {train,video,cpu}")
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "worker":
        from .worker import main as wmain
        return wmain(rest)
    import argparse
    import logging

    import uvicorn

    from . import settings as settings_mod
    s = settings_mod.load()
    ap = argparse.ArgumentParser(prog="python -m video_logo_masker.studio api")
    ap.add_argument("--host", default=s.api["host"])
    ap.add_argument("--port", type=int, default=int(s.api["port"]))
    a = ap.parse_args(rest)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .api import create_app
    uvicorn.run(create_app(s), host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
