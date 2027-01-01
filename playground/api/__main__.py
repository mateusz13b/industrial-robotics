import argparse
import logging

import uvicorn

from .app import create_app

parser = argparse.ArgumentParser(prog="python -m playground.api")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("alembic").setLevel(logging.WARNING)
uvicorn.run(create_app(), host=args.host, port=args.port, access_log=False)
