"""Serve the Flask application with Waitress."""

import argparse

from waitress import serve

from .api import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(create_app(), host=args.host, port=args.port, threads=4)


if __name__ == "__main__":
    main()
