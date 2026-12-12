"""Dry run of a launch (README.md): resolve the server arguments as sglang.launch_server does, print
"dry run: arguments resolved", and exit before any model or GPU work, so that an argument-resolution guard
shows up without a model load.

Loaded by putting this folder first on the server's PYTHONPATH (run_tp4.sh <name> <model> <this folder>:<engine>).
"""

import os
import sys

from sglang.srt.server_args import ServerArgs

_resolve_once = ServerArgs.resolve_once


def _resolve_then_exit(self, *args, **kwargs):
    _resolve_once(self, *args, **kwargs)
    print("dry run: arguments resolved", file=sys.stderr, flush=True)
    os._exit(0)


ServerArgs.resolve_once = _resolve_then_exit
