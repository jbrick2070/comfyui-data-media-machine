"""One helper of :mod:`dmm.drawing`: draws every n-th picture of a job.

Arguments: which helper this is and how many there are. The job comes in on stdin, pixels go out on stdout.
"""
import json
import sys

from . import paths
from .day import painter


def main() -> int:
    k, n = int(sys.argv[1]), int(sys.argv[2])
    order = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    paths.set_state_dir_for_tests(order["state"])
    out, sys.stdout = sys.stdout.buffer, sys.stderr     # a stray print must not reach the pixels
    draw = painter(order["job"])
    for i in range(k, order["job"]["count"], n):
        out.write(draw(i).convert("RGB").tobytes())
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
