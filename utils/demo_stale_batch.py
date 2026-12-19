"""Hunt CUDA graph bugs live: two correct reruns, then four planted bugs, each caught.

Every check is the repo's own: the bitwise comparison of two runs, and the planted bugs of
``cgeval.app.gpu_canary``. 10-step runs of the real trainers. Needs a CUDA device.

Usage: scripts/demo_catch_bug.sh
"""

import re
import time
from collections.abc import Callable

from cgeval.adapters import _src_capture
from cgeval.app import gpu_canary
from cgeval.app.registry import build_backend
from cgeval.core.ports import BackendName, BitwisePair, MemorySink
from cgeval.core.spec import SeedPlan

__all__ = ["main"]

_GREEN, _RED, _YELLOW, _BOLD, _DIM, _OFF = (
    f"\033[{code}m" for code in ("32", "31", "33", "1", "2", "0")
)
_INTRO_PAUSE_S, _BUG_PAUSE_S = 5.0, 1.5
_Check = Callable[[], tuple[bool, str]]
_BUGS: tuple[tuple[str, str, _Check], ...] = (
    (
        "New data loaded the wrong way",
        "x = new   should be   x.copy_(new)",
        gpu_canary.kill_stale_pointer,
    ),
    (
        "Learning rate frozen in the graph",
        "the schedule changes, the graph never sees it",
        gpu_canary.kill_constant_lr,
    ),
    (
        "One log buffer reused",
        "later results overwrite earlier ones",
        gpu_canary.kill_async_buffer,
    ),
    (
        "CPU peeks at the GPU mid-loop",
        "one .item() call stalls every step",
        gpu_canary.kill_item_in_window,
    ),
)


def _say(text: str = "") -> None:
    print(text, flush=True)


def _intro() -> None:
    _say(f"{_BOLD}CUDA GRAPH BUG HUNT{_OFF}")
    _say("A CUDA graph records one training step and replays it: fast,")
    _say(f"but a mistake often gives {_YELLOW}no error{_OFF}, only wrong results.\n")
    _say(f"{_DIM}What runs: a small transformer learning (a+b) mod 113,{_OFF}")
    _say(f"{_DIM}10 training steps on a real GPU.{_OFF}")
    _say(f"{_DIM}The test: same start + same data = same results, bit for bit.{_OFF}")
    _say(f"{_DIM}ulp = one step between neighbouring float values.{_OFF}\n")


def _rerun_ulp(name: BackendName) -> int:
    first, second = (
        build_backend(name, gpu_canary.GPU_SPEC, SeedPlan().split).train([0], MemorySink())
        for _ in range(2)
    )
    return BitwisePair.of(first, second).compare().max_ulp


def _correct_runs() -> int:
    """Run each correct trainer twice; return how many gave identical weights."""
    time.sleep(_INTRO_PAUSE_S)  # let the reader finish the introduction
    _say(f"{_BOLD}STEP 1  Correct code, run twice{_OFF}")
    passed = 0
    trainers = (("eager GPU ", BackendName.EAGER_GPU), ("CUDA graph", BackendName.CUDAGRAPH))
    for label, name in trainers:
        ulp = _rerun_ulp(name)
        passed += ulp == 0
        mark = f"{_GREEN}✔ identical" if ulp == 0 else f"{_RED}✘ differs"
        _say(f"  {label}   {mark}   {ulp:,} ulp apart{_OFF}")
    return passed


def _planted_bugs() -> int:
    """Run each planted bug; return how many the checks caught."""
    _say(f"\n{_BOLD}STEP 2  Plant a bug, run again, compare{_OFF}")
    caught = 0
    for number, (title, what, check) in enumerate(_BUGS, start=1):
        _say(f"\n  {number}. {_BOLD}{title}{_OFF}")
        _say(f"     {_DIM}{what}{_OFF}")
        time.sleep(_BUG_PAUSE_S)
        killed, detail = check()
        caught += killed
        ulps = [int(found) for found in re.findall(r"(\d+) ulp", detail)]
        how = f"results differ by up to {max(ulps):,} ulp" if ulps else "stopped with an error"
        mark = f"{_RED}✘ CAUGHT" if killed else f"{_YELLOW}? MISSED"
        _say(f"     {mark}   {how}{_OFF}")
    return caught


def main() -> int:
    """Print the hunt as it happens; return 1 if a correct run differed or a bug got through."""
    _src_capture.DENSE_FRAME_CAP = 2  # a 10-step run fills 2 history frames, not 8000
    _intro()
    passed, caught = _correct_runs(), _planted_bugs()
    _say(f"\n{_BOLD}RESULT{_OFF}  {_GREEN}{passed} of 2 correct runs identical{_OFF}")
    _say(f"        {_GREEN}{caught} of {len(_BUGS)} planted bugs caught{_OFF}")
    return 0 if passed == 2 and caught == len(_BUGS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
