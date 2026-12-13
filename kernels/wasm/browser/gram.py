"""A learned code's Gram matrix renewed by columns against the whole product, in every renewal of
real lives: under Pyodide, whose NumPy multiplies without BLAS, the library renews a kept Gram
matrix in the columns a lesson changed and their rows (``LearnedCode._renewed_gram``), and each
renewal is compared with the whole product to the bit. Natively NumPy's BLAS sums otherwise and
the library makes the whole product; the renewal is forced there and the gap reported.

    python kernels/wasm/browser/run.py gram.py [moments]
    python kernels/wasm/browser/gram.py fused [moments]            # native
"""
from __future__ import annotations

import sys
import time

import engine

ENGINE = engine.choose(
    "wasm" if engine.BROWSER else (sys.argv[1] if len(sys.argv) > 1 else "fused"))
MOMENTS = int(sys.argv[-1]) if len(sys.argv) > 1 and sys.argv[-1].isdigit() else 120

import numpy as np  # noqa: E402
from compositions import observation  # noqa: E402

import cadence as cd  # noqa: E402
from cadence import code as cadence_code  # noqa: E402
from cadence.code import LearnedCode  # noqa: E402

if engine.BROWSER:
    assert cadence_code._GRAM_BY_COLUMNS, "this NumPy says it multiplies with BLAS"
else:
    cadence_code._GRAM_BY_COLUMNS = True
renew, take_columns = LearnedCode._renewed_gram, LearnedCode._gram_columns
life: dict[str, float] = {}


def counted(self, changed):
    life["by columns"] += 1
    life["columns"] += len(changed)
    return take_columns(self, changed)


def both(self, kept):
    t = time.perf_counter()
    renewed = renew(self, kept)
    life["renewed"] += time.perf_counter() - t
    t = time.perf_counter()
    whole = self._gram_product()
    life["whole"] += time.perf_counter() - t
    life["renewals"] += 1
    if not np.array_equal(renewed.view(np.uint64), whole.view(np.uint64)):
        life["apart"] += 1
        life["gap"] = max(life["gap"], float(np.abs(renewed - whole).max()))
    return renewed


LearnedCode._renewed_gram, LearnedCode._gram_columns = both, counted
VOICED = dict(senses={"eyes": 48, "heard": 32, "body": 4}, actions=4, learned_code=96,
              bound=32, voice="heard", recall_capacity=8)
SMALL = dict(inputs=48, actions=6, modules=(24,), learned_code=24, recall=False)
passed = True
for label, options in (("a code of 24", SMALL), ("a voice and records, a code of 96", VOICED)):
    life.update(dict.fromkeys(("renewals", "by columns", "columns", "apart", "gap", "renewed",
                               "whole"), 0))
    brain = cd.Brain.compose(**options, backend="cpu", seed=5, arousal=True)
    rng = np.random.default_rng(9)
    for _ in range(MOMENTS):
        x = observation(options, rng)
        if brain.pending_feedback:
            brain.live(x, reward=[float(rng.random() < 0.4)])
        else:
            brain.live(x)
    print(f"{label:34s} renewals {life['renewals']:.0f}, by columns {life['by columns']:.0f} "
          f"({life['columns']:.0f} columns), apart {life['apart']:.0f}, largest gap "
          f"{life['gap']:.2e}; {1000 * life['renewed']:.0f} ms renewed against "
          f"{1000 * life['whole']:.0f} ms whole", flush=True)
    passed &= life["by columns"] > 0 and (
        life["apart"] == 0 if engine.BROWSER else life["gap"] < 1e-9)
LearnedCode._renewed_gram, LearnedCode._gram_columns = renew, take_columns
engine.finish(passed)
