"""A life without resets: does the actor learn from reward when an outcome never ends an episode?

Three worlds, each one continuing stream (``done=False`` at every outcome):

- ``lookup``: one of 11 situations (a one-hot among 32 inputs, the rest noise in [0, 0.2]); the
  action of the same number pays 1, any other 0. Each moment is independent of the last.
- ``forage``: GATHER (action 0) fills the hand, EAT (action 1) with food in hand pays 1 and
  empties it, the 9 other actions do nothing; the observation shows the hand (a one-hot of two
  among 32 inputs). Best play alternates, 0.5 a moment, and needs credit across two moments.
- ``chain``: five steps in order; at step ``p`` (a one-hot of five among 32 inputs) action ``p``
  advances, any other action stays, and the fifth step pays 1 and starts again. Best play pays
  0.2 a moment, and the credit of the first step lies four moments before its payment.

References learn on the same observations: a linear softmax actor-critic (TD(0), continuing) and
a Q-table over the situation the observation shows (epsilon 0.1, so its best is 0.9 of the
optimum on lookup and below it where a random move breaks a sequence).

python benchmarks/continuing_life/run.py <world> <arm> <seed> [settings]
arms: composed (the composed actor, actor_eta 0.1 and bias 0.01) | composed_step1 (the founder of
0.108.1 and earlier: actor_eta 1.0, bias 0.05) | live (the composed brain with arousal, living
through ``live`` with a need of 0.8 of the world's optimum, twice the moments) | linear | qtable;
``settings``, a JSON mapping, adds compose options to a Cadence arm (``'{"arousal_heat": 2.0}'``);
prints the mean payment of the last 1,000 moments and the curve by 500.
"""

from __future__ import annotations

import json
import sys

import numpy as np

K, N = 11, 32
STEPS = {"lookup": 6000, "forage": 8000, "chain": 12000}
STEP1 = dict(actor_eta=1.0, actor_eta_bias=0.05)  # the composed founder until 0.108.1
OPTIMUM = {"lookup": 1.0, "forage": 0.5, "chain": 0.2}


def main(world: str, arm: str, seed: int, settings: dict | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hand = 0

    def observe() -> tuple[np.ndarray, int]:
        x = rng.uniform(0.0, 0.2, N)
        k = int(rng.integers(K)) if world == "lookup" else hand
        x[k] = 1.0
        return x, k

    def outcome(k: int, a: int) -> float:
        nonlocal hand
        if world == "lookup":
            return float(a == k)
        if world == "chain":  # ``hand`` is the step reached
            if a != hand:
                return 0.0
            hand = (hand + 1) % 5
            return float(hand == 0)
        if a == 0:
            hand = 1
        elif a == 1 and hand == 1:
            hand = 0
            return 1.0
        return 0.0

    paid = np.zeros(STEPS[world] * (2 if arm == "live" else 1))
    if arm == "qtable":  # a table over the situation the observation shows
        q = np.zeros((K, K))
        _, k = observe()
        for t in range(len(paid)):
            a = int(rng.integers(K)) if rng.random() < 0.1 else int(np.argmax(q[k]))
            paid[t] = r = outcome(k, a)
            _, following = observe()
            q[k, a] += 0.1 * (r + 0.9 * q[following].max() - q[k, a])
            k = following
        return paid
    if arm == "linear":
        w, v = np.zeros((N + 1, K)), np.zeros(N + 1)
        x, k = observe()
        x = np.append(x, 1.0)
        for t in range(len(paid)):
            z = x @ w
            p = np.exp(z - z.max())
            p /= p.sum()
            a = int(rng.choice(K, p=p))
            paid[t] = r = outcome(k, a)
            following, k = observe()
            following = np.append(following, 1.0)
            delta = r + 0.9 * following @ v - x @ v
            v += 0.05 * delta * x
            g = -p
            g[a] += 1.0
            w += 0.1 * delta * np.outer(x, g)
            x = following
        return paid
    from cadence import Brain

    options = {
        "composed": {},
        "composed_step1": STEP1,
        "live": {"arousal": True, "arousal_need": round(0.8 * OPTIMUM[world], 3)},
    }[arm]
    brain = Brain.compose(N, K, modules=(32, 16), seed=seed, backend="cpu",
                          **{**options, **(settings or {})})
    reward = None
    for t in range(len(paid)):
        x, k = observe()
        if arm == "live":
            a = brain.live(x[None]) if reward is None else brain.live(x[None], reward=reward)
        else:
            a = brain.step(x[None]) if reward is None else brain.step(
                x[None], reward=reward, done=[False])
        paid[t] = outcome(k, int(np.asarray(a).reshape(-1)[0]))
        reward = [paid[t]]
    return paid


if __name__ == "__main__":
    world, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    paid = main(world, arm, seed, json.loads(sys.argv[4]) if len(sys.argv) > 4 else None)
    curve = " ".join(f"{paid[i:i + 500].mean():.2f}" for i in range(0, len(paid), 500))
    print(f"{world} {arm} seed {seed}: last 1,000 {paid[-1000:].mean():.3f} | {curve}")
