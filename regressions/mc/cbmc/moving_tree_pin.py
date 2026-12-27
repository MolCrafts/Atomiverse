"""Closed-form seven-site moving-tree CBMC reference, independent of Atomiverse."""

import argparse
import json
import platform
from decimal import Decimal as D, getcontext
from itertools import combinations
from pathlib import Path


def energy(deck, points):
    def distance(i, j):
        length = D(deck["box"])
        return sum(
            ((a - b) - length * ((a - b) / length).to_integral_value()) ** 2
            for a, b in zip(map(D, points[i]), map(D, points[j]))
        ).sqrt()

    total = sum(
        deck["K"] * (distance(i, j) - deck["r0"]) ** 2 for i, j in deck["bonds"]
    )
    for i, j in combinations(range(7), 2):
        r = distance(i, j)
        if r < deck["cutoff"]:
            u = (deck["sigma"] / r) ** 6
            total += 4 * deck["epsilon"] * u * (u - 1)
    return total


def pin(deck, case):
    data = deck["cases"][case]
    bridge = case == "bridge"
    length = D(deck["box"])
    old = deck["positions"]
    anchor = old[0]
    endpoint = [old[3][0] + length, *old[3][1:]]

    def configuration(a, b):
        # Explicit offsets from 42 and 18 in the unwrapped seven-site deck.
        points = [
            anchor,
            a,
            b,
            endpoint if bridge else [b[0] + D("0.6"), b[1], b[2]],
            [a[0], a[1] + D("0.6"), a[2]],
            [a[0], a[1] + D("1.2"), a[2]],
            [b[0], b[1] - D("0.6"), b[2]],
        ]
        return [[x % length for x in row] for row in points]

    forward, reverse, chosen = [], [], []
    lf, lr, gaussian = [], [], []
    points, scores = [], []
    for i, pool in enumerate(data["pools"]):
        r = D(3 - i)
        variance = deck["bond_sigma"] ** 2 * ((r - 1) / r if bridge else 1)
        for start, probabilities, logs in [(0, forward, lf), (2, reverse, lr)]:
            weights = []
            for a, b in pool[start : start + 2]:
                points.append(configuration(a, b))
                scores.append(energy(deck, points[-1]))
                weights.append((-deck["bias_beta"] * scores[-1]).exp())
            logs.append(sum(weights).ln())
            probabilities.extend(w / sum(weights) for w in weights)
            if start == 0:
                chosen.append(int(deck["uniform"][i] >= probabilities[-2]))
                assert chosen[i] == data["selected"][i] == 0
            pair = pool[start]
            previous = pair[0] if i else anchor
            mean = [
                x + (y - x) / r if bridge else x for x, y in zip(previous, endpoint)
            ]
            gaussian.append(
                sum((x - m) ** 2 for x, m in zip(pair[i], mean)) / (2 * variance)
            )

    initial = energy(deck, old)
    log_phi = sum(gaussian[::2]) - sum(gaussian[1::2])
    reverse_log = sum(p.ln() for p in reverse[::2])
    correction = log_phi + reverse_log - sum(p.ln() for p in forward[::2])
    decisions = []
    for temperature in [D(10), D("0.0001")]:
        log_a = correction - (scores[4] - initial) / temperature
        probability = min(D(1), log_a.exp())
        accepted = deck["uniform"][-1] < probability
        decisions.append(
            dict(
                temperature=temperature,
                probability=probability,
                accepted=accepted,
                final=points[4] if accepted else old,
            )
        )
    assert [d["accepted"] for d in decisions] == [True, False], (case, correction, scores[4] - initial)
    return dict(
        reference="CBMC finite pools v1",
        python=platform.python_version(),
        case=case,
        initial=initial,
        points=points,
        scores=scores,
        forward=forward,
        reverse=reverse,
        chosen=chosen,
        log_forward=lf,
        log_reverse=lr,
        rosenbluth=(sum(lf) - sum(lr)).exp(),
        gaussian_log_ratio=log_phi,
        log_ratio=correction,
        without_reverse=correction - reverse_log,
        decisions=decisions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    getcontext().prec = 60
    deck = json.loads(args.input.read_text(), parse_float=D)
    for case in deck["cases"]:
        print(json.dumps(pin(deck, case), default=float))
