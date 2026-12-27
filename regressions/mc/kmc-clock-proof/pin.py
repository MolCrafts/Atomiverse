"""Print the analytic direct-method reference without generating trajectories."""

import json
import math
import platform

rates = [1, 0, 3]
total = sum(rates)
seeds = [17011, 29009, 43003, 61001]
events = 25_000
n = events * len(seeds)


def fraction(p):
    return {"value": p, "se": math.sqrt(p * (1 - p) / n)}


levels = []
for percent in (90, 50, 10, 1):
    s = percent / 100
    rank = (n * (100 - percent) + 99) // 100
    variance = math.fsum(1 / j**2 for j in range(n - rank + 1, n + 1))
    levels.append(
        {
            "survival": fraction(s),
            "rank": rank,
            "quantile_ps": {
                "value": -math.log(s) / total,
                "se": math.sqrt(variance) / total,
            },
        }
    )

print(
    json.dumps(
        {
            "formula": "Gillespie direct method v1",
            "python": platform.python_version(),
            "seeds": seeds,
            "events_per_seed": events,
            "rates_per_ps": rates,
            "channels": [fraction(k / total) for k in rates],
            "mean_ps": {"value": 1 / total, "se": 1 / (total * math.sqrt(n))},
            "levels": levels,
            "max_se": 5,
        }
    )
)
