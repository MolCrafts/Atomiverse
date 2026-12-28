"""Views of an `atomiverse.profile/1` document (Profile::json()).

C++ only serializes; conversions live here. `to_chrome_trace` turns the
trace ring of a `--timing trace` run into the Chrome trace-event format,
which chrome://tracing and Perfetto open: one complete event per recorded
interval, named by its site key, on one track per stream, with the site's
category and the step as arguments.
"""

from __future__ import annotations

import json
from pathlib import Path

PROFILE_SCHEMA = "atomiverse.profile/1"


def profile_of(document: dict) -> dict:
    """The profile in a raw profile document or a perf result."""
    if document.get("schema") == PROFILE_SCHEMA:
        return document
    profile = document.get("profile")
    if isinstance(profile, dict) and profile.get("schema") == PROFILE_SCHEMA:
        return profile
    raise ValueError(f"no {PROFILE_SCHEMA} document (record the case with --timing trace)")


def to_chrome_trace(document: dict) -> dict:
    profile = profile_of(document)
    events = profile.get("trace") or []
    if not events:
        raise ValueError(
            f"the profile (level {profile.get('level')!r}) holds no trace events; record with --timing trace"
        )
    sites = profile["sites"]
    streams: dict[str, int] = {}
    out = [
        {
            "ph": "M",
            "pid": 0,
            "name": "process_name",
            "args": {"name": f"atomiverse {profile['backend']} ({profile['clock']})"},
        }
    ]
    for e in events:
        if not 0 <= e["site"] < len(sites):
            raise ValueError(f"trace event names site {e['site']}, the profile has {len(sites)}")
        tid = streams.setdefault(e["stream"], len(streams))
        site = sites[e["site"]]
        out.append(
            {
                "ph": "X",
                "pid": 0,
                "tid": tid,
                "name": site["key"],
                "cat": site["category"],
                "ts": e["t0_ns"] / 1e3,
                "dur": (e["t1_ns"] - e["t0_ns"]) / 1e3,
                "args": {"step": e["step"], "component": site["component"], "scope": site["scope"]},
            }
        )
    out += [
        {"ph": "M", "pid": 0, "tid": tid, "name": "thread_name", "args": {"name": stream}}
        for stream, tid in streams.items()
    ]
    return {
        "traceEvents": out,
        "displayTimeUnit": "ns",
        "otherData": {
            "schema": PROFILE_SCHEMA,
            "steps": profile["steps"],
            "dropped_samples": profile["dropped_samples"],
            "incomplete": profile["incomplete"],
        },
    }


def write_chrome_trace(source: Path, out: Path) -> int:
    document = json.loads(source.read_text())
    if isinstance(document, list):  # an atv_perf --json array
        if len(document) != 1:
            raise ValueError(f"{source}: holds {len(document)} results; pick one")
        document = document[0]
    trace = to_chrome_trace(document)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trace) + "\n")
    return len(trace["traceEvents"])
