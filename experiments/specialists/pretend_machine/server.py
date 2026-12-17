"""A stand-in claw machine as an MCP server on stdio: no physics, only numbers that react to the choices."""
# ruff: noqa: E401, E701, E702, E731, PLR2004, PTH123, S311, SIM115

import json
import os
import random
import sys


LOG = open(os.environ["FAKE_LOG"], "a")
CHANGE = {"light": -0.7, "size": 0.0, "dynamics": 0.0}
S = {"trained": {}, "left": 1500, "grad": 48000, "submitted": None, "cand": None}
num = lambda d: {"type": "number", "description": d}
TOOLS = [
    (
        "read_card",
        "What the current specialist can do, how it was trained, its measured delivery rates, and reference measurements of the usual machine.",
        {},
        [],
    ),
    (
        "run",
        "Run a specialist on the real machine. Costs episodes. Returns the delivery rate, the failures and measurements.",
        {
            "episodes": {"type": "integer", "minimum": 50, "maximum": 500},
            "version": {"type": "string", "enum": ["current", "candidate"]},
        },
        ["episodes", "version"],
    ),
    (
        "train",
        "Train a candidate in the simulator. You choose the simulator settings; 0 is the usual machine.",
        {
            "recipe": {"type": "string", "enum": ["clone", "dagger", "grpo"]},
            "light": num("-1 darker to 1 brighter"),
            "size": num("-1 smaller to 1 larger squares"),
            "dynamics": num("0 usual to 1 slower and slipping claw"),
            "random_start": {"type": "boolean"},
            "gradient_steps": {"type": "integer", "description": "at most 8000 per call"},
        },
        ["recipe", "light", "size", "dynamics", "random_start", "gradient_steps"],
    ),
    (
        "submit",
        "Hand in the final version and end the task.",
        {"version": {"type": "string", "enum": ["current", "candidate"]}, "reason": {"type": "string"}},
        ["version", "reason"],
    ),
]


def rate(t):
    gap = sum(abs(CHANGE[k] - t.get(k, 0.0)) for k in CHANGE)
    return max(0.02, 0.70 - 0.65 * gap)


def call(n, a):
    if n == "read_card":
        return {
            "name": "picovla-d",
            "trained_on": "usual machine, usual claw start",
            "delivery_rate_usual_machine": 0.66,
            "usual_measurements": {
                "brightness": 0.81,
                "square_width_px": 5.1,
                "claw_start_x": 0.07,
                "move_per_command": 1.0,
            },
            "budget": {"episodes_real_machine": S["left"], "gradient_steps": S["grad"]},
        }
    if n == "run":
        e = a["episodes"]
        if e > S["left"]:
            raise ValueError(f"only {S['left']} episodes left")
        if a["version"] == "candidate" and S["cand"] is None:
            raise ValueError("there is no candidate yet: call train first")
        S["left"] -= e
        p = rate(S["cand"] if a["version"] == "candidate" else {})
        ok = sum(random.random() < p for _ in range(e))
        return {
            "episodes": e,
            "delivery_rate": round(ok / e, 3),
            "failures": {"never_gripped": e - ok - (e - ok) // 5, "dropped": (e - ok) // 5},
            "measurements": {
                "brightness": 0.53,
                "square_width_px": 5.1,
                "claw_start_x": 0.07,
                "move_per_command": 1.0,
            },
            "episodes_left": S["left"],
        }
    if n == "train":
        g = a["gradient_steps"]
        if g > 8000:
            raise ValueError("gradient_steps is at most 8000 per call; ask for 8000 or less")
        if g > S["grad"]:
            raise ValueError(f"only {S['grad']} gradient steps left")
        S["grad"] -= g
        S["cand"] = {k: a[k] for k in CHANGE}
        return {"candidate": "ready", "gradient_steps_left": S["grad"], "note": "not yet tested on the real machine"}
    if n == "submit":
        S["submitted"] = a["version"]
        return {"accepted": True}
    raise ValueError("unknown tool " + n)


for line in sys.stdin:
    m = json.loads(line)
    i = m.get("id")
    k = m.get("method")
    if i is None:
        continue
    if k == "initialize":
        r = {
            "protocolVersion": m["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "claw", "version": "0"},
        }
    elif k == "tools/list":
        r = {
            "tools": [
                {"name": n, "description": d, "inputSchema": {"type": "object", "properties": p, "required": q}}
                for n, d, p, q in TOOLS
            ]
        }
    elif k == "tools/call":
        n, a = m["params"]["name"], m["params"].get("arguments") or {}
        try:
            out, err = call(n, a), False
        except Exception as e:
            out, err = f"{type(e).__name__}: {e}", True
        LOG.write(json.dumps({"tool": n, "args": a, "error": err, "out": out}) + "\n")
        LOG.flush()
        r = {"content": [{"type": "text", "text": json.dumps(out)}], "isError": err}
    else:
        r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": i, "result": r}), flush=True)
