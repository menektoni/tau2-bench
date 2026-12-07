"""Export tau2 runs into compact JSON for the Run Log page. Run from repo root."""

import inspect
import json
import os
import sys

from tau2.domains.airline.tools import AirlineTools

OUT = sys.argv[1]
RUNS = [  # (run_id, label, version, domain, note)
    ("first_run_mock", "First smoke test", "stock", "mock", "Checks the setup works"),
    ("baseline_mock_haiku", "Mock baseline", "stock", "mock", "10 mock tasks"),
    ("judge_check_mock", "Judge check", "stock", "mock", "Sonnet as communicate judge"),
    ("airline5_haiku", "Airline, first 5 tasks", "stock", "airline", "Exploration"),
    (
        "baseline_airline_haiku_50merged",
        "Airline baseline",
        "stock",
        "airline",
        "Built-in agent, all 50 tasks (two runs combined)",
    ),
    ("my_agent_v1_airline", "v1 transfer rules", "v1", "airline", "First 34 tasks"),
    ("my_agent_v3_smoke", "v3 smoke test", "v3", "airline", "Task 29 only"),
    ("my_agent_v3_airline50", "v3 rules + expert", "v3", "airline", "All 50 tasks"),
    ("my_agent_v4_airline50", "v4 expert fixes", "v4", "airline", "All 50 tasks"),
    (
        "my_agent_v5_airline50x3",
        "v5 to-do tracker",
        "v5",
        "airline",
        "All 50 tasks, 3 tries each",
    ),
    (
        "baseline_airline_haiku_50x3",
        "Airline baseline, 3 tries",
        "stock",
        "airline",
        "Built-in agent, all 50 tasks, 3 tries each",
    ),
    (
        "my_agent_v6_airline50x3",
        "v6 checkpoint + fixes",
        "v6",
        "airline",
        "All 50 tasks, 3 tries each",
    ),
]


def tasks_for(domain):
    T = json.load(open(f"data/tau2/domains/{domain}/tasks.json"))
    out = {}
    for t in T:
        us = t.get("user_scenario") or {}
        ins = us.get("instructions")
        if isinstance(ins, dict):
            ins = "\n\n".join(
                f"{k.replace('_', ' ').capitalize()}: {v}" for k, v in ins.items() if v
            )
        ec = t.get("evaluation_criteria") or {}
        out[t["id"]] = {
            "purpose": (t.get("description") or {}).get("purpose"),
            "instructions": ins,
            "gold": [
                {"name": a["name"], "args": a.get("arguments")}
                for a in (ec.get("actions") or [])
            ],
            "communicate": ec.get("communicate_info") or [],
        }
    return out


index = []
tasks_cache = {}
for run, label, ver, dom, note in RUNS:
    p = f"data/simulations/{run}/results.json"
    if not os.path.exists(p) or not json.load(open(p))["simulations"]:
        continue
    if dom not in tasks_cache:
        tasks_cache[dom] = tasks_for(dom)
    sims = []
    for s in json.load(open(p))["simulations"]:
        ri = s.get("reward_info")
        msgs = []
        for m in s["messages"]:
            e = {"role": m["role"]}
            if m.get("content"):
                e["text"] = m["content"]
            if m.get("tool_calls"):
                e["calls"] = [
                    {"name": c["name"], "args": c.get("arguments")}
                    for c in m["tool_calls"]
                ]
            if m["role"] == "tool":
                e["error"] = bool(m.get("error"))
            rd = m.get("raw_data")
            if isinstance(rd, dict):
                if "my_agent_expert" in rd:
                    e["expert"] = rd["my_agent_expert"]
                if "my_agent_todo" in rd:
                    e["todo"] = rd["my_agent_todo"]
                if "my_agent_gate" in rd:
                    e["gate"] = rd["my_agent_gate"]
                if "my_agent_checkpoint" in rd:
                    e["checkpoint"] = rd["my_agent_checkpoint"]
            msgs.append(e)
        failed = []
        if ri:
            failed = [k for k, v in (ri.get("reward_breakdown") or {}).items() if v < 1]
        sims.append(
            {
                "task": s["task_id"],
                "trial": s.get("trial") or 0,
                "reward": ri["reward"] if ri else None,
                "failed": failed,
                "end": s.get("termination_reason"),
                "duration": round(s.get("duration") or 0),
                "messages": msgs,
                "comm": [
                    {"info": c.get("info"), "met": c.get("met")}
                    for c in ((ri or {}).get("communicate_checks") or [])
                ],
            }
        )
    sims.sort(
        key=lambda x: (int(x["task"]) if str(x["task"]).isdigit() else 0, x["trial"])
    )
    json.dump(
        {"run": run, "sims": sims},
        open(f"{OUT}/data/{run}.json", "w"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    ok = [x for x in sims if x["reward"] is not None]
    index.append(
        {
            "run": run,
            "label": label,
            "version": ver,
            "domain": dom,
            "note": note,
            "trials": len({x["trial"] for x in sims}) or 1,
            "tasks": len(ok),
            "passed": sum(x["reward"] == 1 for x in ok),
            "transfers": sum(
                any(
                    c["name"] == "transfer_to_human_agents"
                    for m in x["messages"]
                    for c in m.get("calls", [])
                )
                for x in ok
            ),
        }
    )
json.dump(index, open(f"{OUT}/data/runs.json", "w"), ensure_ascii=False, indent=1)
for dom, t in tasks_cache.items():
    json.dump(
        t,
        open(f"{OUT}/data/tasks_{dom}.json", "w"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
# Tool catalogue for airline (agent tools), from the toolkit docstrings

tools = []
for name, fn in inspect.getmembers(AirlineTools, predicate=inspect.isfunction):
    if (
        getattr(fn, "__tool__", None) is not None
        or hasattr(fn, "__tool_type__")
        or hasattr(fn, "_tool_type")
    ):
        tools.append(
            {
                "name": name,
                "doc": inspect.getdoc(fn) or "",
                "kind": str(
                    getattr(fn, "__tool_type__", getattr(fn, "_tool_type", ""))
                ),
            }
        )
json.dump(
    tools, open(f"{OUT}/data/tools_airline.json", "w"), ensure_ascii=False, indent=1
)
print(
    "runs:", [(r["run"], r["tasks"], r["passed"]) for r in index], "tools:", len(tools)
)
