"""Print one conversation of a run: python show.py RUN TASK_ID (from repo root)."""

import json
import sys

run, tid = sys.argv[1], sys.argv[2]
T = {t["id"]: t for t in json.load(open("data/tau2/domains/airline/tasks.json"))}
s = [
    s
    for s in json.load(open(f"data/simulations/{run}/results.json"))["simulations"]
    if s["task_id"] == tid
][0]
t = T[tid]
us = t["user_scenario"]["instructions"]
print("### TASK", tid)
print("CUSTOMER:", json.dumps(us)[:900])
print(
    "EXPECTED:",
    json.dumps(
        [
            (a["name"], a["arguments"])
            for a in t["evaluation_criteria"].get("actions") or []
        ]
    )[:900],
)
for m in s["messages"]:
    r = m["role"]
    txt = (m.get("content") or "").strip().replace("\n", " ")
    for c in m.get("tool_calls") or []:
        print(f"  [{r}] CALL {c['name']}({json.dumps(c['arguments'])[:220]})")
    if r == "tool":
        print(f"  [tool] {txt[:160]}")
    elif txt:
        print(f"  [{r}] {txt[:280]}")
