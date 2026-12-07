"""Summarize a tau2 airline run: pass/fail, failed checks, behaviour signals."""

import collections
import json
import sys

RUN = sys.argv[1]
TASKS = "data/tau2/domains/airline/tasks.json"
WRITE = {
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
}

tasks = {t["id"]: t for t in json.load(open(TASKS))}
sims = json.load(open(f"data/simulations/{RUN}/results.json"))["simulations"]


def calls(sim, role="assistant"):
    out = []
    for m in sim["messages"]:
        if m["role"] == role:
            for c in m.get("tool_calls") or []:
                out.append((c["name"], c.get("arguments") or {}))
    return out


def tool_errors(sim):
    return sum(
        1
        for m in sim["messages"]
        if m["role"] == "tool"
        and (m.get("error") or "error" in (m.get("content") or "")[:40].lower())
    )


infra = [s["task_id"] for s in sims if not s.get("reward_info")]
if infra:
    print(f"SKIPPED {len(infra)} tasks with no result (infra errors): {infra}\n")
sims = [s for s in sims if s.get("reward_info")]

rows = []
for s in sims:
    t = tasks[s["task_id"]]
    ec = t["evaluation_criteria"]
    exp = [(a["name"], a["arguments"]) for a in ec.get("actions") or []]
    exp_w = [a for a in exp if a[0] in WRITE]
    got = calls(s)
    got_w = [a for a in got if a[0] in WRITE]
    ri = s["reward_info"]
    bd = ri.get("reward_breakdown") or {}
    rows.append(
        dict(
            id=s["task_id"],
            reward=ri["reward"],
            kind="write" if exp_w else "read-only",
            failed=[k for k, v in bd.items() if v < 1],
            transfers=sum(1 for a in got if a[0] == "transfer_to_human_agents"),
            tool_errors=tool_errors(s),
            exp_writes=[a[0] for a in exp_w],
            got_writes=[a[0] for a in got_w],
            missing=[a for a in exp_w if a not in got_w],
            extra=[a for a in got_w if a not in exp_w],
            term=s.get("termination_reason"),
            comm=[
                c["info"]
                for c in (ri.get("communicate_checks") or [])
                if not c.get("met")
            ],
        )
    )

n = len(rows)
ok = sum(r["reward"] == 1 for r in rows)
print(f"RUN {RUN}: {ok}/{n} passed ({ok / n:.0%})\n")
for kind in ("read-only", "write"):
    k = [r for r in rows if r["kind"] == kind]
    print(f"  {kind:9s}: {sum(r['reward'] == 1 for r in k)}/{len(k)} passed")
print()
print(
    "Failed checks among failures:",
    collections.Counter(c for r in rows if r["reward"] < 1 for c in r["failed"]),
)
print("Termination:", collections.Counter(r["term"] for r in rows))
print(
    "Tasks with a transfer:",
    sum(r["transfers"] > 0 for r in rows),
    "| of which passed:",
    sum(r["transfers"] > 0 and r["reward"] == 1 for r in rows),
)
print("Tasks with tool errors:", sum(r["tool_errors"] > 0 for r in rows))
print()
print("FAILURES:")
for r in sorted(rows, key=lambda r: int(r["id"]) if r["id"].isdigit() else r["id"]):
    if r["reward"] == 1:
        continue
    print(
        f"- task {r['id']:>3} [{r['kind']}] failed={r['failed']} transfers={r['transfers']} tool_errors={r['tool_errors']} end={r['term']}"
    )
    if r["missing"]:
        print(f"      missing writes: {json.dumps(r['missing'])[:300]}")
    if r["extra"]:
        print(f"      extra/wrong writes: {json.dumps(r['extra'])[:300]}")
    if r["comm"]:
        print(f"      not communicated: {r['comm']}")
