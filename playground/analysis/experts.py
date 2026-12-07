"""List my_agent expert reviews in a run: python experts.py RUN [TASK_IDS...]."""

import json
import sys

sims = json.load(open(f"data/simulations/{sys.argv[1]}/results.json"))["simulations"]
only = set(sys.argv[2:])
tot = rev = 0
tasks_with = 0
for s in sorted(sims, key=lambda s: int(s["task_id"])):
    recs = [
        m["raw_data"]["my_agent_expert"]
        for m in s["messages"]
        if m["role"] == "assistant"
        and isinstance(m.get("raw_data"), dict)
        and "my_agent_expert" in m["raw_data"]
    ]
    tot += len(recs)
    rev += sum(r["verdict"] == "REVISE" for r in recs)
    tasks_with += bool(recs)
    if only and s["task_id"] not in only:
        continue
    ri = s["reward_info"]
    print(
        f"\n### task {s['task_id']} reward={ri['reward']} consults={len(recs)} verdicts={[r['verdict'] for r in recs]}"
    )
    for k, v in (ri.get("reward_breakdown") or {}).items():
        print("  ", k, v)
    for r in recs:
        if r["verdict"] == "REVISE":
            print(
                "   DRAFT:",
                r["draft"][:250].replace("\n", " "),
                "\n   ADVICE:",
                r["advice"][:600].replace("\n", " "),
            )
print(
    f"\nTOTAL consults={tot} revise={rev} tasks_with_consult={tasks_with}/{len(sims)}"
)
