"""Compare two tau2 runs task by task: score, flips, and transfer behaviour."""

import json
import sys

A, B = sys.argv[1], sys.argv[2]


def load(run):
    sims = json.load(open(f"data/simulations/{run}/results.json"))["simulations"]
    out = {}
    for s in sims:
        if not s.get("reward_info"):
            continue
        transfers = sum(
            1
            for m in s["messages"]
            if m["role"] == "assistant"
            for c in (m.get("tool_calls") or [])
            if c["name"] == "transfer_to_human_agents"
        )
        out[s["task_id"]] = (s["reward_info"]["reward"], transfers)
    return out


a, b = load(A), load(B)
common = sorted(set(a) & set(b), key=lambda x: int(x) if x.isdigit() else x)
pa = sum(a[t][0] == 1 for t in common)
pb = sum(b[t][0] == 1 for t in common)
ta = sum(a[t][1] > 0 for t in common)
tb = sum(b[t][1] > 0 for t in common)
print(
    f"Tasks compared: {len(common)}  (only in {A}: {len(set(a) - set(b))}, only in {B}: {len(set(b) - set(a))})"
)
print(f"{'':28s}{A:>28s}{B:>28s}")
print(f"{'passed':28s}{pa:>28d}{pb:>28d}")
print(f"{'conversations with transfer':28s}{ta:>28d}{tb:>28d}")
fixed = [t for t in common if a[t][0] < 1 <= b[t][0]]
broke = [t for t in common if a[t][0] >= 1 > b[t][0]]
print(f"\nFixed (fail -> pass): {fixed}")
print(f"Broke (pass -> fail): {broke}")
still = [t for t in common if a[t][0] < 1 and b[t][0] < 1]
print(f"Still failing:        {still}")
