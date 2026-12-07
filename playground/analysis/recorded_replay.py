"""Run the v6 write-checkpoint code checks on every write recorded in past runs.

A block in a passing conversation would be a new failure; a block in a failing
one is a possible fix. No API calls.
"""

import collections
import json
import sys

from loguru import logger

from tau2.agent.my_agent import WRITE_TOOLS, check_write, collect_facts
from tau2.data_model.message import ToolMessage

logger.remove()
logger.add(sys.stderr, level="ERROR")

runs = [
    "baseline_airline_haiku_50merged",
    "my_agent_v3_airline50",
    "my_agent_v4_airline50",
    "my_agent_v5_airline50x3",
]
stats = collections.Counter()
flagged_pass = []
flagged_fail = []
for run in runs:
    for s in json.load(open(f"data/simulations/{run}/results.json"))["simulations"]:
        if not s.get("reward_info"):
            continue
        ok = s["reward_info"]["reward"] == 1
        msgs = []
        for m in s["messages"]:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    if c["name"] in WRITE_TOOLS:
                        p = check_write(c["name"], c["arguments"], collect_facts(msgs))
                        stats[("pass" if ok else "fail", bool(p))] += 1
                        if p:
                            (flagged_pass if ok else flagged_fail).append(
                                (run[-12:], s["task_id"], s.get("trial"), c["name"], p)
                            )
            if m["role"] == "tool":
                msgs.append(
                    ToolMessage(id="x", role="tool", content=m.get("content") or "")
                )
print(
    "writes in PASSING conversations: blocked",
    stats[("pass", True)],
    "of",
    stats[("pass", True)] + stats[("pass", False)],
)
print(
    "writes in FAILING conversations: blocked",
    stats[("fail", True)],
    "of",
    stats[("fail", True)] + stats[("fail", False)],
)
print("\nBlocked in passing conversations (would be new failures):")
for f in flagged_pass:
    print(" ", f)
print("\nBlocked in failing conversations (possible fixes):")
for f in flagged_fail:
    print(" ", f)
