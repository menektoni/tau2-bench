"""Replay every task's gold actions in a fresh airline env and run the v6 code
checks before each write, with the user and reservation looked up first (as the
agent would). Any problem reported here = the checkpoint would block a correct action."""

import json
import sys

from loguru import logger

from tau2.agent.my_agent import WRITE_TOOLS, check_write, collect_facts
from tau2.data_model.message import ToolCall, ToolMessage
from tau2.domains.airline.environment import get_environment

logger.remove()
logger.add(sys.stderr, level="ERROR")

tasks = json.load(open("data/tau2/domains/airline/tasks.json"))
n_writes = 0
bad = []
for t in tasks:
    env = get_environment()
    msgs = []

    def call(name, args):
        r = env.get_response(ToolCall(id="x", name=name, arguments=args))
        msgs.append(ToolMessage(id="x", role="tool", content=r.content))
        return r

    for a in t["evaluation_criteria"].get("actions") or []:
        name, args = a["name"], a["arguments"]
        if name in WRITE_TOOLS:
            uid = args.get("user_id")
            if args.get("reservation_id"):
                r = json.loads(
                    call(
                        "get_reservation_details",
                        {"reservation_id": args["reservation_id"]},
                    ).content
                )
                uid = r.get("user_id", uid)
            if uid:
                call("get_user_details", {"user_id": uid})
            n_writes += 1
            probs = check_write(name, args, collect_facts(msgs))
            if probs:
                bad.append((t["id"], name, probs))
        call(name, args)
print(f"gold writes checked: {n_writes}, blocked: {len(bad)}")
for b in bad:
    print(" ", b)
