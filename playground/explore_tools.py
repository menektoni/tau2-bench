"""Interactive airline tool explorer: play the agent yourself, no LLM involved.

Run:  UV_FROZEN=1 uv run python playground/explore_tools.py

Tool calls go through `env.get_response`, the same path the orchestrator uses
during a simulation, so you see exactly what an agent would see (errors too).
Nothing is saved: every session starts from a fresh copy of the database.
"""

import json
import shlex
import sys

from loguru import logger

from tau2.data_model.message import ToolCall
from tau2.domains.airline.environment import get_environment, get_tasks

# The tools log every call at DEBUG level; keep the console readable.
logger.remove()
logger.add(sys.stderr, level="ERROR")

HELP = """
Commands
  tools                       list the agent's tools (✏️ = changes data)
  schema <tool>               show exactly what the LLM sees for that tool
  <tool> key=value ...        call a tool, e.g.  get_user_details user_id=mia_li_3668
  <tool> {"json": "args"}     same, with JSON args (needed for lists/objects)
  changes                     what your write calls changed vs. the start
  task <id>                   show a task: the customer's script + expected actions
  policy [word]               print the policy, or only lines containing <word>
  reset                       fresh database (undo everything)
  help | quit
""".strip()

WRITE_TOOLS = {
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
}


def new_env():
    env = get_environment()
    return env, env.tools.db.model_dump(mode="json")


def schema_of(tool):
    s = tool.openai_schema
    return s() if callable(s) else s


def parse_args(rest: str) -> dict:
    """Accept either a JSON object or key=value pairs (values parsed as JSON if possible)."""
    rest = rest.strip()
    if not rest:
        return {}
    if rest.startswith("{"):
        return json.loads(rest)
    args = {}
    for part in shlex.split(rest):
        key, _, raw = part.partition("=")
        try:
            args[key] = json.loads(raw)
        except json.JSONDecodeError:
            args[key] = raw
    return args


def show_changes(start: dict, now: dict) -> None:
    found = False
    for table in ("users", "reservations"):
        for key, row in now[table].items():
            before = start[table].get(key)
            if before == row:
                continue
            found = True
            if before is None:
                print(f"  + new {table[:-1]} {key}")
                continue
            for field, value in row.items():
                if before.get(field) != value:
                    print(f"  ~ {table[:-1]} {key}.{field}:")
                    print(f"      before: {json.dumps(before.get(field))[:200]}")
                    print(f"      after:  {json.dumps(value)[:200]}")
    if not found:
        print("  (no changes: the database is identical to the start)")


def show_task(task_id: str) -> None:
    tasks = {t.id: t for t in get_tasks()}
    task = tasks.get(task_id)
    if task is None:
        print(f"No task {task_id!r}. Valid ids: {', '.join(sorted(tasks, key=int))}")
        return
    instr = task.user_scenario.instructions
    print("CUSTOMER SCRIPT (the agent never sees this):")
    for field in ("reason_for_call", "known_info", "task_instructions"):
        value = getattr(instr, field, None)
        if value:
            print(f"  [{field}]\n    " + value.strip().replace("\n", "\n    "))
    print("EXPECTED ACTIONS (the answer key):")
    for a in task.evaluation_criteria.actions or []:
        mark = "✏️ " if a.name in WRITE_TOOLS else "   "
        print(f"  {mark}{a.name}({json.dumps(a.arguments)})")
    if task.evaluation_criteria.communicate_info:
        print(f"MUST TELL THE CUSTOMER: {task.evaluation_criteria.communicate_info}")


def main() -> None:
    env, start = new_env()
    tools = {t.name: t for t in env.get_tools()}
    print("Airline tool explorer. You are the agent. Type 'help' for commands.")
    while True:
        try:
            line = input("\nagent> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        if cmd in ("quit", "exit"):
            break
        if cmd == "help":
            print(HELP)
        elif cmd == "tools":
            for name, tool in tools.items():
                desc = schema_of(tool)["function"]["description"].split("\n")[0]
                print(f"  {'✏️ ' if name in WRITE_TOOLS else '   '}{name:32s} {desc}")
        elif cmd == "schema":
            if rest.strip() in tools:
                print(json.dumps(schema_of(tools[rest.strip()]), indent=2))
            else:
                print("Usage: schema <tool name>  (see 'tools')")
        elif cmd == "changes":
            show_changes(start, env.tools.db.model_dump(mode="json"))
        elif cmd == "task":
            show_task(rest.strip())
        elif cmd == "policy":
            word = rest.strip().lower()
            for i, text in enumerate(env.get_policy().splitlines(), 1):
                if not word or word in text.lower():
                    print(f"{i:4d}  {text}")
        elif cmd == "reset":
            env, start = new_env()
            tools = {t.name: t for t in env.get_tools()}
            print("Database reset to the original state.")
        elif cmd in tools:
            try:
                args = parse_args(rest)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"Could not parse arguments: {e}")
                continue
            resp = env.get_response(ToolCall(name=cmd, arguments=args))
            label = "TOOL ERROR (agent sees this)" if resp.error else "TOOL RESULT"
            print(f"{label}:")
            try:
                print(json.dumps(json.loads(resp.content), indent=2)[:4000])
            except (json.JSONDecodeError, TypeError):
                print(resp.content[:4000])
        else:
            print(f"Unknown command {cmd!r}. Type 'help'.")


if __name__ == "__main__":
    main()
