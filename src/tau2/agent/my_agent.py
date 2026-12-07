"""My own τ-bench agent.

Built on top of the stock `LLMAgent`: it reuses the same turn loop (history ->
LLM -> reply or tool call) and only changes what is written here.

Version history:
- v1: transfer discipline (pattern 1: escalating to a human too easily).
- v2: metro-area matching with customer confirmation (pattern 3: missing that
  an airport serves the city the customer named).
- v3: policy notes (cross-references between policy sections, starting with
  insurance-covered reasons) and an automatic "allowed paths" expert: when a
  draft reply declines a request, a second LLM call looks for policy-compliant
  ways to reach the customer's goal, and the agent rewrites its reply to offer
  them (pattern 2: missing an allowed workaround).
- v4: expert fixes after the v3 run. Removed a wrong hint ("change the cabin
  first, then the flights"), added a no-loophole rule, and narrowed the
  trigger: a short check now confirms the draft really declines the
  customer's request before the expert is consulted.
- v5: a to-do tracker (pattern 4: losing track of a request). After every
  customer message, a separate LLM call updates a list of the customer's
  requests (open, done, declined) and conditions (budget, payment, times,
  "cheapest"). The list reaches the agent as a private note before each reply,
  and code blocks one transfer to a human while requests are still open.
  Also fixes a v4 bug: the no-loophole rule now only limits paths the expert
  proposes, not a sequence of allowed actions the customer asks for (task 7).
- v6: fixes after the v5 run. The tracker no longer records "talk to a human"
  as a request, and open requests are closed by declining, never by
  transferring (transfers went up in v5). The expert no longer proposes
  bookings or changes the customer did not ask for (task 19). A policy note
  says to take the account holder's details from the profile (task 35).
  Money: calculations go through the calculate tool, and totals say what they
  include (task 7). A write checkpoint: before any action that changes the
  database reaches the environment, code checks it against the policy and the
  data already fetched (payment methods, bag allowance, basic economy, passenger
  details). A blocked action is sent back to the agent (flipping tasks failed
  on one wrong write). An LLM review of writes was tried and dropped: on
  recorded writes it blocked 1 of 40 correct ones and caught only 1 of 18
  wrong ones.

The domain policy itself is never edited: it is part of the benchmark.
"""

import json
import re
from typing import Optional

from loguru import logger
from pydantic import Field

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import AGENT_INSTRUCTION, LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.utils.llm_utils import generate

# --- Agent instructions (prompt changes) -------------------------------------

TRANSFER_DISCIPLINE = """
Transferring to a human agent ends your part of the conversation, so treat it as a last resort:
- A request that the policy does not allow IS within the scope of your actions: explain the relevant rule clearly and politely, and do not transfer.
- A customer insisting, being frustrated, or asking for a human or a supervisor is not, by itself, a reason to transfer. First make sure you have offered every option the policy allows.
- Before transferring, check whether the customer has other requests you can still handle, and handle them first.
- Transfer only when the customer needs something that none of your tools can do and the policy says requires a human.
""".strip()

METRO_AREA_MATCHING = """
Customers usually name cities, while reservations and flights use airport codes:
- A city can be served by several airports, and an airport's name in the data may not be the city's name. Use your own knowledge of which airports serve the city or metropolitan area the customer named, not only the city label in the data.
- When you identify a reservation or flight through that kind of match, rather than an exact one, tell the customer which airports it uses and ask them to confirm it is the right one before acting on it.
""".strip()

# Cross-references between parts of the policy. Each note only connects rules
# the policy already contains; it never adds a rule of its own.
POLICY_NOTES = """
- Insurance-covered cancellations. The cancellation rules allow a refund when "the reason for cancellation is covered by insurance". What insurance covers is defined in the travel insurance rules under booking: health or weather reasons. So when a customer with travel insurance wants to cancel, establish the reason first, as the cancellation rules require, and check whether it is health or weather. Ask for the reason neutrally ("What's the reason for the cancellation?"). Never suggest which reasons are covered before the customer gives theirs.
- Passenger details for bookings. The booking rules require each passenger's first name, last name and date of birth. For the account holder, these are in the user profile (get_user_details); for saved passengers, they are in the profile's saved passengers. Take them from there and confirm them with the customer instead of asking for them. Ask the customer only for passengers who are not in the profile, and if a customer doesn't know a detail that is in the profile, use the profile. Make sure you match the right person: a saved passenger with a similar name is a different person.
""".strip()

MONEY = """
Money:
- Do every money calculation (totals, price differences, refunds, baggage fees) with the calculate tool, not in your head.
- When you give a total, say which reservations or items it includes.
""".strip()

MY_AGENT_INSTRUCTION = (
    f"{AGENT_INSTRUCTION}\n\n{TRANSFER_DISCIPLINE}\n\n{METRO_AREA_MATCHING}\n\n{MONEY}"
)

SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
<policy_notes>
{policy_notes}
</policy_notes>
""".strip()

# --- The "allowed paths" expert (control-flow change) ------------------------

EXPERT_SYSTEM_PROMPT = """
You are an expert on the airline policy below. A customer service agent is about to send a reply that declines, in whole or in part, something the customer asked for. Your only job is to check whether the policy allows another way to reach what the customer actually wants.

How to review:
1. State the customer's underlying goal: what they want to end up with, not only the action they named.
2. Check whether a combination of actions the policy allows reaches that goal. Typical combinations:
   - Cancel the reservation and make a new booking. Check cancellation eligibility precisely against the current time given in the policy: booked within the last 24 hours (compute the hours from the reservation's created_at), business cabin, flight cancelled by the airline, or travel insurance with a covered reason.
   - A new booking accepts different payment combinations than a modification does.
3. Use only facts that appear in the conversation or tool results. If a needed fact is missing (for example the cancellation reason when the customer has insurance), say that the agent must ask for it, neutrally.
4. Every path must be fully compliant with the policy. Never suggest bending a rule, and never suggest transferring to a human.
5. No loopholes. A path does not count if one step only serves to get around a restriction in another rule, for example upgrading the cabin just to make a cancellation or a flight change possible. Each rule applies to what the customer actually wants to do. If no honest path exists, answer KEEP. This applies only to paths you propose: if the customer explicitly asks for a sequence of actions, check each action against the policy on its own, and if each one is allowed, the path is valid.
6. Stay within what the customer wants. Do not propose new bookings, extra changes or extra purchases the customer did not ask for. If the customer has said what they will do themselves (for example "I'll book again myself later"), respect it.

Answer in exactly this format:
VERDICT: KEEP or REVISE
ADVICE: if KEEP, one sentence on why the draft is right. If REVISE, the allowed path(s): each step, the policy rule that allows it, the net cost or refund for the customer if it can be computed, and any fact the agent still has to ask for.

<policy>
{domain_policy}
</policy>
<policy_notes>
{policy_notes}
</policy_notes>
""".strip()

EXPERT_REQUEST = """
<conversation>
{transcript}
</conversation>
<draft_reply>
{draft}
</draft_reply>
""".strip()

EXPERT_ADVICE_FOR_AGENT = """
Before your reply was sent, a policy expert reviewed it and found allowed options you did not offer:

{advice}

Rewrite your reply. Offer these options to the customer proactively: for each, say what you would do, why the policy allows it, and the net cost or refund if known. If the advice says a fact is missing, ask the customer for it first. Do not perform any action that changes a reservation until the customer explicitly confirms. Do not mention the expert or this review.
""".strip()

# Two filters before the expert. First a free one: the draft must contain
# refusal wording. Then a short LLM check: does the draft actually decline what
# the customer asked for, without an allowed alternative already in it?
DECLINE_CHECK_PROMPT = """
You classify a customer service agent's draft reply. Answer YES only if the draft declines, in whole or in part, something the customer asked for (says it cannot be done or is not allowed) and does not already offer an alternative that gets the customer what they want. Answer NO for anything else: questions, confirmations, information, apologies, explanations of a fee, or a refusal that already comes with an alternative.

Answer with exactly one word: YES or NO.
""".strip()

DECLINE_CHECK_REQUEST = """
<last_customer_message>
{customer}
</last_customer_message>
<draft_reply>
{draft}
</draft_reply>
""".strip()

REFUSAL_PATTERN = re.compile(
    r"\b(can[’']?t|cannot|can not|unable to|not able to|won[’']?t be able|"
    r"(?:is|isn[’']?t|is not|are not|aren[’']?t) (?:possible|allowed|permitted|eligible)|"
    r"not (?:possible|allowed|permitted|eligible)|unfortunately)\b",
    re.IGNORECASE,
)

MAX_EXPERT_CONSULTS = 3  # per conversation

# --- The to-do tracker (control-flow change, v5) ------------------------------

TRACKER_PROMPT = """
You keep the to-do list for a customer service conversation at an airline. You never talk to the customer. You only update the list.

The list has two kinds of items:
- request: something the customer wants done or wants to know (change a flight, cancel a reservation, add bags, the total cost of their trips, ...). Status: open, done, or declined.
- condition: a constraint the customer set on how things are done (a budget, which card or gift card to pay with, departure or arrival times, nonstop only, cheapest option, which passengers, ...). Conditions have status "active".

How to update:
1. Add every new request or condition in the new part of the conversation. Write each one specifically, with the reservation ids, flights, dates and amounts mentioned.
2. Mark a request "done" only when the agent has completed it: the tool call succeeded, or the information was given to the customer.
3. Mark a request "declined" only when the agent has told the customer it cannot be done and why, and the customer has not asked for an alternative. Put the reason in "note".
4. If the customer drops or replaces a request, mark it declined with the note "customer withdrew" and add the new one.
5. Keep every item that is still valid. Do not invent requests the customer did not make.
6. Asking to speak to a human, a supervisor, a manager or "someone else" is never a request on the list. Record what the customer wants to achieve instead (for example "Add insurance to reservation PEP4E0"), and leave the decision about transfers to the agent.

Answer with JSON only, in exactly this shape:
{"items": [{"kind": "request" or "condition", "text": "...", "status": "open" or "done" or "declined" or "active", "note": "..."}]}
""".strip()

TRACKER_REQUEST = """
<current_list>
{current}
</current_list>
<new_part_of_conversation>
{transcript}
</new_part_of_conversation>
""".strip()

TODO_NOTE = """
Private note, not visible to the customer: the customer's requests and conditions so far.

{items}

Work through every open request. Respect every condition when you choose flights, cabins, prices and payment. Before you end the conversation or transfer, make sure each open request is either done or clearly declined with the policy reason. If the policy does not allow an open request, close it by declining it and explaining the rule. Never close a request by transferring.
""".strip()

TRANSFER_GATE_NOTE = """
You were about to transfer the customer to a human agent, but these requests are still open:

{items}

Do not transfer yet. Handle each open request you can with your tools, or tell the customer clearly why the policy does not allow it. Transfer only if something remains that only a human agent can do.
""".strip()

TRANSFER_TOOL = "transfer_to_human_agents"
VALID_KINDS = {"request", "condition"}
VALID_STATUSES = {"open", "done", "declined", "active"}
# Code backstop for tracker rule 6: a "talk to a human" item never reaches the list.
HUMAN_REQUEST = re.compile(
    r"\b(human agent|human|supervisor|manager|transfer|representative|"
    r"escalat\w*|real person|live agent)\b",
    re.IGNORECASE,
)

# --- The write checkpoint (control-flow change, v6) ---------------------------

WRITE_TOOLS = {
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
}
POLICY_DATE = "2024-05-15"  # the policy's current date
# Free checked bags per passenger, from the policy: membership -> cabin -> bags.
FREE_BAGS = {
    "regular": {"basic_economy": 0, "economy": 1, "business": 2},
    "silver": {"basic_economy": 1, "economy": 2, "business": 3},
    "gold": {"basic_economy": 2, "economy": 3, "business": 4},
}
MAX_WRITE_BLOCKS = 3  # per conversation, so a wrong block can't loop forever

WRITE_BLOCKED_NOTE = """
Your action was not executed, because a check found a problem with it:

{problems}

Fix the action, or go back to the customer: explain what changes, list the exact details again, and get their explicit confirmation before you try again.
""".strip()


def looks_like_refusal(text: Optional[str]) -> bool:
    """True if a customer-facing reply sounds like it declines something."""
    return bool(text) and bool(REFUSAL_PATTERN.search(text))


def last_customer_message(messages: list[Message]) -> str:
    """The most recent customer message, or an empty string."""
    for m in reversed(messages):
        if isinstance(m, UserMessage) and m.content:
            return m.content
    return ""


def render_transcript(
    messages: list[Message], max_tool_chars: Optional[int] = None
) -> str:
    """Plain-text view of the conversation, including tool calls and results."""
    lines = []
    for m in messages:
        if isinstance(m, UserMessage):
            lines.append(f"CUSTOMER: {m.content}")
        elif isinstance(m, AssistantMessage):
            for call in m.tool_calls or []:
                lines.append(f"AGENT CALLED TOOL {call.name}({call.arguments})")
            if m.content:
                lines.append(f"AGENT: {m.content}")
        elif isinstance(m, ToolMessage):
            content = m.content or ""
            if max_tool_chars and len(content) > max_tool_chars:
                content = content[:max_tool_chars] + " ..."
            lines.append(f"TOOL RESULT: {content}")
    return "\n".join(lines)


def parse_expert(text: str) -> tuple[str, str]:
    """Return (verdict, advice) from the expert's reply; KEEP if unparseable."""
    verdict = "REVISE" if re.search(r"VERDICT:\s*REVISE", text or "") else "KEEP"
    match = re.search(r"ADVICE:\s*(.*)", text or "", re.DOTALL)
    return verdict, (match.group(1).strip() if match else (text or "").strip())


def parse_todo(text: str) -> Optional[list[dict]]:
    """Parse the tracker's JSON answer; None if it is not a valid list."""
    text = text or ""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        items = json.loads(text[start : end + 1]).get("items")
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(items, list):
        return None
    clean = []
    for it in items:
        if not isinstance(it, dict) or not str(it.get("text", "")).strip():
            continue
        if HUMAN_REQUEST.search(str(it["text"])):
            continue
        kind = it.get("kind") if it.get("kind") in VALID_KINDS else "request"
        status = it.get("status") if it.get("status") in VALID_STATUSES else "open"
        if kind == "condition":
            status = "active"
        elif status == "active":
            status = "open"
        clean.append(
            {
                "kind": kind,
                "text": str(it["text"]).strip(),
                "status": status,
                "note": str(it.get("note") or "").strip(),
            }
        )
    return clean


def open_requests(todo: list[dict]) -> list[dict]:
    return [i for i in todo if i["kind"] == "request" and i["status"] == "open"]


def render_todo(items: list[dict]) -> str:
    """One line per item, e.g. 'OPEN  Change flight ...' or 'CONDITION  ...'."""
    lines = []
    for i in items:
        label = "CONDITION" if i["kind"] == "condition" else i["status"].upper()
        note = f" ({i['note']})" if i.get("note") else ""
        lines.append(f"- {label}: {i['text']}{note}")
    return "\n".join(lines)


def collect_facts(messages: list[Message]) -> dict:
    """The latest user and reservation records seen in tool results."""
    users, reservations = {}, {}
    for m in messages:
        if not isinstance(m, ToolMessage) or not m.content:
            continue
        try:
            data = json.loads(m.content)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        if "reservation_id" in data and "flights" in data and "cabin" in data:
            reservations[data["reservation_id"]] = data
        elif "user_id" in data and "payment_methods" in data:
            users[data["user_id"]] = data
    return {"users": users, "reservations": reservations}


def _as_dict(x) -> dict:
    return x if isinstance(x, dict) else getattr(x, "model_dump", lambda: {})()


def _free_bags(user: Optional[dict], cabin: str, passengers: int) -> Optional[int]:
    per = FREE_BAGS.get((user or {}).get("membership"), {}).get(cabin)
    return None if per is None else per * passengers


def check_write(name: str, args: dict, facts: dict) -> list[str]:
    """Policy checks that code can do exactly. Only checks facts it has seen;
    anything it cannot verify is left to the agent and the review."""
    problems = []
    res = facts["reservations"].get(args.get("reservation_id"))
    user_id = args.get("user_id") or (res or {}).get("user_id")
    user = facts["users"].get(user_id)
    methods = (user or {}).get("payment_methods", {})

    def payment_known(pid: str):
        if user is not None and pid not in methods:
            problems.append(
                f"Payment method {pid} is not in the customer's profile. "
                "All payment methods must already be in the profile."
            )

    if name == "update_reservation_flights":
        pid = args.get("payment_id", "")
        payment_known(pid)
        if methods.get(pid, {}).get("source") == "certificate":
            problems.append(
                "A flight change must be paid with a single gift card or credit "
                "card, not a travel certificate."
            )
        if res is not None:
            old = {(f["flight_number"], f["date"]) for f in res["flights"]}
            new = {
                (_as_dict(f).get("flight_number"), _as_dict(f).get("date"))
                for f in args.get("flights", [])
            }
            if res["cabin"] == "basic_economy" and new != old:
                problems.append(
                    "This reservation is basic economy, and basic economy flights "
                    "cannot be modified. A cabin change is allowed only with the "
                    "same flights."
                )
            if args.get("cabin") != res["cabin"] and any(
                f["date"] < POLICY_DATE for f in res["flights"]
            ):
                problems.append(
                    "The cabin cannot be changed: a flight in this reservation "
                    "has already been flown."
                )

    elif name == "update_reservation_baggages":
        payment_known(args.get("payment_id", ""))
        if res is not None:
            total = args.get("total_baggages", 0)
            if total < res.get("total_baggages", 0):
                problems.append("Checked bags can be added but not removed.")
            free = _free_bags(user, res["cabin"], len(res["passengers"]))
            if free is not None and args.get("nonfree_baggages") != max(
                0, total - free
            ):
                problems.append(
                    f"With {total} bags in total and {free} free bags for this "
                    f"reservation ({user['membership']} member, {res['cabin']}, "
                    f"{len(res['passengers'])} passengers), nonfree_baggages "
                    f"should be {max(0, total - free)}."
                )

    elif name == "book_reservation":
        pays = [_as_dict(p) for p in args.get("payment_methods", [])]
        kinds = {"certificate": 0, "credit_card": 0, "gift_card": 0}
        for p in pays:
            pid = p.get("payment_id", "")
            payment_known(pid)
            m = methods.get(pid)
            if m:
                kinds[m["source"]] = kinds.get(m["source"], 0) + 1
                if "amount" in m and p.get("amount", 0) > m["amount"]:
                    problems.append(
                        f"{pid} has a balance of {m['amount']}, less than the "
                        f"{p.get('amount')} charged to it."
                    )
        if kinds["certificate"] > 1 or kinds["credit_card"] > 1:
            problems.append(
                "A booking can use at most one travel certificate and at most "
                "one credit card."
            )
        if kinds["gift_card"] > 3:
            problems.append("A booking can use at most three gift cards.")
        passengers = [_as_dict(p) for p in args.get("passengers", [])]
        free = _free_bags(user, args.get("cabin"), len(passengers))
        total = args.get("total_baggages", 0)
        if free is not None and args.get("nonfree_baggages") != max(0, total - free):
            problems.append(
                f"With {total} bags in total and {free} free bags "
                f"({user['membership']} member, {args.get('cabin')}, "
                f"{len(passengers)} passengers), nonfree_baggages should be "
                f"{max(0, total - free)}."
            )
        if user is not None:
            known = [{**user.get("name", {}), "dob": user.get("dob")}]
            known += user.get("saved_passengers", [])
            for p in passengers:
                for k in known:
                    same = (
                        p.get("first_name", "").lower()
                        == str(k.get("first_name", "")).lower()
                        and p.get("last_name", "").lower()
                        == str(k.get("last_name", "")).lower()
                    )
                    if same and k.get("dob") and p.get("dob") != k["dob"]:
                        problems.append(
                            f"The profile gives {p.get('first_name')} "
                            f"{p.get('last_name')}'s date of birth as {k['dob']}, "
                            f"not {p.get('dob')}."
                        )
    return problems


def is_write(message: AssistantMessage) -> bool:
    return any(c.name in WRITE_TOOLS for c in (message.tool_calls or []))


def is_transfer(message: AssistantMessage) -> bool:
    return any(c.name == TRANSFER_TOOL for c in (message.tool_calls or []))


def _sum_costs(*messages: Optional[AssistantMessage]) -> Optional[float]:
    costs = [m.cost for m in messages if m is not None and m.cost is not None]
    return sum(costs) if costs else None


class MyAgentState(LLMAgentState):
    """LLMAgentState plus the expert counter and the to-do list."""

    expert_consults: int = 0
    todo: list[dict] = Field(default_factory=list)
    todo_seen: int = 0  # messages already read by the tracker
    transfer_gate_used: bool = False
    write_blocks: int = 0


class MyAgent(LLMAgent):
    """LLMAgent with my own instructions, policy notes and an expert review."""

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(
            agent_instruction=MY_AGENT_INSTRUCTION,
            domain_policy=self.domain_policy,
            policy_notes=POLICY_NOTES,
        )

    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> MyAgentState:
        base = super().get_init_state(message_history)
        return MyAgentState(
            system_messages=base.system_messages, messages=base.messages
        )

    # --- v5: to-do tracker helpers -------------------------------------------

    def _update_todo(self, state: MyAgentState) -> Optional[AssistantMessage]:
        """Run the tracker on the messages it hasn't read yet."""
        new = state.messages[state.todo_seen :]
        if not new:
            return None
        reply = generate(
            model=self.llm,
            messages=[
                SystemMessage(role="system", content=TRACKER_PROMPT),
                UserMessage(
                    role="user",
                    content=TRACKER_REQUEST.format(
                        current=json.dumps({"items": state.todo}, indent=1),
                        transcript=render_transcript(new, max_tool_chars=1500),
                    ),
                ),
            ],
            call_name="todo_tracker",
            **self.llm_args,
        )
        items = parse_todo(reply.content)
        if items is None:
            logger.warning("To-do tracker returned no valid list; keeping the old one")
        else:
            state.todo = items
            state.todo_seen = len(state.messages)
        return reply

    def _respond(
        self, state: MyAgentState, call_name: str, extra: Optional[list] = None
    ) -> AssistantMessage:
        """The agent's own LLM call, with the to-do note added after the history."""
        notes = []
        if state.todo:
            notes.append(
                SystemMessage(
                    role="system",
                    content=TODO_NOTE.format(items=render_todo(state.todo)),
                )
            )
        return generate(
            model=self.llm,
            tools=self.tools,
            messages=state.system_messages + state.messages + notes + (extra or []),
            call_name=call_name,
            **self.llm_args,
        )

    def _generate_next_message(
        self, message: ValidAgentInputMessage, state: MyAgentState
    ) -> AssistantMessage:
        if isinstance(message, UserMessage) and message.is_audio:
            raise ValueError("User message cannot be audio. Use VoiceLLMAgent instead.")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        spent: list[Optional[AssistantMessage]] = []  # extra calls, for the cost
        trace: dict = {}

        # 1. v5: a new customer message updates the to-do list.
        if isinstance(message, UserMessage):
            spent.append(self._update_todo(state))

        # 2. Draft a reply, with the to-do list in view.
        draft = self._respond(state, call_name="agent_response")

        # 3. v5 transfer gate: once per conversation, a transfer is blocked while
        #    requests are still open. The tracker first catches up on what the
        #    agent did since the last customer message.
        if is_transfer(draft) and not state.transfer_gate_used:
            spent.append(self._update_todo(state))
            still_open = open_requests(state.todo)
            if still_open:
                state.transfer_gate_used = True
                spent.append(draft)
                gate = SystemMessage(
                    role="system",
                    content=TRANSFER_GATE_NOTE.format(items=render_todo(still_open)),
                )
                draft = self._respond(
                    state, call_name="agent_response_after_gate", extra=[gate]
                )
                trace["my_agent_gate"] = {"open": [i["text"] for i in still_open]}

        # 4. v6 write checkpoint: database-changing actions are checked first.
        draft = self._checkpoint(draft, state, spent, trace)

        final = self._review_refusal(draft, state, spent, trace)

        # Keep traces in the saved trajectory for analysis.
        trace["my_agent_todo"] = [dict(i) for i in state.todo]
        final.raw_data = {**(final.raw_data or {}), **trace}
        final.cost = _sum_costs(*spent, final)
        return final

    def _checkpoint(
        self, draft: AssistantMessage, state: MyAgentState, spent: list, trace: dict
    ) -> AssistantMessage:
        """Check write actions before they reach the environment. A blocked
        draft goes back to the agent with the problems; at most
        MAX_WRITE_BLOCKS blocks per conversation."""
        blocks = []
        while is_write(draft) and state.write_blocks < MAX_WRITE_BLOCKS:
            facts = collect_facts(state.messages)
            problems = []
            for call in draft.tool_calls:
                if call.name in WRITE_TOOLS:
                    problems += check_write(call.name, call.arguments or {}, facts)
            if not problems:
                break
            state.write_blocks += 1
            blocks.append(
                {
                    "action": [
                        {"name": c.name, "arguments": c.arguments}
                        for c in draft.tool_calls
                    ],
                    "problems": problems,
                }
            )
            spent.append(draft)
            note = SystemMessage(
                role="system",
                content=WRITE_BLOCKED_NOTE.format(
                    problems="\n".join(f"- {p}" for p in problems)
                ),
            )
            draft = self._respond(
                state, call_name="agent_response_after_checkpoint", extra=[note]
            )
        if blocks:
            trace["my_agent_checkpoint"] = blocks
        return draft

    def _review_refusal(
        self,
        draft: AssistantMessage,
        state: MyAgentState,
        spent: list,
        trace: dict,
    ) -> AssistantMessage:
        """v3/v4 expert flow: only real refusals reach the expert."""
        # Tool calls and replies that don't decline anything go straight out.
        if draft.is_tool_call() or not looks_like_refusal(draft.content):
            return draft
        if state.expert_consults >= MAX_EXPERT_CONSULTS:
            return draft

        # Short check: does the draft really decline the customer's request?
        check = generate(
            model=self.llm,
            messages=[
                SystemMessage(role="system", content=DECLINE_CHECK_PROMPT),
                UserMessage(
                    role="user",
                    content=DECLINE_CHECK_REQUEST.format(
                        customer=last_customer_message(state.messages),
                        draft=draft.content,
                    ),
                ),
            ],
            call_name="decline_check",
            **self.llm_args,
        )
        spent.append(check)
        if not (check.content or "").strip().upper().startswith("YES"):
            return draft
        state.expert_consults += 1

        # Ask the expert whether an allowed path exists.
        expert_reply = generate(
            model=self.llm,
            messages=[
                SystemMessage(
                    role="system",
                    content=EXPERT_SYSTEM_PROMPT.format(
                        domain_policy=self.domain_policy, policy_notes=POLICY_NOTES
                    ),
                ),
                UserMessage(
                    role="user",
                    content=EXPERT_REQUEST.format(
                        transcript=render_transcript(state.messages),
                        draft=draft.content,
                    ),
                ),
            ],
            call_name="expert_review",
            **self.llm_args,
        )
        spent.append(expert_reply)
        verdict, advice = parse_expert(expert_reply.content or "")
        trace["my_agent_expert"] = {
            "verdict": verdict,
            "advice": advice,
            "draft": draft.content,
        }
        logger.debug(f"Expert verdict {verdict}: {advice[:200]}")

        # KEEP: send the draft. REVISE: regenerate with the advice in view.
        if verdict == "KEEP":
            return draft
        spent.append(draft)
        advice_note = SystemMessage(
            role="system", content=EXPERT_ADVICE_FOR_AGENT.format(advice=advice)
        )
        return self._respond(
            state, call_name="agent_response_after_expert", extra=[advice_note]
        )


def create_my_agent(tools, domain_policy, **kwargs):
    """Factory used by the registry; same contract as `create_llm_agent`."""
    return MyAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        additional_stop_tool_names=kwargs.get(
            "additional_stop_tool_names", frozenset()
        ),
    )
