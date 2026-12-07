# my_agent: iteration log

A record of how `my_agent` (`src/tau2/agent/my_agent.py`) was built and measured on the
τ-bench **airline** domain: what each version changed, why, what it scored, and which ideas
were tried and dropped. All work is agent-side; the benchmark's policy, tools and tasks were
never edited.

Conversation-by-conversation results for every run are in the
[τ-bench Run Log](https://claude.ai/artifact/FdLLyt1XvTfo1JCbhrbC6a) (private page).

## Setup (identical for every comparable run)

| | |
|---|---|
| Agent model | Claude Haiku 5.5 (`anthropic/claude-haiku-5-5`, default sampling; it rejects `temperature`) |
| Simulated customer | Claude Haiku 5.5 |
| Communicate judge | Claude Sonnet 5.5 (the default judge needs an OpenAI key) |
| Domain | airline, 50 tasks (`base` split) |
| Reward | product of the DB check (final database equals the one produced by the gold actions) and the communicate check (required facts were told to the customer) |

Command pattern:

```bash
UV_FROZEN=1 uv run tau2 run --domain airline --agent my_agent \
  --agent-llm anthropic/claude-haiku-5-5 --agent-llm-args '{}' \
  --user-llm anthropic/claude-haiku-5-5 --user-llm-args '{}' \
  --communicate-judge '{"model": "anthropic/claude-sonnet-5-5", "model_args": {}}' \
  --num-trials 3 --max-concurrency 4 --max-retries 8 --retry-delay 30
```

## Final results (50 tasks × 3 tries = 150 conversations each)

| | Built-in `llm_agent` | v5 | **v6** |
|---|---|---|---|
| pass^1 (average success per conversation) | 80.0% | 80.0% | **84.0%** |
| pass^3 (tasks passed on all 3 tries) | 66% (33) | 70% (35) | **78% (39)** |
| Passed per try | 43 / 38 / 39 | 42 / 40 / 38 | 43 / 41 / 42 |
| Conversations ending in a transfer to a human | 55% (82) | 25% (38) | **15% (22)** |
| Tasks failing on every try | 7, 32, 39, 44 | 7, 19, 32, 35, 39 | 7, 32, 33, 39, 44 |

Paired bootstrap over tasks (v6 minus built-in agent, 95% interval):

- pass^1: **+4 points** (−4 to +11): pointing the right way, not significant.
- pass^3: **+12 points** (−2 to +26): pointing the right way, borderline.
- transfer rate: **−40 points** (−52 to −28): a clear, real effect.

Only one task in the set (task 13) expects a transfer, so most of the built-in agent's
transfers were unnecessary.

## Version history

| Version | Change | Targeted | Result (run) |
|---|---|---|---|
| stock | Built-in `llm_agent` | — | 43/50 on a single try; 80% pass^1 over 3 tries |
| v1 | Transfer discipline in the instructions: a refused request is in scope; insisting is not a reason to transfer; finish other requests first | P1 over-escalation | 29/34 (same as stock on those 34); transfers 15 → 5 |
| v2 | Metro-area matching using the model's world knowledge, always confirmed with the customer | P3 city/airport (e.g. "New York" → EWR) | Merged into v3, never run alone |
| v3 | + Policy note (insurance covers health/weather; ask the reason neutrally) + automatic Haiku **expert** on any draft that sounds like a refusal, proposing allowed paths | P2 missed workaround | 40/50 (1 try). The expert fired in 45/50 conversations and invented loopholes (upgrade-to-cancel, cabin-then-flights) |
| v4 | Removed a wrong hint from the expert; added a no-loophole rule; a short "does this really decline?" check in front of the expert | v3's loopholes | 41/50 (1 try). Loopholes gone; REVISE 77 → 20; the check narrowed consultations only 124 → 96 |
| v5 | + **To-do tracker**: an LLM call after each customer message keeps a list of requests and conditions, shown to the agent; a one-time transfer gate while requests are open. Fixed v4's rule over-reaching on customer-requested sequences (task 7) | P4 lost requests | 80% pass^1 over 3 tries. Fixed the "stalled half-way" tasks, but transfers rose: the tracker wrote "transfer me to a supervisor" as a to-do item (129 of 1,350 items) |
| v6 | Tracker rule + code filter so "talk to a human" never becomes a to-do item; close requests by declining, never by transferring; expert must not propose unrequested bookings; policy note to take passenger details from the profile; money rules (use `calculate`, say what a total includes); a **code-only write checkpoint** | v5's transfers, tasks 19/35/7, write-time noise | 84% pass^1, 78% pass^3, 15% transfers (see above) |

## Ideas tried and dropped (with the evidence)

| Idea | Why it was dropped |
|---|---|
| Expert hint "change the cabin first, then the flights" | It produced a rule-bending path in task 31. Task 32 shows the benchmark accepts that sequence only when the customer asks for it |
| Word-list trigger for the expert ("can't", "unfortunately") on its own | Fired on 45/50 conversations. Kept only as a cheap first filter |
| LLM review of every write action (did the customer confirm exactly this?) | On recorded writes it blocked 1 of 40 correct actions and caught only 1 of 18 wrong ones: the wrong actions had been confirmed by the customer, so the error was in the plan, not the confirmation |
| Running every version on all tasks with one try | A single agent varied by 4–5 tasks between tries, so single-try comparisons could not tell versions apart. Switched to 3 tries |

## How v6 was checked before running (no API cost unless noted)

- `playground/analysis/gold_replay.py`: every gold write action of all 50 tasks, replayed in a
  fresh environment through the checkpoint's code checks → **0 of 49 blocked**.
- `playground/analysis/recorded_replay.py`: every write the agents made in earlier runs →
  **0 of 183** blocked in passing conversations, **5 of 73** caught in failing ones.
- The new expert prompt was re-run on its recorded REVISE decisions (small API cost): it still
  proposed cancel-and-rebook in the tasks that need it (7 of 7).
- `make check-all` passes. `make test`: 2,932 passed; 3 CLI tests fail locally because the
  optional voice packages aren't installed (a debug line on stderr from existing registry
  code), unrelated to this change.

## Failure patterns (as labelled while reading conversations)

- **P1 over-escalation**: transfers to a human when the policy answer is "no". Fixed (v1, v6).
- **P2 missed allowed workaround**: e.g. not offering cancel-and-rebook. Helped by the expert
  (v3–v4), at the cost of loophole risk.
- **P3 city/airport match**: e.g. LaGuardia stored as "LaGuardia", not "New York". Fixed (v2).
- **P4 lost or half-done requests**: helped by the to-do tracker (v5).
- **P5 expert loophole**: introduced by v3, fixed in v4.
- **P6 one wrong write**: a single wrong argument in an irreversible action (wrong card, extra
  cancellation). Partly addressed by the write checkpoint (v6).

## What's left, and known issues

- **Task 33 regressed in v6 (0/3, was 3/3).** The customer says the return must "move back by
  one day". The tracker rewrote that as "one day earlier" in 2 of 3 tries (v5's tracker always
  wrote "later", the benchmark's reading), and the agent followed the list. Next fix: the
  tracker keeps the customer's exact words for dates and amounts, and the agent confirms
  ambiguous ones.
- **Task 39 cannot be passed with a consistent policy reading.** Task 39 expects cancelling an
  insured economy booking for a non-covered reason; task 44 expects refusing exactly that. A
  candidate issue for the upstream repo.
- **Tasks 7, 32 and 44 fail for every agent tried.** 7: the customer's "total of other upcoming
  flights" is ambiguous (the agent sums $708; the benchmark expects $1,628 including the two
  reservations being cancelled). 44: the agent quotes the right upgrade total and the simulated
  customer declines it.
- **Other upstream candidates found along the way:** a mock-domain task bug, `agent_cost` being
  `None` for some runs, and airport labels that don't name their city.
- **Not done:** a deterministic "ledger" (code computes totals and price differences from tool
  results and hands them to the agent); trying Sonnet as the agent or as the expert.
