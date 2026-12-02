# Coding Marathon 3 — Short Instructor Introduction

- Instructor speaking notes; keep outside the student distribution.
- Use [the detailed introduction](marathon-introduction.md) for technical reminders and facilitation notes.

## What students will build

- Work in groups on a simulated international **Travel Concierge**.
- Reference trip: Helsinki–London, two adults, four days, three nights, at least two museum/sightseeing activities, within EUR 1,500.
- Use supplied fictional data and dates; make no real bookings or payments.
- The full target combines SQLite, direct tools, MCP client/server, Deep Agents, an internal subagent, four independent A2A services, evaluation and security.
- The nine phases describe the full target, not a rigid sequence or a requirement to exceed the time budget.

## How groups should approach it

- Choose and justify their own architecture, models, providers, specialist frameworks, database ownership, MCP placement and orchestration.
- One model/provider and deterministic specialists are a valid illustrative approach, not a prescribed solution or marks guarantee.
- Reuse earlier course implementations and starters.
- Actively use LLMs for design, setup, coding, SQL, protocol adaptation, tests, security review, troubleshooting and documentation.
- Review generated outputs and understand the submitted implementation.
- Agree on interfaces, distribute responsibilities and test components before relying on full-system runs.
- Count inference across agents, loops and retries; pace requests and bound retries/timeouts.

## Time and scope

- Morning: **09:30–12:00**; lunch: **12:00–13:00**; afternoon: **13:00–16:00**.
- Classroom work: **5.5 hours**.
- Expected additional work: **no more than five working hours per group member**.
- Total expected workload: **at most 10.5 hours per student**.
- Full target scope: all implementation and evaluation described in the phases.
- Group-defined scope: the work prioritized within the available time.
- Deferred requirements: intentionally unfinished details with brief reasons and limitations.
- Further exploration: entirely optional, outside class and ungraded.
- Preserve meaningful technology coverage and appropriate evaluation/security evidence for what is implemented.
- Simplify or defer details rather than exceed the time budget; groups choose their own adjustments.

## What counts as evidence

- Demonstrate actual application behavior and observable calls, not only a polished itinerary.
- An ordinary Python function is not itself internal subagent delegation.
- Use deterministic functions for authoritative monetary calculations and validation.
- Reference itineraries are examples; other valid selections are acceptable.
- An affordable first plan satisfies a budget constraint but does not demonstrate a revision loop.
- E01–E14 and S01–S10 are target coverage, not 24 mandatory end-to-end LLM executions.
- Use suitable component/integration tests, shared evidence, controlled fixtures and mocked failures.
- A mock does not prove that an unexecuted live integration works.
- Label passed, failed, deferred and unexecuted checks honestly.
- Prioritize security by risks and trust boundaries; verify code-level controls using synthetic inputs and protected dummy secrets.
- A2A POST messages are compatible with read-only business behavior; controlled state/log writes may be permitted.

## Submission and assessment

- Submit reproducible code and concise documentation for the group-defined scope.
- Combine architecture, setup, decisions, limitations and the prioritization table in the README.
- One combined evaluation/security report is sufficient; avoid duplicated reports.
- Assess demonstrated learning, architectural understanding, implementation quality, prioritization, evaluation, security and reproducibility.
- Justified deferrals do not automatically incur a penalty for every detail; explanations do not prove implementation or testing.
- Extra complexity, models, agents and overtime do not automatically earn higher marks.
- Keep existing assessment weights and course/LMS submission arrangements.

## End-of-class reminder — 15:30–16:00

- Review completed work, evidence, outstanding requirements, dependencies and risks.
- Ask an LLM for remaining-effort estimates, simpler alternatives, priorities and possible deferrals.
- Use the example scope-review prompt in the main README.
- Let the group evaluate the advice and make final decisions.
- Plan completion within five additional working hours per member; reduce scope if necessary.
- Record decisions in the existing prioritization table; add no progress-report deliverable.
- Fine-tuning remains outside scope; further exploration remains optional and ungraded.
