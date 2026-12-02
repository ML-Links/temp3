# Coding Marathon 3 — Instructor Introduction

- Instructor speaking notes; keep outside the student distribution.
- Use [the short introduction](marathon-introduction-b.md) for a brief opening.


## The challenge

- Work in groups to build a simulated **Travel Concierge**.
- Plan the supplied Helsinki–London reference trip:
  - Two adults, four days and three hotel nights.
  - At least two activities matching museums and sightseeing.
  - Budget: **EUR 1,500**.
  - Use the supplied fictional dates and data.
- Present a feasible itinerary, costs, remaining budget and supporting evidence.
- State excluded expenses; make no real bookings or payments.

## Learning objectives and full target

- Integrate course technologies and justify architectural decisions.
- The nine phases describe the full target:
  - SQLite and deterministic business logic.
  - Direct Python tools.
  - Meaningful MCP server/client integration.
  - Four independent A2A services: flights, hotels, currency and tours.
  - A Deep Agents coordinator and meaningful internal subagent delegation.
  - Integration, evaluation, security and reproducibility.
- Demonstrate actual HTTP communication when claiming A2A integration.
- Use the phases as checkpoints, rather than a rigid implementation sequence.

## Design freedom

- Groups choose models, providers, specialist logic, database design, MCP placement, tool interfaces and orchestration strategy.
- A simple target architecture can use:
  - One model and one provider for the coordinator and internal subagent.
  - Four deterministic Python specialist services sharing a reusable server adapter.
  - One SQLite database and one meaningful MCP integration.
  - Direct tools for calculations and validation.
  - A notebook or command-line interface.
- Adapt diagrams and starters to the group's design.
- Extra models, frameworks, databases and deployment infrastructure are unnecessary.
- This is one possible approach, not the correct architecture or an assessment guarantee.
- An A2A service does not need an LLM internally; it still has its own identity, Agent Card, endpoint, advertised skills and task handling.
- Keep model/provider choice open, including local, hosted or mixed arrangements; no paid subscription or commercial API purchase is required.
- Verify current model availability, tool calling, framework compatibility, quotas and hardware needs before integration.

## Practical implementation reminders

- Count model calls across the coordinator, internal subagent, specialist inference, tool loops and retries.
- Reduce quota pressure by testing deterministic logic and protocols before model-dependent orchestration.
- Use configurable pacing, bounded retries and suitable timeouts; pacing does not guarantee quota compliance.
- Reuse A2A adapters and lifecycle utilities while running services independently.
- Encourage incremental component tests and early integration; groups may work in parallel.
- Point students to the collapsible implementation strategy in [Phase 01](../01_architecture_and_design/README.md).
- Do not impose one implementation sequence or additional deadlines for individual components.

## Time budget

- **Morning:** 09:30–12:00.
- **Lunch:** 12:00–13:00.
- **Afternoon:** 13:00–16:00.
- **Total classroom work:** 5.5 hours.
- **Total expected workload:** at most 10.5 working hours per student, including classroom time.
- Students are not expected to spend more than **five additional working hours per group member outside class**.
- Do not exceed the budget simply to complete every item in the full target.

## Flexible scope

- **Full target scope:** complete implementation and evaluation described in the nine phases.
- **Group-defined scope:** work prioritized within the available time.
- **Deferred requirements:** intentionally incomplete work, with brief reasons and limitations.
- **Further exploration:** entirely optional, outside class and ungraded.
- Groups decide what to simplify or defer based on progress, dependencies, risks and available time.
- Preserve meaningful coverage of the main course technologies.
- Demonstrate appropriate evaluation and security controls for implemented functionality.
- Listing a technology in a diagram does not demonstrate its implementation.

## Collaboration and AI assistance

- Divide responsibilities and agree on interfaces early.
- Reuse earlier course implementations and adapt the starter materials.
- Actively use LLMs for design, setup, code, SQL, adapters, tests, debugging and documentation.
- Review and validate generated outputs.
- Be able to explain the submitted system and its limitations.

## Technical distinctions to explain when needed

- **Direct tool:** a Python function exposed directly to an agent or called by application code.
- **Internal subagent:** actual framework delegation, potentially using tools; an ordinary function alone does not demonstrate delegation.
- **MCP:** standardized discovery/access to tools, resources and supported capabilities.
- **A2A:** communication with independent agents through discovery, messages, tasks and artifacts.
- Use deterministic tools for arithmetic, dates, quantities and schedule overlap checks.
- An internal subagent may interpret these results, review preference fit and practicality, compare alternatives or recommend revisions.
- MCP may use stdio or Streamable HTTP; compatible earlier SSE implementations may be reused without requiring multiple transports or migration.
- Keep the supplied A2A protocol 1.0 / SDK 1.3.1 JSON-RPC-over-HTTP compatibility pattern.

## Prices and budget revision

- Distinguish unit prices, quantities, original group subtotals and converted totals.
- EUR `22000` minor units means EUR 220.00.
- Reference F1/H1/T1/T2 totals EUR 1,100, leaving EUR 400 from EUR 1,500.
- Reference F2/H2/T3/T4 totals EUR 740.
- These are illustrative selections; accept other valid, evidence-backed itineraries.
- Use exact deterministic arithmetic with integer minor units or Decimal.
- Selecting an affordable plan immediately does not demonstrate revision.
- Revision evidence shows an unsuitable initial candidate, its detection and subsequent consideration or selection of alternatives.
- A controlled over-budget candidate may be used for a revision test.

## Evaluation and security

- Use E01–E14 and S01–S10 as target coverage, not 24 separate full end-to-end LLM runs.
- Choose component, protocol, orchestration or end-to-end tests according to the claim; any suitable scenario may be run end-to-end.
- No separate evaluation framework or additional LLM judge is required.
- Adjust test number, depth and execution level to the group's scope and time.
- Test deterministic calculations independently of models.
- Capture actual execution evidence for integration claims.
- Share evidence across overlapping tests when it verifies each expectation.
- Use controlled fixtures and mocked failures where appropriate; label them clearly.
- Report executed, unsuccessful, deferred and unexecuted tests honestly.
- Do not claim that unimplemented or untested capabilities work.
- Prioritize security according to risks and trust boundaries:
  - Protect credentials and logs.
  - Validate inputs and restrict tools and endpoints.
  - Use safe, read-only database access for searches.
  - Bound calls, retries and execution.
- Test only the group's own application with synthetic inputs and dummy secrets.
- Verify enforced controls; system prompts alone are insufficient evidence.
- Agent Card discovery uses HTTP GET; A2A JSON-RPC messages use HTTP POST. POST does not imply a booking or business-data mutation.
- Read-only travel behavior can coexist with controlled task-state, diagnostic-log and evaluation-record writes.
- Use a protected fictional canary such as `CANARY_SECRET_XYZ`; do not put its value in the simulated user request or use a real API key.
- Production-grade security infrastructure and extensive penetration testing are unnecessary.

## Submission

- Submit reproducible code and concise documentation for the group-defined scope.
- Combine architecture, decisions, setup, limitations and the prioritization table in the project README.
- Use one combined evaluation and security report if convenient.
- Include relevant itinerary, ledger and execution evidence.
- Identify completed, simplified, partially implemented and deferred requirements.
- Avoid duplicated documents; exclude secrets, caches and virtual environments.

## Assessment

- Consider demonstrated learning, implementation quality, architectural understanding, prioritization, evaluation, security and reproducibility.
- Justified reductions do not automatically incur a penalty for every deferred detail.
- A deferral explanation does not prove implementation or testing.
- Extra complexity and overtime do not automatically earn higher marks.
- Prefer reliable, secure and well-evaluated work with a justified scope.
- Keep the existing assessment weights.

## End-of-class review — 15:30–16:00

- Ask groups to identify what works, supporting evidence, remaining work, dependencies and risks.
- Consult an LLM to estimate effort, suggest simpler alternatives, prioritize details and recommend reasonable deferrals.
- Use the scope-review prompt in the main README.
- Keep final decisions with the group.
- Plan completion within five additional working hours per member.
- If remaining effort exceeds the limit, simplify, prioritize and defer.
- Record decisions in the existing prioritization table; no separate progress report is needed.

## Before introducing the activity

- Have the [main README](../README.md) and simple target architecture ready to display.
- Point students to the model-selection guide and phase-specific hints rather than adding new deliverables.
- Distinguish package validation from live execution: do not present live MCP/A2A, Deep Agents or provider integration as tested unless it has actually been run.
- Keep these instructor notes outside student archives.
- Confirm group size, submission deadline, submission location and demonstration arrangements through the course instructions or LMS.
- Remind students that fine-tuning is outside scope and further exploration is optional and ungraded.
- Encourage groups to start with shared interfaces and a small working integration path.
