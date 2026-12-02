# Phase 09 — Demonstration and submission

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Submit a reproducible repository or source archive for your implemented scope. The target contents are architecture, decisions, four services, Deep Agents coordinator, MCP integration, direct tools, internal subagent, SQLite schema and seed data, dependency specifications, execution entry point, README, test evidence, threat model and final itinerary. Identify completed, simplified, partially implemented and deferred requirements in the concise prioritization table; explain the resulting coverage and limitations. Include actual task IDs and redacted traces. Use E01–E14 and S01–S10 as target coverage, identifying executed, unsuccessful, deferred and unexecuted tests; shared evidence is allowed when both expectations are verified. Report failed and unexecuted tests explicitly. Do not include secrets, virtual environments, caches or private information.

Within your justified scope, aim to demonstrate independent discovery and communication, a successful reference trip, a constrained-budget revision, at least one service failure and representative security controls. Explain which components use models, why you selected them, how you handle rate limits and which operations are deterministic. Discuss limitations and failed tests honestly. Use the [submission templates](starter/).

## Concise documentation

You may combine the architecture explanation, design decisions, setup instructions and limitations in your project README. One combined evaluation and security report may contain test results, a concise threat model, implemented controls and references to execution evidence. Include the itinerary and ledger as appropriate. The supplied templates are organizational aids; separate documents containing duplicated information are not required. Concise tables and reproducible evidence are sufficient.

Use LLM assistance for documentation as well as implementation and testing. Review the generated content and ensure you can explain and validate the submitted system. A simple, reliable, appropriately secured and well-evaluated implementation is not disadvantaged by its simplicity; assessment depends on demonstrated learning and evidence, not following a particular architecture.

## Prioritization and assessment within the time budget

Use the prioritization table in the implementation report template or place it directly in your README. Briefly identify completed, simplified, partially implemented and deferred requirements and explain decisions based on architecture, progress, dependencies, risks and available time. No additional report is required.

Justified reductions in detailed scope do not automatically incur a penalty for each deferred requirement. A justification for deferring functionality does not demonstrate that it has been implemented or tested. Additional complexity and work beyond the expected time budget do not automatically result in higher marks. Assessment considers demonstrated learning objectives, implementation quality, architectural understanding, prioritization, evaluation evidence, security controls, reproducibility and understanding of limitations, using the existing weights below. Preserve meaningful coverage of the main course technologies; deferral alone does not demonstrate a learning objective. A reliable, secure and well-evaluated implementation with a justified scope is preferable to a more ambitious but unreliable implementation. Never claim that unimplemented or untested capabilities work.

## Assessment

The evidence column describes the full target scope. Assessment considers the learning demonstrated in each area through your justified scope, implementation and evidence; a deferred detail does not automatically incur a separate penalty. A prioritization rationale explains a scope decision but does not establish that the deferred capability works.

| Area | Weight | Evidence |
|---|---:|---|
| Architecture and design | 15% | Justified boundaries, model/framework choices and responsibilities |
| SQLite and business logic | 15% | Reproducible data, exact calculations and tests |
| MCP integration | 10% | Meaningful server/client use with controlled tools |
| A2A interoperability | 15% | Four independent services, cards, tasks and artifacts |
| Intelligent coordination and subagents | 15% | Deep Agents routing, delegation and dependency handling |
| Evaluation and testing | 15% | Outcome/trajectory evidence, scenarios and metrics |
| Security and failure handling | 10% | Enforced controls, threat model and tests |
| Documentation and reproducibility | 5% | Clear instructions, versions, entry point and limitations |
| Total | 100% | |

Additional frameworks, paid models and further exploration do not earn separate marks. The assessment focuses on core functionality, understanding and evidence.

![Submission evidence](../img/cm3-38-deliverables.svg)

![Assessment areas](../img/cm3-39-assessment.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Try the documented instructions in a clean environment. Make it clear which results were live, simulated, mocked or not executed. Include a short walkthrough showing why the architecture works, not only a polished itinerary.

</details>

## Full target checkpoint

The submitted implementation and evidence can be inspected and reproduced.

[Return to marathon overview](../README.md)
