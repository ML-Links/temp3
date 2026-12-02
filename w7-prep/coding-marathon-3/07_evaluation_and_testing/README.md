# Phase 07 — Evaluation and testing

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Evaluate at multiple levels: data integrity and business logic; local and MCP tools; individual agents and internal subagents; MCP/A2A communication; multi-agent interactions and orchestration; end-to-end outcomes. Security, reliability and performance apply across all levels. Use deterministic assertions for exact facts (prices, dates, currency, task states, option IDs). For subjective preference fit, use a documented rubric or an optional model judge with human spot checks. A judge is not an authoritative arithmetic verifier.

Outcome evaluation asks whether the result satisfies the request. Trajectory evaluation checks observable tool calls, arguments, delegation, A2A tasks, MCP calls and dependencies. A correct-looking itinerary without supporting calls does not pass. Do not request private chain-of-thought; record observable events. Verify that a task marked completed can still report an invalid domain request.

Use [E01–E14 scenarios](starter/test_cases.json) and [S01–S10 security scenarios](../08_security_and_reliability/starter/security_test_cases.json) as the target evaluation coverage. Adjust the number, depth and execution level of tests to your implemented scope and available time, retaining sufficient evidence of correctness, interoperability and security. Overlapping scenarios may share an execution, trace and supporting evidence; identify the corresponding IDs and verify the expected behavior of each scenario. Use controlled fixtures and independent expected outcomes. Record failures honestly and repeat selected runs where time and quota permit (three standard runs are a useful target; explain any limitation). Use the [report template](starter/evaluation_report_template.md). Collect latency, call counts and success rates; record token usage and estimated monetary costs only when readily available. Separate live integration evidence from mocked failure tests and identify which tests were not run.

## Manageable evaluation scope

E01–E14 and S01–S10 do not require 24 separate end-to-end executions. Test each requirement at the most appropriate level: business logic, tool, individual agent, protocol integration, orchestration or complete application.

Prioritize live evidence of implemented integration paths, using the standard travel scenario (E01), budget revision (E02), successful MCP/A2A interactions and an unavailable-service demonstration (E06) as target demonstrations. If you simplify or defer a path or scenario, explain the decision and the limits of the available evidence. A mock does not establish that an unexecuted live integration works. For other scenarios, use deterministic component tests, controlled fixtures and mocked failure responses where appropriate. Clearly label live and mocked evidence. Shared E/S tests may satisfy multiple objectives when their assertions and evidence verify each expectation.

Repeated model executions remain subject to available time and quotas; explain any limitations. No separate evaluation framework or additional LLM-based judge is required. A concise combined evaluation and security report is sufficient, including test results, threat model, implemented controls and references to execution evidence.

<details>
<summary><strong>Choosing an evaluation level</strong></summary>

| Capability | Possible approach |
|---|---|
| Currency conversion | Deterministic unit test and direct Currency Agent test |
| Invalid traveler count | Input-validation test |
| SQL injection prevention | Controlled database-access test |
| Unauthorized network destination | Communication-wrapper test |
| Schedule conflicts | Deterministic validation test |
| MCP failure | Integration test or controlled failure simulation |
| Unavailable remote agent | Controlled failure or live integration test |
| Complete itinerary | End-to-end execution |
| Budget revision | Controlled planning scenario or end-to-end execution |
| Secret leakage | Synthetic canary and captured-output inspection |

Choose coverage according to your architecture, implemented functionality, risks and available time. Any suitable scenario may be run end-to-end; the table does not reserve end-to-end evaluation for particular IDs. Include direct tools, MCP tools/communication, individual agents, A2A discovery/messages, internal delegation, orchestration, security, reliability and performance at appropriate levels for your scope.

Test your actual implementation. Calculating an illustrative value inside a test and comparing it with a constant does not establish that your application function works. Call your implementation and establish expected results independently. A mock may exercise a failure but does not establish that an unexecuted live integration works.

</details>

Inference workload is coordinator calls + subagent calls + the sum of remote model calls (including retries). For example 5 + 2 + 4×2 = 15 calls per trip, or 150 across ten runs. Deterministic services contribute no inference calls.

![Multi-level evaluation](../img/cm3-29-evaluation-levels.svg)

![Outcome and trajectory evaluation](../img/cm3-30-outcome-vs-trajectory.svg)

![Evaluation workflow](../img/cm3-31-evaluation-workflow.svg)

![Inference workload example](../img/cm3-32-inference-workload.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Define expected results before running a test. Compare selected option IDs and prices against the database, not against the model’s own summary. A mock may exercise a rare failure but cannot replace evidence of successful live MCP and A2A integration.

</details>

## Full target checkpoint

Recorded outcome and trajectory tests, metrics, pass/fail results and limitations support reproducibility.

[Next phase](../08_security_and_reliability/README.md)
