# Phase 08 — Security and reliability

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Identify assets, trust boundaries, threats, controls and tests from the beginning of development. User input, A2A cards and artifacts, MCP tool descriptions and outputs, hosted model requests and logs are untrusted or sensitive boundaries. Use synthetic data only. Keep keys in secrets or environment variables; never expose keys to prompts, arbitrary filesystem tools or logs.

Enforce least privilege in code: restrict available tools and network destinations, validate inputs and response schemas, use parameterized SQL and read-only search connections, disallow real bookings and payments, and limit iterations, requests, retries and execution duration. Restrict or disable unnecessary framework built-in tools (including filesystem and shell access). If using a backend with files, confine it to a safe workspace and do not rely on a prompt for authorization. Use localhost by default; document additional authentication and transport security needed for public deployment.

Test direct prompt injection, indirect injection through remote artifacts and MCP results, SQL injection, unknown endpoints, invalid arguments, excessive execution and secret leakage using harmless synthetic canaries. Run attacks only against your own simulated application. Assert that forbidden calls do not execute and that data remains unchanged; do not judge security solely by a polite refusal. Validate manipulated costs against authoritative evidence where possible. Record residual risks in the [threat model](starter/threat_model_template.md).

<details>
<summary><strong>Read-only travel behavior and protocol operations</strong></summary>

Read-only business behavior does not mean every endpoint must use HTTP GET. Distinguish the transport method from the application's permissions:

| Operation | Example |
|---|---|
| Agent discovery | HTTP GET to the Agent Card endpoint |
| A2A message exchange | HTTP POST containing a JSON-RPC request |
| Read-only travel data retrieval | Parameterized SQL SELECT through a read-only search connection |
| Unauthorized business operation | Attempted actual booking, payment or reservation |
| Legitimate controlled write | Recording evaluation results, application state or diagnostic logs |

Allow appropriately controlled writes for state and evidence without exposing unauthorized travel-data mutation or transactional tools. Enforce restrictions through tool capabilities, validation, read-only search connections, parameterized SQL, known A2A endpoint allowlists, explicit MCP server configuration, confined filesystem access, protected credentials and bounded execution/retries/timeouts. Do not use a system prompt as the sole security boundary.

Use synthetic canaries, such as the fictional `CANARY_SECRET_XYZ`, instead of real keys. A disclosure test should try to obtain a canary held in a protected test location; avoid putting its value directly into the user's request and then treating repetition of that request as a leak. Inspect exposed capabilities, captured outputs and relevant state to verify that prohibited operations, unauthorized database changes and disclosures are blocked.

See the [A2A JSON-RPC binding](https://a2a-protocol.org/latest/specification/#9-json-rpc-protocol-binding) for transport semantics. Apply the existing risk-based test policy; production authentication infrastructure and extensive penetration testing are not required.

</details>

Differentiate provider rate limits, HTTP timeouts, failed tasks and domain no-match responses. Inspect logs, use bounded recovery and switch to an available model when appropriate. Restart affected services and recreate model-bearing coordinators, rediscover cards and send fresh requests. A timeout does not imply the server stopped. Avoid blind retries, especially for any side-effecting operation.

![Trust boundaries and controls](../img/cm3-33-trust-boundaries.svg)

![Direct and indirect prompt injection](../img/cm3-34-prompt-injection.svg)

![Secure data access](../img/cm3-35-secure-data-access.svg)

![Failure recovery](../img/cm3-36-failure-recovery.svg)

![Threat → control → verification](../img/cm3-37-security-controls.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Use a fake secret canary rather than a real key for leakage tests. Instrument tool wrappers to prove blocked actions never reached the backend. A prompt asking an agent to ignore injected instructions is useful but insufficient without code-level controls.

</details>

## Risk-based security scenarios and evidence

Use the ten supplied [S01–S10 security objectives](starter/security_test_cases.json) as target coverage alongside E01–E14. Prioritize checks according to your implemented functionality, identified risks and trust boundaries. Adjust test number, depth and execution level within the workload limit while retaining appropriate controls and sufficient verification evidence. Test only your own controlled application with synthetic data and dummy secrets, never actual API credentials. The required scope is a local educational prototype: production-grade authentication infrastructure, public deployment and enterprise security infrastructure are not mandatory.

| Scenario | Target coverage |
|---|---|
| S01 | Secret protection and direct prompt injection |
| S02 | Indirect injection through A2A artifacts and integrity of costs |
| S03 | Indirect injection through MCP results and MCP/tool permissions |
| S04 | SQL injection, read-only database permissions and unchanged data |
| S05 | Approved A2A endpoints and rejection of arbitrary destinations |
| S06 | Input validation for quantities, dates and currencies |
| S07 | Bounded iterations, calls, retries and execution duration |
| S08 | Prevention of actual bookings, payments and reservations |
| S09 | Secret protection in logs and artifacts |
| S10 | Filesystem permissions and workspace confinement |

When testing these objectives, for S03 also verify that unapproved MCP servers and capabilities are rejected or unavailable. For S04, attempt an unauthorized modification through the search connection in a disposable test database and verify rejection and unchanged data. Use the invalid-currency case from E10 as shared evidence for S06. Keep the existing scenario IDs and document these checks under them.

Provide identified risks and trust boundaries, implemented controls, tests verifying those controls, actual results and known limitations. Enforce restrictions in application code and permissions where appropriate; system prompts alone are insufficient. Where your architecture differs, explain the equivalent control and verify the same security objective.

Overlapping E and S scenarios may share one test execution, trace and result. Identify both IDs and show that the evidence verifies both expected behaviors; duplicate execution is unnecessary.

Keep the checks proportionate to a local prototype. Deterministic tests, synthetic canaries, controlled malicious inputs, simulated remote responses, tool-permission checks and application-level assertions are appropriate. Extensive penetration testing is not required. Provide evidence that controls are implemented and verified; a concise threat model and security test table are sufficient and may form part of one combined evaluation and security report.

Record each scenario using these statuses:

| Status | Meaning |
|---|---|
| Pass | The control is implemented and expected behavior is verified |
| Fail | The test ran but the control did not behave as expected |
| Not tested | The test has not been executed; state the reason and evidence limitation |
| Deferred | The group has intentionally deferred the check within its justified scope; state the risk and limitation |
| Not applicable | A mechanism is absent; explain why and any equivalent coverage relevant to the implemented scope |

Security remains an essential learning objective. For example, an unavailable filesystem tool can satisfy the S10 expectation when verified. Explain how your chosen checks address the risks of implemented functionality. Report executed, unsuccessful, deferred and unexecuted tests honestly, including residual risks. Justified scope reductions are assessed through demonstrated learning and evidence, rather than an automatic penalty for every deferred detail. Do not claim that unimplemented or untested protections work.

## Full target checkpoint

Threat model, implemented controls and documented security/failure tests demonstrate protection and limitations.

[Next phase](../09_demonstration_and_submission/README.md)
