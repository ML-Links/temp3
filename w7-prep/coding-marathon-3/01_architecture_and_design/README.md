# Phase 01 — Architecture and design

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Define your architecture before integrating components. Identify the user requirements, specialist responsibilities, service boundaries, data ownership and trust boundaries. Distinguish an internal subagent (delegated reasoning inside an agent runtime), a local tool (direct function execution), MCP (access to tools/resources) and A2A (communication between independent services).

Compare centralized intelligence, distributed intelligence and hybrid local/hosted models. A deterministic specialist can still be an A2A service. Use a stronger coordinator if needed, and allocate a small local model to a bounded task only when it performs reliably. Multiple frameworks and models are not necessary. Choose sequential, parallel or hierarchical coordination according to actual dependencies. Prefer sequential remote inference initially to reduce quota pressure.

Your target design should identify four service endpoints, at least one meaningful MCP client/server path, direct tools, one internal subagent and SQLite ownership. Include a threat model and an evaluation strategy. Explain why each component is necessary and how a simpler alternative compares. Use the [design decisions template](starter/design-decisions.md).

![Centralized intelligence](../img/cm3-04-centralized-intelligence.svg)

![Distributed intelligence](../img/cm3-05-distributed-intelligence.svg)

![Hybrid local and hosted models](../img/cm3-06-hybrid-model-architecture.svg)

![Separate architectural decisions](../img/cm3-07-architectural-decisions.svg)

![Orchestration patterns](../img/cm3-08-design-patterns.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Sketch the request path from user to data and back. Mark each protocol on the connection rather than on the model. Ask an LLM to challenge your design for unnecessary model calls, missing evidence and unsafe permissions.

</details>

<details>
<summary><strong>Implementation strategy — Managing complexity, time and model quotas</strong></summary>

These are suggestions for choosing your implementation strategy, not additional requirements. Apply the workload policy and adapt them to your architecture.

| Potential pitfall | Possible mitigation |
|---|---|
| Introducing LLMs into every specialist | Use models where interpretation, planning, reasoning or intelligent tool selection adds value; use deterministic functions where appropriate. |
| Excessive model calls | Count coordinator and internal subagent calls, remote specialist inference, tool loops and retries together. |
| Rate limits or quota exhaustion | Test deterministic functions and protocol communication first. Configure request pacing, bounded retries and suitable timeouts; pacing alone cannot guarantee quota compliance. |
| Confusing pricing units | Distinguish per-person, per-group, per-room and per-night prices before aggregating. |
| Incorrect monetary calculations | Use deterministic Python with integer minor units or Decimal; do not ask an LLM to calculate authoritative totals. |
| Duplicated A2A server implementations | Reuse a protocol adapter, executor pattern and lifecycle utilities while retaining independent services. |
| Confusing A2A and MCP | Use A2A to communicate with independent specialists and MCP for standardized access to tools and resources. |
| Confusing internal and remote agents | Separate delegation inside the agent framework from communication with independently running A2A services. |
| Unnecessary architectural complexity | Begin with the simplest design that demonstrates your intended capabilities; justify additional complexity. |
| Integrating everything before component testing | Validate business logic, direct tools, MCP communication and A2A services independently. |
| Running every scenario end-to-end | Choose an evaluation level appropriate to each capability and claim. |
| Completing every detail regardless of time | Follow the workload policy; consult an LLM to prioritize, simplify and defer details within the time budget. |

These strategies reduce development effort and inference consumption by reusing code and avoiding unnecessary model calls. Isolated checks make failures easier to locate, reducing debugging complexity and integration risks before a full agent run.

**One possible low-complexity approach**

Concentrate LLM-based intelligence in the Deep Agents Travel Concierge and its internal subagent. Implement the remote specialists using deterministic Python:

- Flight Agent: search, availability filtering and fare calculation.
- Hotel Agent: accommodation search, occupancy validation and stay-cost calculation.
- Currency Agent: currency conversion.
- Local Tours Agent: activity filtering, availability checks and cost calculation.

Each remains an independent A2A service with its own identity, Agent Card, endpoint, advertised skills and task handling. An A2A-compatible service does not need an LLM internally.

This approach may use one suitable LLM and provider, one Deep Agents coordinator, one meaningful internal subagent, four deterministic A2A services sharing a reusable server adapter, one SQLite database, one meaningful MCP server/client integration, direct Python calculation/validation tools and a notebook or command-line interface. Refer to the existing centralized-intelligence diagram above.

This is illustrative, not a prescribed solution or an assessment guarantee. Intelligent specialists, multiple local or hosted models, other specialist frameworks, separate databases and alternative MCP arrangements remain valid choices when justified. Consult the [model-selection guide](../resources/model_selection.md) before integrating a model.

**One possible incremental development sequence**

1. Initialize the simulated datasets and SQLite database.
2. Implement deterministic travel functions.
3. Unit-test queries, validation and monetary calculations.
4. Implement or adapt A2A specialist services.
5. Test each service independently with the direct A2A client.
6. Implement and independently test MCP communication.
7. Create the Deep Agents coordinator and internal subagent.
8. Integrate the application.
9. Evaluate the implemented functionality and its security controls.

This is an example sequence, not a mandatory order. Groups may divide responsibilities, work in parallel or use another strategy. Use LLMs to generate, adapt, explain and troubleshoot code, while reviewing and validating the results. Revisit scope when dependencies, risks, time or quotas change.

</details>

Revisit the design near the end of class with an LLM technical advisor, using the scope-review prompt in the overview. Review effort, dependencies, risks and simpler alternatives. If remaining work exceeds five additional working hours per group member, simplify, prioritize and defer details rather than exceed the budget to finish the full target scope. Your group owns the final priorities and completion plan; summarize them in the existing submission table rather than writing another report.

## Full target checkpoint

A diagram, responsibilities, model choices, trust boundaries and evaluation plan are documented.

[Next phase](../02_data_and_business_logic/README.md)
