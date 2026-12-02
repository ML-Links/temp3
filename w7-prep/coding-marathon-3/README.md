# Coding Marathon 3 — Design, implement, secure and evaluate a Travel Concierge

Work toward a complete agentic AI application that plans a simulated international trip. Integrate the technologies introduced in the course: SQLite, direct tools, MCP clients and servers, Deep Agents, internal subagents and Agent2Agent (A2A). Reuse earlier course implementations and use LLM assistance for design, setup, implementation and debugging. You are responsible for understanding and validating every component you submit.

This is an open-ended design challenge, not a step-by-step notebook. Fine-tuning is outside the scope. No paid model, external travel API or actual booking is required.

## Architectural freedom and implementation requirements

Work in groups and justify your design decisions. This is an open implementation challenge within the required course technologies. The technologies, four specialist A2A services, reference travel scenario and evidence described below define the target implementation scope. Apply the workload and prioritization policy when deciding how much detail to implement.

Your group chooses the implementation structure, LLMs and model providers, specialist agent frameworks, database schemas and ownership, tool interfaces, MCP placement, internal subagent responsibilities and orchestration strategy. The target coordinator uses Deep Agents. You may reuse previous course implementations and use LLMs for design, code generation, implementation, testing and troubleshooting. You remain responsible for understanding and validating your work.

Diagrams, starter files and implementation examples are illustrative, rather than prescribed solutions. Adapt or replace them within your justified scope and support your implementation claims with evidence. A simpler, reliable, secure and well-evaluated implementation is preferable to unnecessary complexity and is not disadvantaged in assessment.

## Classroom schedule and completion

Scheduled classroom working time is 5 hours and 30 minutes: 09:30–12:00 and 13:00–16:00, with lunch from 12:00–13:00. Use the following indicative schedule to organize your group; it is guidance rather than a mandatory sequence. Divide responsibilities and work in parallel where useful. Begin evaluation and security work alongside implementation.

| Time | Suggested focus |
|---|---|
| 09:30–10:00 | Understand the challenge, organize group work and decide the architecture |
| 10:00–12:00 | Data, business logic, MCP and initial A2A services |
| 12:00–13:00 | Lunch break |
| 13:00–14:30 | A2A services, Deep Agents and orchestration |
| 14:30–15:30 | Integration, evaluation and security testing |
| 15:30–16:00 | Review progress, troubleshoot and plan remaining work |
| After class | Complete the agreed scope, tests, documentation and submission within the five-hour limit per student |

Aim to make substantial progress toward a working integrated system during class. Completing every phase within classroom time is ambitious; you may finish at home. Complete your justified scope within the time budget, preserving meaningful coverage of the main course technologies and appropriate evaluation and security controls. You do not need to finish every detailed requirement if doing so would exceed that budget. Further exploration is separate: it is entirely optional, outside class and ungraded.

You are not expected to spend more than five additional working hours per group member outside class. The total expected workload is at most 10.5 working hours per student, including classroom time. If the remaining workload exceeds this limit, consult an LLM, simplify the implementation, prioritize requirements and decide which details to defer. Do not exceed the time budget simply to complete every item in the full target specification. Plan your group responsibilities within this expectation: reuse earlier implementations, adapt the starters and actively use LLM assistance for environment preparation, design, coding, tests, debugging and documentation. Review and validate all AI-generated outputs.

Group size, submission deadline, submission location and demonstration arrangements will be communicated through the course instructions or LMS.

## Workload and requirement prioritization

Use these distinctions when planning and reporting your work:

| Scope | Meaning |
|---|---|
| Full target scope | The complete implementation and evaluation described in the nine phases. |
| Group-defined implementation scope | The work your group prioritizes within the available classroom time and at most five additional working hours per group member. |
| Deferred requirements | Work intentionally left incomplete, with a brief justification and explanation of the resulting limitations in your existing prioritization table. |
| Further exploration | Entirely optional work outside class that is ungraded and separate from your group-defined implementation scope. |

The complete set of detailed requirements is a target scope, not an inflexible workload. Within 5.5 classroom hours and at most five additional hours per student, your group may prioritize, simplify or defer selected details. Choose these adjustments based on your architecture, progress, technical dependencies, risks and available time; no fixed list of requirements to defer is prescribed. Preserve meaningful coverage of the main course technologies and demonstrate appropriate evaluation and security controls for what you implement. Meaningful coverage requires observable use and an explanation of how the technology works in your application. Listing a technology in a diagram or recording it as deferred does not demonstrate its implementation. Distinguish implemented features and their evidence from simplified, partial or deferred work.

Review your progress toward the end of class, using the 15:30–16:00 review period as guidance. Consult an LLM as a technical advisor to assess completed and outstanding work, estimate effort, identify dependencies and risks, suggest simpler alternatives, prioritize or defer details, and plan completion within the five-hour limit. The group makes and justifies the final decisions.

<details>
<summary><strong>Example prompt for scope review</strong></summary>

We are completing Coding Marathon 3 in a group. We have 5.5 classroom hours and a maximum of five additional hours per student. Here are our architecture, completed work, outstanding requirements, test evidence, known problems, remaining time and group responsibilities: [insert a concise summary without secrets].

Act as our technical advisor. Review progress, estimate remaining effort, identify dependencies and technical risks, and suggest simpler alternatives using our existing code and course materials. Recommend priorities and details that could reasonably be simplified or deferred while preserving meaningful coverage of the main course technologies, correctness, interoperability and risk-based security checks. Propose a realistic completion plan within our remaining time, identifying assumptions and uncertainties. Do not claim unimplemented or untested capabilities work. We will review your recommendations and make the final decisions.

</details>

Record the resulting decisions briefly in the submission prioritization table, which may be part of your README. Justified reductions do not automatically incur a penalty for every deferred detail. A justification for deferring functionality does not demonstrate that it has been implemented or tested. Assessment considers demonstrated learning objectives, implementation quality, architectural understanding, prioritization, evaluation, security, reproducibility and understanding of limitations. Additional complexity and work beyond the expected time budget do not automatically result in higher marks. A reliable, secure and well-evaluated implementation with a justified scope is preferable to a more ambitious but unreliable implementation.

## Reference challenge

Plan a four-day Helsinki–London trip for two adults, three nights, at least two activities matching museums and sightseeing, within EUR 1,500. Use the fixed simulated dates and data in the [reference request](06_system_integration/starter/reference_request.json). Return flights, accommodation, activities, original and converted amounts, evidence, a feasible schedule, total and remaining budget. State expenses excluded from the estimate. Never make real reservations or payments.

## Full target architecture and requirements

![Travel Concierge — illustrative system architecture](img/cm3-01-architecture.svg)

The following requirements and diagrams describe the full target scope, subject to the workload and prioritization policy above. The diagram illustrates one possible architecture. You decide the allocation of intelligence, frameworks, model providers, tools, data ownership and orchestration. Use four separately running A2A services (flight, hotel, currency, tours) and a Deep Agents coordinating client. The currency service must perform deterministic arithmetic. Other specialist services may be deterministic or intelligent. Use at least one meaningful SQLite database, direct local tools, a meaningful MCP server/client interaction in the application, and at least one meaningful internal subagent delegation. A2A communication must cross the actual HTTP service boundary, not a direct import. Use protocol 1.0 and SDK 1.3.1 for compatibility with the earlier labs.

![Course concepts in one application](img/cm3-02-course-integration.svg)

## A simple target implementation

The full target technical scope can be met with a relatively simple architecture:

- One LLM and one model provider, shared by one Deep Agents coordinator and one meaningful internal subagent.
- Four deterministic Python A2A specialist services, running independently over HTTP, using a shared reusable server adapter.
- One meaningful MCP server/client integration and one SQLite database behind controlled data-access paths.
- Direct Python tools for deterministic calculations and validation.
- A notebook or command-line interface.

![Simple target architecture with centralized intelligence](img/cm3-04-centralized-intelligence.svg)

This is an illustrative architecture, not a prescribed implementation. Choose alternative models, providers, specialist frameworks, schemas and orchestration strategies while preserving meaningful course-technology coverage under your justified scope. Additional LLM-powered specialists, multiple databases, different frameworks and advanced deployment mechanisms are not required. A simple, reliable, appropriately secured and well-evaluated implementation is not disadvantaged by its simplicity; assessment depends on demonstrated learning and evidence, not following a particular architecture.

LLM assistance is encouraged throughout the activity. Generate and adapt code, tests, SQL queries, protocol adapters and documentation, then review and validate the results. Assessment focuses on your understanding, architectural decisions, correctness, interoperability, evaluation, security and reproducibility.

## Prepare your environment

Use Colab, a local environment or another documented environment. Ask an LLM to help you establish and verify the following capabilities; no setup notebook is supplied. Decide how to organize environments and configure providers. Verify Python and dependency compatibility, install the HTTP server extras for A2A, confirm that model identifiers exist and that tool calling works, initialize the reference SQLite data, validate loopback ports and independent service startup, and check model credentials without exposing secrets. Configure bounded timeouts, retries and request pacing. Record resolved package versions. Use the [model selection guide](resources/model_selection.md) and [implementation references](resources/implementation_references.md).

## Development checkpoints

![Development checkpoints](img/cm3-03-roadmap.svg)

- [01 — Architecture and design](01_architecture_and_design/README.md)
- [02 — Data and business logic](02_data_and_business_logic/README.md)
- [03 — MCP integration](03_mcp_integration/README.md)
- [04 — A2A specialist agents](04_a2a_specialist_agents/README.md)
- [05 — Intelligent orchestration](05_intelligent_orchestration/README.md)
- [06 — System integration](06_system_integration/README.md)
- [07 — Evaluation and testing](07_evaluation_and_testing/README.md)
- [08 — Security and reliability](08_security_and_reliability/README.md)
- [09 — Demonstration and submission](09_demonstration_and_submission/README.md)

Each phase contains a `starter/` directory with examples, data or templates. Adapt these materials rather than treating them as a complete solution. Evaluation and security apply from the first design decision onward. Review the [assessment and submission requirements](09_demonstration_and_submission/README.md).

## Working principles

Use the common reference data to establish comparable tests; you may add data while preserving the reference fixtures. Select any suitable pretrained local or hosted model, including Qwen, Gemini, Groq, NVIDIA NIM and Z.ai GLM. Verify account availability and tool support. No additional marks are awarded for paid models, extra frameworks or unnecessary agents. Keep API keys out of files and traces; restrict network destinations and tools, use parameterized SQL and read-only search access, and test direct and indirect prompt injection. Validate outcomes and observable execution trajectories independently. Report failures and limitations honestly.

[Further exploration](resources/further_exploration.md) is entirely optional, outside class and not graded.
