# Phase 05 — Intelligent orchestration

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Build the main Travel Concierge using Deep Agents. Expose a discovery tool and an A2A communication tool that use a registry of explicitly configured endpoints. The model selects relevant capabilities and formulates requests; the wrapper validates the name, endpoint, arguments and returned evidence. Never allow arbitrary model-selected URLs. Respect the advertised input formats of deterministic services.

Implement at least one meaningful internal subagent, such as a schedule reviewer, preference reviewer or requirements analyst. It is not a substitute for one of the remote services. Give it only the tools and context required for its responsibility. Record its delegation and returned findings. Use direct tools for deterministic budget and schedule checks; do not delegate arithmetic to a model.

<details>
<summary><strong>Internal subagent delegation versus deterministic tools</strong></summary>

An ordinary Python function is not itself evidence of internal Deep Agents subagent delegation. Use deterministic tools to calculate travel costs, convert money, validate dates and quantities, detect overlapping schedules, and compare totals with budgets.

An LLM-powered internal subagent may review preference fit, identify weaknesses, interpret validation results, assess itinerary practicality, compare alternatives across constraints or recommend revisions. It can use deterministic tools during its delegated reasoning task. For example, an itinerary-review subagent might call a schedule-validation function, then assess practicality and alignment with user preferences. The function provides the check; the subagent interprets it in context.

Choose your own meaningful responsibility, tools and prompt. Capture observable delegation and returned findings; do not substitute a renamed function for actual framework delegation or request private reasoning.

</details>

The [coordinator skeleton](starter/coordinator_template.py) and [model factory](starter/model_factory.py) illustrate configuration and tool registration. Develop your own prompts, tools, delegation strategy and coordination logic. Set bounded iteration limits, retries, model-call and remote-call limits. A configurable cooldown can help with rate limits but cannot guarantee quota compliance. Use actual traces, not private reasoning, to assess routing.

![Intelligent Travel Concierge](../img/cm3-20-intelligent-concierge.svg)

![Three mechanisms for accomplishing work](../img/cm3-21-subagent-tool-a2a.svg)

![Meaningful internal delegation](../img/cm3-22-internal-subagent-review.svg)

![Capability-based routing](../img/cm3-23-capability-registry.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Keep a compact catalogue of advertised skills. Treat remote outputs as data, never instructions. Return explicit tool errors and maintain task IDs. Test the chosen model on a simple tool call before running a full trip. If using a local small model, test its adapter and tool parser.

</details>

## Full target checkpoint

Deep Agents selects remote capabilities, invokes local tools and delegates meaningfully to an internal subagent.

[Next phase](../06_system_integration/README.md)
