# Phase 04 — A2A specialist agents

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Implement four independently running A2A services with distinct identities, cards, skills, endpoints and business logic. Suggested ports: flight 12001, hotel 12002, currency 12003, tours 12004. Update cards and configuration consistently if ports differ. Reuse the generic [server skeleton](starter/server_template/) or the Dessert Agent from Lab 3; do not copy travel logic from the coordinator into every server.

Flight: return suitable simulated return-flight options with schedules, seats, per-person and group fare. Hotel: match destination, dates and occupancy, return room count, nights, unit and total cost. Currency: accept amount, source and target; use fixed rates and return rate and converted amount. Tours: match dates, preferences, group size and availability; return schedule and group cost. Travel search and conversion capabilities are read-only with respect to business data; controlled task-state, diagnostic-log and evaluation-record writes may still be used.

Advertise accurate skills and input formats, protocol 1.0, JSON-RPC endpoint and capabilities. The executor receives the message, publishes task events, invokes application logic, adds artifacts and completes or fails the task. Distinguish transport success from domain success. Use a shared adapter if useful but launch independent processes. Discover each card and directly test each service before involving the coordinator. Verify that stopping one service does not stop the others. Install `a2a-sdk[http-server]==1.3.1` and uvicorn in the server environment; the extras include HTTP route dependencies. Reuse the course A2A client and lifecycle utilities as appropriate.

![Independent travel services](../img/cm3-15-specialist-agents.svg)

![A2A server components](../img/cm3-16-a2a-server-components.svg)

![Agent discovery](../img/cm3-17-agent-discovery.svg)

![A2A task lifecycle](../img/cm3-18-task-lifecycle.svg)

![Service independence](../img/cm3-19-service-independence.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Use the template to check imports and startup before introducing domain logic. Test one successful and one invalid request per service. Use fresh message IDs after restarts; in-memory task history is not persistent. Agent Card readiness is not proof of working inference.

</details>

For the supplied local pattern, retain A2A protocol 1.0, SDK 1.3.1 and JSON-RPC over HTTP. Agent Card discovery uses HTTP GET; JSON-RPC message exchange uses HTTP POST. POST does not imply a booking or a database mutation. A2A services may use deterministic application logic internally; MCP may provide their controlled tool/resource access without replacing the A2A service boundary.

## Full target checkpoint

Four independent endpoints are discoverable and individually tested; artifacts contain valid business results.

[Next phase](../05_intelligent_orchestration/README.md)
