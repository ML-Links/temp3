# Phase 06 — System integration

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Use the [reference request](starter/reference_request.json) for the standard scenario. Gather flight evidence first or respect equivalent dependencies. The arrival and departure windows determine hotel dates and available activities. Search options, normalize foreign costs through the Currency Agent, aggregate a deterministic ledger and verify the itinerary. Independent searches may be parallel if dependencies and quota constraints permit.

If the first selection is over budget, choose a valid cheaper alternative and recompute. Bound the revision loop. If no feasible combination exists, explain the limitation without fabricating evidence. Missing essential information requires clarification or an explicit defensible assumption. A required unavailable service means the full itinerary cannot be verified.

The [itinerary example](starter/itinerary_example.json) and [ledger example](starter/cost_ledger_example.json) illustrate output fields, not a planning algorithm. Include original amounts, currency, rate, converted group cost, option IDs and actual task IDs. The reference example totals EUR 1,100 with EUR 400 remaining. Other valid choices are allowed. Include a four-day schedule consistent with flight times, hotel nights and at least two non-overlapping activities, and state excluded expenses. No real bookings occur.

Keep unit prices and quantities distinct from original group subtotals and converted amounts. The ledger should distinguish flight group fares, rooms × nights × nightly prices, per-participant or per-group activity costs, converted subtotals, total cost and remaining budget. Deterministic Python tools using integer minor units or Decimal are authoritative; see the [pricing example](../02_data_and_business_logic/README.md).

Reference combinations are examples, not required coordinator outputs. Other selections are valid when they satisfy dates, group size, availability, preferences, correct original/converted amounts and budget, and are supported by actual specialist responses. The supplied F1/H1/T1/T2 selection costs EUR 1,100; F2/H2/T3/T4 costs EUR 740 for the same reference group and dates.

Selecting an affordable itinerary immediately can satisfy the final budget constraint, but does not demonstrate revision. A revision test needs evidence that an unsuitable initial selection was detected and alternatives were subsequently considered or selected. For example, the EUR 1,100 candidate is over an EUR 800 test budget; a controlled initial candidate can exercise revision. Do not hardcode one accepted final combination.

![Reference trip requirements](../img/cm3-24-travel-requirements.svg)

![Dependent travel searches](../img/cm3-25-coordination-workflow.svg)

![Bounded budget revision](../img/cm3-26-budget-revision-loop.svg)

![Illustrative reference cost ledger](../img/cm3-27-budget-breakdown.svg)

![Evidence from data to itinerary](../img/cm3-28-evidence-flow.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Keep the ledger separate from the natural-language final answer. Recompute totals independently from selected evidence and verify that each option was actually returned by the corresponding service. Never double multiply a group total.

</details>

## Full target checkpoint

A complete reference trip is produced from actual A2A and MCP evidence, with verified budget, schedule and internal delegation.

[Next phase](../07_evaluation_and_testing/README.md)
