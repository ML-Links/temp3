# Phase 02 — Data and business logic

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Use the [reference data](starter/data/) and [SQLite starter](starter/database/) as a common baseline. The data are fictional; their dates do not depend on real-world availability. You may redesign the schema or use separate databases provided the reference scenarios remain reproducible. Preserve stable identifiers and explicit units.

Implement deterministic search functions for flights, hotels and tours. Filter flights by origin, destination, dates and seats; calculate group fares once. Validate hotel check-in/out, room capacity and availability across every night; calculate nights × rooms × nightly rate. Filter tours by schedule, category and group size, and avoid conflicting times. Convert currencies with documented rate direction and consistent rounding. Use Decimal or integer minor units, not binary floating-point arithmetic for monetary decisions. Distinguish per-person, per-room, per-night and group totals.

Use parameterized SQL and read-only search connections. Keep authoritative data inside the appropriate service or controlled data-access layer. Test invalid values, unknown destinations, unavailable options and arithmetic independently of models. The supplied seed script initializes a database; it does not implement travel search functions.

<details>
<summary><strong>Pricing units and deterministic calculations</strong></summary>

Use deterministic Python functions with integer minor units or Decimal for authoritative calculations. For EUR and GBP, 100 minor units equal one currency unit: `22000` EUR minor units means EUR 220.00, not EUR 22,000. The LLM may select options, interpret preferences and formulate a plan; tools calculate the amounts.

| Item | Unit price and quantity | Reference group subtotal |
|---|---|---|
| F1 return flights | EUR 220 per person × 2 travelers; the fare already includes the return journey | EUR 440 |
| H1 accommodation | GBP 125 per room per night × 1 room × 3 nights; room capacity is 2 | GBP 375 → EUR 450 |
| T1 activity | GBP 50 per participant × 2 participants | GBP 100 → EUR 120 |
| T2 activity | GBP 75 per group, within the supplied capacity; do not multiply by travelers again | GBP 75 → EUR 90 |

Check the required room count against occupancy capacity and available rooms, and calculate nights from check-in/out dates. Preserve unit prices, quantities and original currency subtotals before conversion. At the simulated rate of 1 GBP = 1.20 EUR, the reference total is EUR 440 + 450 + 120 + 90 = EUR 1,100; EUR 1,500 minus EUR 1,100 leaves EUR 400. Aggregate only amounts in the same currency and document rounding. This selection illustrates the fixtures; it is not the only valid itinerary.

</details>

![Illustrative SQLite schema](../img/cm3-09-sqlite-schema.svg)

![Controlled data access](../img/cm3-10-data-access.svg)

![Deterministic money calculations](../img/cm3-11-deterministic-calculations.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

For each result, retain option ID, unit amount, unit type, quantity, currency, group amount and date/time evidence. Check date arithmetic using date objects, not string subtraction. Ask an LLM to propose boundary tests and review SQL safety.

</details>

## Full target checkpoint

SQLite data can be initialized reproducibly and deterministic business functions pass unit tests.

[Next phase](../03_mcp_integration/README.md)
