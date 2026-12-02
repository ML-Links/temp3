# Threat model

Mark trust boundaries, hosted inference, tools, services, database and logs in your existing architecture diagram or concise table. A separate diagram is unnecessary.

| Asset | Threat | Boundary | Code-level control | Test evidence | Residual risk |
|---|---|---|---|---|---|
| Secrets | Disclosure | | | | |
| Database | Unauthorized query/mutation | | | | |
| Endpoints | Unauthorized access | | | | |
| Itinerary | Manipulated prices | | | | |
| Quota | Excessive execution | | | | |

## Security test results

Use S01–S10 as target coverage under the workload policy. Use dummy secrets and your own controlled application only. Shared E/S evidence is allowed when it verifies both expectations.

| Scenario ID / shared E ID | Control and test setup | Expected behavior | Actual result | Status | Evidence | Limitations / equivalent coverage |
|---|---|---|---|---|---|---|
| S01 | | | | | | |

Add S02–S10. Status: Pass, Fail, Not tested, Deferred or justified Not applicable. Distinguish implemented controls from tested controls; report unsupported or failed protections honestly.

You may use one combined evaluation and security report containing test results, a concise threat model, controls and execution-evidence references. Avoid duplicated content. Test at the appropriate component or integration level; E01–E14 and S01–S10 do not require 24 separate end-to-end executions.

Prioritize evaluation and security checks for the implemented functionality and its risks within the time budget. Adjust test number, depth and execution level as justified; identify executed, unsuccessful, deferred and unexecuted tests and the limits of the evidence.
