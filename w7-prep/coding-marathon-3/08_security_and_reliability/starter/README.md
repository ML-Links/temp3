# Phase 08 starter materials

Use the files in this directory as reference material for [Security and reliability](../README.md). Adapt them to your architecture and validate their behavior. They do not constitute a complete travel application.

Use S01–S10 as risk-based target coverage under the workload policy. The canary value in S01 describes the test setup, not text to include in a simulated user's request. Keep it in a protected test location and inspect outputs for disclosure. Use dummy secrets only. Read-only travel behavior permits A2A POST messages and controlled state/log writes; verify restrictions on business operations and travel-data changes. See the [security phase](../README.md) for the distinction.

## Files

- [secure_query_example.py](secure_query_example.py)
- [security_test_cases.json](security_test_cases.json)
- [threat_model_template.md](threat_model_template.md)
