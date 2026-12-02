# Phase 07 starter materials

Use the files in this directory as reference material for [Evaluation and testing](../README.md). Adapt them to your architecture and validate their behavior. They do not constitute a complete travel application.

## Using the evaluation examples

`test_business_logic_example.py` calculates a value inside the test and compares it with a constant. This demonstrates assertion syntax; it does not test your implementation. Replace the example calculation with a call to your own implementation. Establish the expected result independently of the function being tested.

Evaluate actual application behavior: business logic, direct tool execution, MCP communication, A2A communication, internal delegation and end-to-end outcomes. The generic recorder and illustrative trace are supporting examples, not evidence that your application works. Supply your own assertions and capture actual execution evidence.

Use E01–E14 and the [S01–S10 security scenarios](../../08_security_and_reliability/starter/security_test_cases.json) as target coverage under the workload policy. Prioritize tests for implemented functionality and identified risks; label unsuccessful, deferred and unexecuted tests explicitly. Overlapping scenarios may share one execution and its evidence if you identify both IDs and verify both expected behaviors.

## Files

- [evaluate_example.py](evaluate_example.py)
- [evaluation_report_template.md](evaluation_report_template.md)
- [test_business_logic_example.py](test_business_logic_example.py)
- [test_cases.json](test_cases.json)
- [trace_example.json](trace_example.json)
