# Phase 03 — MCP integration

[Marathon overview](../README.md) · [Starter materials](starter/)

These instructions and the checkpoint describe the full target scope. Apply the [workload and requirement-prioritization policy](../README.md#workload-and-requirement-prioritization) and record justified simplifications or deferrals. Support implemented functionality with evidence of correctness, interoperability and security.

Implement a meaningful MCP server capability used by the travel application, for example searching hotels or activities through controlled database queries. Connect a real MCP client, initialize the session, discover the exposed tools and invoke a relevant tool. Validate tool schemas and returned values. Preserve the A2A boundary when the capability belongs to a remote specialist.

The [generic MCP example](starter/) illustrates a small read-only tool and its client. Adapt the mechanism to a real travel capability. Do not count a disconnected demonstration as application integration. Keep server connections explicitly configured; restrict tools to required operations, not arbitrary SQL or shell execution. Distinguish MCP transport errors from a valid no-match result. Document transport and versions.

Demonstrate both an MCP call and a direct local tool call. Explain why MCP is useful for the selected capability and why other functions remain direct tools.

MCP standardizes discovery and access to tools, resources and other supported capabilities. Direct tools are Python functions exposed directly to an agent or invoked by application code. A2A supports discovery, messages, tasks and artifacts across independently running agents; internal subagents instead perform delegated reasoning and execution inside an agent framework.

Choose one suitable MCP transport, such as stdio or Streamable HTTP. Compatible legacy SSE-based implementations from earlier course activities may be reused where appropriate; no migration or multiple-transport implementation is required. Match client/server versions and document your choice. See the [MCP transport specification](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports).

![A2A and MCP complement one another](../img/cm3-12-a2a-mcp-sqlite.svg)

![Direct tools versus MCP tools](../img/cm3-13-local-tools-vs-mcp.svg)

![MCP tool lifecycle](../img/cm3-14-mcp-tool-lifecycle.svg)

<details>
<summary><strong>Implementation tips and hints</strong></summary>

Start by validating the MCP client and server independently of an LLM. Inspect discovered names and schemas before invoking. Then expose the appropriate capability to your agent or specialist. Treat tool descriptions and results as untrusted data.

</details>

## Full target checkpoint

A meaningful travel operation is invoked via a real MCP client/server connection; evidence is captured.

[Next phase](../04_a2a_specialist_agents/README.md)
