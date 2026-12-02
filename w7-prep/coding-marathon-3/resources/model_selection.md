# Model selection and provider independence

Choose any suitable pretrained model, local or hosted. No paid subscription, commercial API purchase or multiple-model architecture is required. Consider current availability, tool-calling support, structured-output reliability, agent-framework compatibility, reasoning capabilities, context requirements, latency, inference quotas, cost, local memory/GPU requirements, privacy and data-processing implications. Select local Qwen models (including smaller variants), Gemini, Groq-hosted models, NVIDIA NIM, Z.ai GLM or another suitable local/hosted model; combinations are also allowed. A small model may suffice for a narrow task, while complex orchestration may benefit from a more capable model. Verify the selected model's availability and capabilities before full-system integration. Small Qwen 2B models may be suitable for bounded extraction or classification; test tool calling before using them as coordinators. Hosted models may simplify setup but introduce network dependencies and quota limits. Deterministic calculations do not require a model.

Ask an LLM to help configure your selected model, verify its identifier, test one simple tool call, inspect adapter compatibility and establish bounded timeout/retry settings. Never paste credentials into prompts. Keep provider configuration separate from agent logic. For Gemini model listing, keep the SDK client open until pagination completes (use a context manager). If switching providers, restart affected remote services, rebuild coordinator model instances, refresh cards and revalidate. Do not assume a read timeout means quota exhaustion.

## Resources

- [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Gemini API documentation](https://ai.google.dev/gemini-api/docs) and [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)
- [Groq documentation](https://console.groq.com/docs) and [rate limits](https://console.groq.com/docs/rate-limits)
- [Z.ai GLM free-tier exploration guide](https://mvalentsev.github.io/awesome-free-ai-coding/providers/zai-glm/)
- [Z.ai official pricing](https://docs.z.ai/guides/overview/pricing)
- [NVIDIA NIM free credits guide](https://klymentiev.com/blog/nvidia-nim-free-credits)
- [NVIDIA API catalog](https://build.nvidia.com/)

The third-party guides are exploration resources, not guarantees of free access. Check current availability, pricing, quotas and capabilities against official provider documentation; the linked resources do not guarantee continuing availability. Verify provider terms and tool support. Use synthetic data with hosted providers. Document your chosen model and trade-offs.

![Model selection by task](../img/cm3-40-model-selection.svg)

![Allocate intelligence deliberately](../img/cm3-41-model-allocation.svg)

![Provider switching without protocol changes](../img/cm3-42-provider-switching.svg)
