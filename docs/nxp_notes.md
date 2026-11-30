# NXP edge AI — talking points

1. **i.MX 95** — 6x Cortex-A55, Cortex-M7, Cortex-M33, eIQ Neutron NPU (N3-1024S, ~2 TOPS). NXP positions it for LLMs below ~4B params (automotive, industrial). → I sized the project to that: SmolVLM-500M primary, Qwen2.5-VL-3B as the ceiling.
2. **eIQ GenAI Flow** — modular on-device pipeline: wake word → ASR → LLM (+ on-device RAG DB) → TTS, CPU and/or NPU; VLM support announced. → My project is the vision-side analogue.
3. **eIQ Agentic AI Framework** (CES 2026) — on-device agent workflows on i.MX 8/9 + Ara DNPUs, aligned with **MCP and A2A**; scheduler splits work across CPU/NPU. → Same pattern as my MCP server + agent.
4. **Kinara acquisition** ($307M, 2025) — Ara-2 discrete NPU (~40 TOPS) pairs with i.MX for bigger LLMs/VLMs; scale by adding accelerators.
5. **TrustMotion** (ex-TTTech Auto, NXP since Jun 2025) — MotionWise safety middleware for SDVs / CoreRide. → Safety, determinism, security matter more than raw benchmark scores.

## Questions to ask them
- Target silicon for the AI team: i.MX 95, S32, Ara, or a mix?
- Do you build on eIQ GenAI Flow / Agentic AI Framework or a custom stack (llama.cpp, ONNX Runtime, TFLite)?
- How do LLM/VLM features relate to MotionWise and functional-safety constraints?
- What do the "security-related tasks" cover (ISO 21434, TISAX, model integrity)?
