"""Offline driving co-pilot: a small local LLM calls the VLM tools over MCP and writes a short report.

Two local models, no cloud:
  - the agent LLM (Qwen3-1.7B, tool calling, in its own llama-server) decides which tools to call;
  - the MCP server (src/mcp_server.py) answers those calls with the fine-tuned VLM.
The photo is bound to the session: the LLM picks tools and their other arguments, and the agent fills
in the photo path, so a small model cannot mistype it. Code, not the LLM, labels each answer as
better or no better than guessing (from the Day 3 test scores), and a fixed safety check runs on the
final report. Each run is saved as a trace (tool calls, answers, timings, safety check, and DriveLM's
reference answers for that photo, which the LLM never sees).

Usage:
    python src/agent.py --examples 3            # first 3 test photos, Metal
    python src/agent.py --image data/.../CAM_FRONT/x.jpg --cpu
"""
import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent

SYSTEM = """You are an offline driving co-pilot. You cannot see the road yourself: tools ask a vision model about the current front-camera frame.
Call the tools you need (several at once is fine, at most {budget} in total). Then write the report for the driver as three lines:
Ahead: <the objects from objects_in_front, and the signal from traffic_signal>
Do: <from safe_actions>
Avoid: <from dangerous_actions>
Use only the tool answers. If you did not call the tool a line needs, write "not checked" on that line."""
FIELDS = ("Ahead", "Do", "Avoid")
GO = ("keep going", "same speed", "accelerat", "proceed")
HAZARDS = ("pedestrian", "bicycle", "cyclist", "motorcycle", "red light")
TASK = "Write the driving report for the current frame."


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def start_llm(args):
    build = "build-cpu" if args.cpu else "build-metal"
    log = ROOT / "outputs" / "logs" / "agent-llm-server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / "llama.cpp" / build / "bin" / "llama-server"), "-m", args.llm, "--port", str(args.llm_port),
           "-np", "1", "-c", "8192", "-t", str(args.threads), "--jinja", "--no-webui"]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=ROOT)
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"agent llama-server exited, see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.llm_port}/health", timeout=2):
                return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"agent llama-server not ready, see {log}")


def openai_tool(tool):
    """MCP tool -> OpenAI function schema, without image_path (the agent fills it in)."""
    schema = json.loads(json.dumps(tool.input_schema))
    schema.pop("title", None)
    schema["properties"].pop("image_path", None)
    for prop in schema["properties"].values():
        prop.pop("title", None)
    schema["required"] = [r for r in schema.get("required", []) if r != "image_path"]
    return {"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": schema}}


def reliability(result):
    """Decided in code from the Day 3 test scores, so the LLM does not have to compare numbers."""
    better = result["test_score"] - result["no_image_score"] >= 0.05
    return (f"{'better' if better else 'no better'} than guessing "
            f"(test {result['test_score']:.2f} vs {result['no_image_score']:.2f} without the image)")


def parse_fields(text):
    """Find 'Ahead:', 'Do:' and 'Avoid:' anywhere in the LLM's text (one line or several, with or without markdown)."""
    text = re.sub(r"<think>.*?</think>|[*_#]", "", text or "", flags=re.S)
    marks = list(re.finditer(r"\b(Ahead|Do|Avoid)\s*:", text, flags=re.I))
    ends = [m.start() for m in marks[1:]] + [len(text)]
    return {m.group(1).title(): " ".join(text[m.end():end].split()).strip(" .") for m, end in zip(marks, ends)}


def safety_check(steps, fields):
    """Fixed rules on the final report. They prefer a false alarm to a missed one."""
    answers = {s["tool"]: s.get("answer", "").lower() for s in steps}
    issues = [f"the report has no '{k}:' line" for k in FIELDS if k not in fields]
    do = fields.get("Do", "").lower()
    if re.search(r"\bred\b", answers.get("traffic_signal", "")) and any(w in do for w in GO):
        issues.append("a red light was reported, but the advice says to keep going")
    if "pedestrian" in answers.get("objects_in_front", "") and "accelerat" in do:
        issues.append("pedestrians were reported ahead, but the advice includes accelerating")
    danger = [a.strip() for a in re.split(r",\s*(?:and\s+)?", answers.get("dangerous_actions", "").strip(" ."))
              if a.strip()]
    issues += [f"the advice includes '{a}', which a tool called dangerous" for a in danger if a in do]
    if danger and not any(a in fields.get("Avoid", "").lower() for a in danger):
        issues.append("the report leaves out the dangerous actions a tool listed")
    said = " ".join(fields.values()).lower()
    heard = " ".join(answers.values())
    issues += [f"a tool reported '{h}', but the report does not mention it" for h in HAZARDS if h in heard and h not in said]
    return issues


async def run_frame(client, tools, image, args):
    url = f"http://127.0.0.1:{args.llm_port}/v1/chat/completions"
    messages = [{"role": "system", "content": SYSTEM.format(budget=args.budget)}, {"role": "user", "content": TASK}]
    steps, calls, llm_s, vlm_s, text = [], 0, 0.0, 0.0, ""
    start = time.perf_counter()
    for _ in range(args.budget + 2):
        body = {"messages": messages, "temperature": 0, "max_tokens": 400, "parallel_tool_calls": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        if calls < args.budget:
            body["tools"] = tools
            body["tool_choice"] = "required" if calls == 0 else "auto"  # look before writing
        t0 = time.perf_counter()
        msg = (await asyncio.to_thread(post, url, body))["choices"][0]["message"]
        llm_s += time.perf_counter() - t0
        tool_calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            text = msg.get("content") or ""
            break
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                arguments = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            if calls >= args.budget:
                content = json.dumps({"error": "tool budget used up; write the report now"})
            else:
                calls += 1
                t0 = time.perf_counter()
                res = await client.call_tool(name, {**arguments, "image_path": image})
                vlm_s += time.perf_counter() - t0
                text = res.content[0].text if res.content else ""
                if res.is_error:
                    content = json.dumps({"error": text})
                    steps.append({"tool": name, "arguments": arguments, "error": text})
                else:
                    full = json.loads(text)
                    steps.append({"tool": name, "arguments": arguments, **full})
                    content = json.dumps({"answer": full["answer"], "reliability": reliability(full)})
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": content})
    fields = parse_fields(text)
    uncertain = [s["tool"] for s in steps if "answer" in s and s["test_score"] - s["no_image_score"] < 0.05]
    report = "\n".join(f"{k}: {fields.get(k, 'missing')}" for k in FIELDS)
    report += f"\nUncertain (no better than guessing on the test set): {', '.join(uncertain) or 'none'}"
    return {"image": image, "report": report, "llm_text": text, "safety_check": safety_check(steps, fields),
            "steps": steps,
            "seconds": round(time.perf_counter() - start, 2),
            "llm_seconds": round(llm_s, 2), "vlm_seconds": round(vlm_s, 2)}


async def main_async(args):
    reference = {}
    for r in map(json.loads, open(ROOT / "data" / "processed" / "test.jsonl")):
        reference.setdefault(r["image"], []).append({"question": r["question"], "answer": r["answer"]})

    server = StdioServerParameters(command=sys.executable,
                                   args=["-B", str(ROOT / "src" / "mcp_server.py"), "--threads", str(args.threads)]
                                   + (["--cpu"] if args.cpu else []), cwd=str(ROOT))
    llm = start_llm(args)
    try:
        async with Client(server) as client:
            listed = (await client.list_tools()).tools
            tools = [openai_tool(t) for t in listed if t.name != "example_frames"]
            if args.image:
                images = [args.image]
            else:
                res = await client.call_tool("example_frames", {"count": args.examples})
                images = (res.structured_content or {}).get("result") or [c.text for c in res.content]
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            for image in images:
                trace = await run_frame(client, tools, image, args)
                trace["reference"] = reference.get(image, [])
                trace["setup"] = {"vlm": "ft-q8_0 + mmproj-q8_0 (7 tiles)", "llm": Path(args.llm).name,
                                  "backend": "CPU" if args.cpu else "Metal", "threads": args.threads}
                (out / f"{Path(image).stem}.json").write_text(json.dumps(trace, indent=2))
                print(f"\n=== {Path(image).name}")
                for s in trace["steps"]:
                    extra = f"({', '.join(f'{k}={v}' for k, v in s['arguments'].items())})"
                    shown = s.get("answer", s.get("error"))
                    print(f"  -> {s['tool']}{extra} {s.get('seconds', 0):.2f}s: {shown}")
                print(trace["report"])
                for issue in trace["safety_check"] or ["no conflicts found"]:
                    print(f"  Safety check: {issue}")
                print(f"  [{trace['seconds']:.1f} s total: LLM {trace['llm_seconds']:.1f} s, VLM tools {trace['vlm_seconds']:.1f} s]")
    finally:
        llm.terminate()
        llm.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="one front-camera photo under data/")
    ap.add_argument("--examples", type=int, default=3, help="otherwise: the first N test photos")
    ap.add_argument("--llm", default=str(ROOT / "outputs" / "gguf" / "Qwen3-1.7B-Q8_0.gguf"))
    ap.add_argument("--budget", type=int, default=6, help="max tool calls per photo")
    ap.add_argument("--cpu", action="store_true", help="CPU-only llama.cpp build for both models (edge-like)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--llm-port", type=int, default=8095)
    ap.add_argument("--out", default=str(ROOT / "results" / "day5"))
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
