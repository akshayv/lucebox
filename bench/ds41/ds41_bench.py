#!/usr/bin/env python3
"""DeepSeek V4.1 Flash prefill/decode benchmark against a running luce_server (OpenAI API).

The prompt is source code from a llama.cpp checkout (ggml-org/llama.cpp at 82dd970, its src/ folder) followed by a
question. A unique first line defeats the prefix cache, so every measurement is a cold prefill.

  ds41_bench.py --src llama.cpp/src            # warm-up (~3.3K tokens), then one ~17K-token prefill
  ds41_bench.py --src llama.cpp/src --greedy   # fixed prompt, 128 greedy tokens: diff the text across configs

Prefill tok/s = prompt tokens / time to first token, measured on the client.
"""
import argparse, json, os, time, urllib.request, uuid


def source_text(root, chars):
    out, n = [], 0
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith((".", "build")))
        for f in sorted(files):
            if f.endswith((".c", ".cpp", ".h", ".hpp", ".cu", ".py")):
                t = open(os.path.join(d, f), errors="ignore").read()
                out.append(f"\n### File: {os.path.relpath(os.path.join(d, f), root)}\n```\n{t}\n```\n")
                n += len(out[-1])
                if n >= chars:
                    return "".join(out)[:chars]
    return "".join(out)


def stream(server, content, max_tokens):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "top_k": 1, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{server}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; text = ""; chunks = 0; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                piece = (ch.get("delta", {}).get("content") or "")
                if piece:
                    t_last = time.time(); t_first = t_first or t_last
                    text += piece; chunks += 1
    n_in = (usage or {}).get("prompt_tokens")
    n_out = (usage or {}).get("completion_tokens") or chunks
    ttft = (t_first or time.time()) - t0
    decode = (n_out - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first else 0.0
    return n_in, ttft, decode, text


ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:8216")
ap.add_argument("--src", required=True, help="llama.cpp/src of ggml-org/llama.cpp at 82dd970")
ap.add_argument("--chars", type=int, default=56000)
ap.add_argument("--greedy", action="store_true")
a = ap.parse_args()
question = "\n\nWhat is the riskiest function above, and why?"
if a.greedy:
    _, _, _, text = stream(a.server, "Session fixed-greedy\n" + source_text(a.src, a.chars) + question, 128)
    print("GREEDY:", json.dumps(text))
else:
    stream(a.server, f"Session {uuid.uuid4()}\n" + source_text(a.src, 12000) + question, 32)  # warm-up
    n_in, ttft, decode, _ = stream(a.server, f"Session {uuid.uuid4()}\n" + source_text(a.src, a.chars) + question, 32)
    print(f"in={n_in} ttft={ttft:.2f}s prefill={n_in / ttft:.0f} tok/s decode={decode:.1f} tok/s")
