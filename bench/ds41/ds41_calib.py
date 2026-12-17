#!/usr/bin/env python3
"""Routing-calibration traffic for building a hot-expert placement (ds41_placement.py).

Seven ~10-12K-token prompts of code and prose from public sources, none from the benchmark's llama.cpp/src:
leejet/stable-diffusion.cpp at e637c7b and Luce-Org/lucebox at 01d9030f. Send them to a server started with
LUCE_DS4_ROUTE_COUNTS=<csv>, which then holds prefill route counts per (layer, expert).

  ds41_calib.py --sd stable-diffusion.cpp --lucebox lucebox-01d9030f
"""
import argparse, json, os, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:8216")
ap.add_argument("--sd", required=True)
ap.add_argument("--lucebox", required=True)
ap.add_argument("--chars", type=int, default=40000)
a = ap.parse_args()


def gather(roots, exts, skip=0):
    out, n = [], 0
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if not x.startswith((".", "build", "deps", "thirdparty", "ggml")))
            for f in sorted(files):
                if not f.endswith(exts):
                    continue
                if skip > 0:
                    skip -= 1
                    continue
                t = open(os.path.join(d, f), errors="ignore").read()
                out.append(f"\n### {os.path.relpath(os.path.join(d, f), root)}\n{t}\n")
                n += len(out[-1])
                if n >= a.chars:
                    return "".join(out)[:a.chars]
    return "".join(out)[:a.chars]


code = (".c", ".cpp", ".h", ".hpp", ".cu")
L = a.lucebox
prompts = [
    (gather([a.sd], code), "Explain the main data flow in this code and point out one bug risk."),
    (gather([f"{L}/server/src/server"], code), "Summarize what this server code does and list its main components."),
    (gather([f"{L}/server/src/qwen35"], code), "Which function here is most performance-critical, and why?"),
    (gather([L], (".py",)), "Review this Python for correctness problems."),
    (gather([f"{L}/server/docs", L], (".md",)), "Write a short summary of these documents for a new engineer."),
    (gather([a.sd], (".md", ".txt")), "What are the key instructions in these notes?"),
    (gather([f"{L}/server/src/common"], code, skip=40), "Describe the threading and memory ownership in this code."),
]
for i, (ctx, q) in enumerate(prompts):
    body = {"messages": [{"role": "user", "content": f"Calibration {i}\n{ctx}\n\n{q}"}], "max_tokens": 64,
            "temperature": 0}
    req = urllib.request.Request(a.server + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    print(i, len(ctx), r["usage"].get("prompt_tokens"), flush=True)
