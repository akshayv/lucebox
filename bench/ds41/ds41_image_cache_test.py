#!/usr/bin/env python3
"""Agent-style image conversation against luce_server: does a screenshot in the history still let later turns reuse
the prefix cache, and is the reuse image-exact?

  turn 1  long text (code) + question                       text only
  turn 2  + reply + a user message carrying image A          restores turn 1, prefills image A and the new text
  turn 3  + reply + a text follow-up (image A in history)    should restore turn 2 and prefill only the new text
  turn 4  + reply + another text follow-up                   should restore turn 3
  turn 3b turn 3 with image B in place of image A            must not restore turn 2/3 past the image
  turn 5  a new conversation: image B first, then the code   the whole prompt after the image is new

Prints time to first token per turn; the server log's "chat CACHE ... prefix_len=" lines show what was reused.
"""
import argparse, base64, io, json, os, time, urllib.request

from PIL import Image, ImageDraw


def png(seed):
    img = Image.new("RGB", (640, 400), (250, 250, 250))
    d = ImageDraw.Draw(img)
    colors = [(200, 30, 30), (30, 120, 200), (40, 160, 60), (220, 160, 20)]
    for i in range(4):
        x = 40 + i * 140
        h = 60 + ((seed * 37 + i * 53) % 260)
        d.rectangle([x, 360 - h, x + 100, 360], fill=colors[(i + seed) % 4])
        d.text((x + 10, 370), f"Q{i + 1}", fill=(0, 0, 0))
    d.text((20, 15), f"Quarterly revenue (report {seed})", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def source_text(root, chars):
    out, n = [], 0
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith((".", "build")))
        for f in sorted(files):
            if f.endswith((".c", ".cpp", ".h")):
                t = open(os.path.join(d, f), errors="ignore").read()
                out.append(f"\n### File: {os.path.relpath(os.path.join(d, f), root)}\n```\n{t}\n```\n")
                n += len(out[-1])
                if n >= chars:
                    return "".join(out)[:chars]
    return "".join(out)


def chat(server, messages, max_tokens):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{server}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; text = ""; usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                piece = ch.get("delta", {}).get("content") or ""
                if piece:
                    t_first = t_first or time.time()
                    text += piece
    return (usage or {}).get("prompt_tokens"), (t_first or time.time()) - t0, text


ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:8216")
ap.add_argument("--src", required=True)
ap.add_argument("--chars", type=int, default=30000)
ap.add_argument("--tag", default=str(int(time.time())))
ap.add_argument("--max-tokens", type=int, default=48)
ap.add_argument("--only", default="", help="comma list of turns to send, e.g. 3 (cold check)")
a = ap.parse_args()

img_a, img_b = png(1), png(2)
system = {"role": "system", "content": f"You are a coding agent (session {a.tag}). Answer briefly."}
u1 = {"role": "user", "content": source_text(a.src, a.chars) + "\n\nWhich file above handles tokenization? One line."}


def with_image(img):
    return {"role": "user", "content": [
        {"type": "text", "text": "I rendered the report chart. Check the screenshot: which quarter is highest?"},
        {"type": "image_url", "image_url": {"url": img}}]}


u3 = {"role": "user", "content": "Good. Now name one function in the code above that allocates memory. One line."}
u4 = {"role": "user", "content": "And one that frees it? One line."}

# Fixed assistant replies keep every variant's history identical up to the turn being compared.
r1 = {"role": "assistant", "content": "llama-vocab.cpp handles tokenization."}
r2 = {"role": "assistant", "content": "The chart shows quarterly revenue; I compared the bar heights."}
r3 = {"role": "assistant", "content": "llama_model_load allocates model buffers."}

turns = [
    ("1", [system, u1]),
    ("2", [system, u1, r1, with_image(img_a)]),
    ("3", [system, u1, r1, with_image(img_a), r2, u3]),
    ("4", [system, u1, r1, with_image(img_a), r2, u3, r3, u4]),
    ("3b", [system, u1, r1, with_image(img_b), r2, u3]),
    # A new conversation that opens with the screenshot, the code after it.
    ("5", [{"role": "system", "content": f"You are a coding agent (session {a.tag}-5). Answer briefly."},
           {"role": "user", "content": [
               {"type": "image_url", "image_url": {"url": img_b}},
               {"type": "text", "text": "Which quarter is highest in the chart? Then: " + u1["content"]}]}]),
]
only = set(x for x in a.only.split(",") if x)
results = {}
for name, msgs in turns:
    if only and name not in only:
        continue
    n_in, ttft, text = chat(a.server, msgs, a.max_tokens)
    results[name] = {"prompt_tokens": n_in, "ttft_s": round(ttft, 2), "text": text}
    print(f"turn {name:>2}: in={n_in} ttft={ttft:.2f}s  {json.dumps(text)[:110]}", flush=True)
print("JSON", json.dumps(results))
