"""Stub curl for the Nano5 download scripts (no torch needed): a fake Hugging Face hub repo."""

CURL = r'''#!/usr/bin/env python3
"""Stub curl for nano5_icl_setup.sh: a fake hub repo. MISSING = files the repo does not have (404)."""
import json, os, sys
a = sys.argv[1:]
url = a[-1]
name = url.rsplit("/", 1)[-1]
with open(os.environ["CURL_LOG"], "a") as f:
    f.write(" ".join(a) + "\n")
missing = os.environ.get("MISSING", "").split()
if "Authorization: Bearer secret" not in a:
    code = 401
else:
    code = 404 if name in missing else 200
body = (json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors",
                                   "c": "model-00001-of-00002.safetensors"}}) if name == "model.safetensors.index.json"
        else "x" * 7)
head = any(x.startswith("-") and "I" in x and not x.startswith("--") for x in a)
if head and "-w" in a:
    print(code, end="")
elif head:
    print(f"HTTP/1.1 {code}\r\ncontent-length: {len(body)}\r\n\r")
else:
    if code != 200:
        sys.exit(22)
    open(a[a.index("-o") + 1], "w").write(body)
'''
