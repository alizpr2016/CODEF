#!/usr/bin/env python3
"""Gemma-4 single-request latency at 1x and 2x, same protocol as tm1x.py (8 frames per scale, interleaved,
concurrency 1, median).  Run only when no other Gemma job uses the endpoint.  Key read at run time, never printed."""
import json, os, shutil, sys, time, importlib.util
V = "/home/user/vad"
g = open(f"{V}/gem1x.py").read(); g = g[:g.index("def score_images")]
G = {}; exec(compile(g, "gem1x_head", "exec"), G); rcc = G["scorer"](); tmpl = rcc.PROMPTS["ped2"]
t = open(f"{V}/tm1x.py").read()
t = t[t.index("tmp = tempfile.mkdtemp"):t.index("res = {}")]
import tempfile, subprocess, io, base64
from PIL import Image
T = {"tempfile": tempfile, "subprocess": subprocess, "io": io, "base64": base64, "Image": Image, "os": os, "time": time,
     "importlib": importlib, "V": V, "rcc": rcc, "tmpl": tmpl}
exec(compile(t.replace("tm1x_", "tm1g_"), "tm1x_part", "exec"), T)
res = {}
for name in ("ped2", "av", "sh", "ub"):
    fn = {"ped2": T["ped2"], "av": T["avenue"], "sh": T["sh"], "ub": T["ub"]}[name]
    files = fn()[:8]; E = {sc: [T["enc"](f, sc)[0] for f in files] for sc in (1.0, 2.0)}
    lat = {1.0: [], 2.0: []}
    for i in range(8):
        for sc in ((1.0, 2.0) if i % 2 == 0 else (2.0, 1.0)):
            t0 = time.perf_counter(); T["call"](E[sc][i]); lat[sc].append(time.perf_counter() - t0)
    res[name] = {"latency_ms_conc1_%gx" % sc: 1000 * sorted(lat[sc])[4] for sc in (1.0, 2.0)}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(f"{V}/tm1g.json", "w"), indent=1)
shutil.rmtree(T["tmp"], ignore_errors=True)
print("TM1G DONE", flush=True)
