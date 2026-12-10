import os, re
KEYBLOCK = '''    key = None
    for line in open("/home/user/vad/vlm2.env"):
        if line.strip().startswith("GEMMA_API_KEY="):
            key = line.strip().split("=", 1)[1].strip().strip('"')
    if not key.startswith("ah-"):
        key = "ah-" + key
    env = {"VLM_URL": os.environ["GEMMA_URL"], "VLM_API_KEY": key,
           "VLM_MODEL": "gemma-4-31B-it"}
'''
for src, dst in (("/home/user/vad/ub_run.py", "/home/user/vad/ub_run_gemma.py"),
                 ("/home/user/vad/av_run.py", "/home/user/vad/av_run_gemma.py")):
    s = open(src).read()
    a = s.index("    e = {}\n"); b = s.index('    assert env["VLM_MODEL"] == "qwen3vl-30b", "unexpected model"\n')
    b += len('    assert env["VLM_MODEL"] == "qwen3vl-30b", "unexpected model"\n')
    s = s[:a] + KEYBLOCK + s[b:]
    n = s.count('/vlm"'); s = s.replace('/vlm"', '/vlm_gemma"')
    assert n == 1, (dst, n)
    open(dst, "w").write(s); print("wrote", dst)
