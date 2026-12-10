"""Run the unchanged Qwen scorer (run_cue_conditions.py) against Gemma-4-31B.
Only the endpoint, key and model change; prompt, 2x LANCZOS, JPEG q85, P(YES) are identical.
The key is read from ~/vad/vlm2.env at run time and never printed.
usage: python3 gemma_score.py <run_cue_conditions args...>"""
import os, sys
key = None
for line in open("/home/user/vad/vlm2.env"):
    if line.strip().startswith("GEMMA_API_KEY="):
        key = line.strip().split("=", 1)[1].strip().strip('"')
if not key.startswith("ah-"):
    key = "ah-" + key
ENV = {"VLM_URL": os.environ["GEMMA_URL"], "VLM_API_KEY": key,
       "VLM_MODEL": "gemma-4-31B-it"}
src = open("/home/user/vad/codes/02_vlm/run_cue_conditions.py").read()
assert src.count("ENV = load_env()") == 1
g = {"__name__": "__main__", "__ENV__": ENV}
sys.argv = ["run_cue_conditions.py"] + sys.argv[1:]
exec(compile(src.replace("ENV = load_env()", "ENV = __ENV__"), "run_cue_conditions.py", "exec"), g)
