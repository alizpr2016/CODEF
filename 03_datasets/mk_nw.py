V = "/home/user/vad"
s = open(f"{V}/paper19.py").read()
a = 'for ds in ("ped2", "av", "sh", "ub"):'; assert s.count(a) == 1
s = s.replace(a, 'NM["nw"] = "NWPU-42"\nfor ds in ("nw",):').replace("PAPER19 DONE", "P19NW DONE")
open(f"{V}/paper19nw.py", "w").write(s)
r = open(f"{V}/rev1.py").read()
a = 'for ds in ("ped2", "sh", "ub", "av"):'; assert r.count(a) == 1
r = r.replace(a, 'NM["nw"] = "NWPU-42"\n    for ds in ("nw",):').replace('exec(src[:src.index("PART = ")])', 'exec(open("/home/user/vad/paper19nw.py").read()[:open("/home/user/vad/paper19nw.py").read().index("PART = ")])')
open(f"{V}/rev1nw.py", "w").write(r)
print("ok")
