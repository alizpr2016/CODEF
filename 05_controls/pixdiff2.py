"""Pixel-domain control signal for ShanghaiTech and UBnormal, streamed (no dataset copy on disk): mean absolute luma
difference of consecutive frames at width 160, aligned to cdf/nl_{ds}.npz.  ShanghaiTech frames are read from the
dataset archives on S3 (endpoint/bucket from env), UBnormal videos from the remote zip.  usage: pixdiff2.py sh|ub"""
import io, json, os, subprocess, sys, tarfile, csv, numpy as np
from PIL import Image
V = "/home/user/vad"; W = 160
def small(b):
    im = Image.open(io.BytesIO(b)).convert("L"); return np.asarray(im.resize((W, max(1, round(im.height * W / im.width))), Image.BILINEAR), np.float32)
def diffs(fr):
    return [0.0] + [float(np.abs(fr[i] - fr[i - 1]).mean()) for i in range(1, len(fr))]
ds = sys.argv[1]; N = len(np.load(f"{V}/cdf/nl_{ds}.npz")["lab"])
if ds == "sh":
    import boto3
    segs = sorted(json.load(open(f"{V}/h/ds/shtech_official/segments.json")), key=lambda s: s["clip_index"])
    want = {"SHANGHAI/" + s["source_path"].split("/data/shanghaitech/")[1]: s for s in segs}
    res = {}; c = boto3.session.Session(profile_name="s3").client("s3", endpoint_url=os.environ["S3_ENDPOINT"], region_name="us-east-1")
    for key in ("vad/data/shanghaitech_test.tar", "vad/data/shanghaitech_train.tar"):
        body = c.get_object(Bucket=os.environ["S3_BUCKET"], Key=key)["Body"]; cur, buf = None, {}
        def flush():
            if cur in want and cur not in res:
                names = sorted(buf)[:want[cur]["count"]]; res[cur] = diffs([buf[n] for n in names])
                print("  clip", want[cur]["clip"], len(names), "done", len(res), "/", len(want), flush=True)
        tf = tarfile.open(fileobj=body, mode="r|")
        for m in tf:
            if not m.isfile(): continue
            d, n = os.path.dirname(m.name), os.path.basename(m.name)
            if d != cur:
                flush(); cur, buf = d, {}
            if d in want and d not in res: buf[n] = small(tf.extractfile(m).read())
        flush(); body.close()
    sig = sum((res["SHANGHAI/" + s["source_path"].split("/data/shanghaitech/")[1]] for s in segs), [])
else:
    sys.path.insert(0, V); from ub_remote import open_zip
    z = open_zip(); sig = []
    man = sorted(csv.DictReader(open(f"{V}/ub/test_manifest.csv")), key=lambda r: r["video"])
    for k, r in enumerate(man):
        v = r["video"]; tmp = f"{V}/ub/tmp/pix_{os.getpid()}.mp4"
        with open(tmp, "wb") as f: f.write(z.read("Scene%s/%s.mp4" % (v.split("_")[2], v)))
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", tmp, "-vsync", "passthrough", "-vf", f"scale={W}:-2",
                            "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True)
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of",
                             "csv=p=0", tmp], capture_output=True).stdout.decode().strip().split(",")
        os.remove(tmp)
        h = int(round(int(pr[1]) * W / int(pr[0]) / 2) * 2); a = np.frombuffer(p.stdout, np.uint8); T = len(a) // (W * h)
        a = a[:T * W * h].reshape(T, h, W).astype(np.float32); n = int(r["frames"])
        d = list(np.r_[0.0, np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))][:n]); d += [d[-1]] * (n - len(d)); sig += d
        if k % 20 == 0: print("  video", k, "/", len(man), flush=True)
sig = np.asarray(sig, np.float32); print(ds, "frames", len(sig), "expected", N, flush=True)
assert len(sig) == N, (len(sig), N)
np.save(f"{V}/cdf/pix_{ds}.npy", sig); print("PIXDIFF2 DONE", ds, flush=True)
