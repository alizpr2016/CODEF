"""Gemma-4-31B rows: frozen VLM, ungated s+r, CoDEF, CoDEF-R; same codec features, weights,
window and rules as Qwen.  Run with HOME=/home/user/vad/gemma/h2 (an overlay of ~/vad/h in which
the Qwen score files point to the Gemma ones).  usage: gemma_eval.py ped2|sh|ub|av"""
import importlib.util, os, sys
import numpy as np
H = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("vf", f"{H}/v4final.py")
vf = importlib.util.module_from_spec(spec)
_o = sys.stdout; sys.stdout = open(os.devnull, "w"); spec.loader.exec_module(vf); sys.stdout = _o
v4, auc, ap = vf.v4, vf.auc, vf.ap
def table(name, lab, clip, p, tr, trclip, te):
    cov, z = vf.prep(tr, trclip, te, clip)
    pb = v4.causal_mean(p, clip, 7)
    bs = v4.causal_mean(z["s95"], clip, 7); br = v4.causal_mean(z["r"], clip, 7)
    a = 0.62 * cov; num, den = a * bs + 0.5 * br, a + 0.5; c = num / den
    hi, lo = pb > .9, pb < .1
    kap = auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]]) if min(hi.sum(), lo.sum()) >= 20 else 0.5
    rho = max(0.0, 2 * kap - 1); gA = 1 - np.abs(2 * pb - 1)
    f = lambda g: (0.75 * pb + g * num) / (0.75 + g * den)
    rows = [("Frozen VLM", pb), ("ungated", f(np.ones_like(pb))), ("CoDEF", f(gA)), ("CoDEF-R", f(np.maximum(gA, rho * (1 - pb))))]
    rhoT = rho if kap >= 0.62 else 0.0   # switched rule, frozen before Gemma ShT/UB/Avenue scores
    rows.append(("CoDEF-T", f(np.maximum(gA, rhoT * (1 - pb)))))
    rows.append(("CoDEF-C", f(np.maximum(gA, rho * cov * (1 - pb)))))   # rho scaled by motion coverage c_s
    print("== %s (Gemma)  frames %d  raw VLM AUC %.4f  coverage %.2f  kappa %.3f rho %.3f  confident hi %d lo %d" %
          (name, len(lab), auc(lab, p), cov, kap, rho, hi.sum(), lo.sum()))
    rng = np.random.default_rng(0); cl = np.unique(clip); ix = {k: np.where(clip == k)[0] for k in cl}
    picks = [np.concatenate([ix[k] for k in rng.choice(cl, len(cl))]) for _ in range(2000)]
    for t, s in rows:
        line = "  %-11s AUC %.4f  AP %.4f" % (t, auc(lab, s), ap(lab, s))
        if t != "Frozen VLM":
            d = [auc(lab[i], s[i]) - auc(lab[i], pb[i]) for i in picks]
            line += "  vs VLM %+.4f [%+.4f, %+.4f]" % (auc(lab, s) - auc(lab, pb), *np.percentile(d, [2.5, 97.5]))
        print(line, flush=True)
ds = sys.argv[1]
if ds == "ped2":
    tr, trclip, te, teclip, p, lab = v4.run_ped2(); table("Ped2", lab, teclip, p, tr, trclip, te)
elif ds == "sh":
    tr, trclip, te, teclip, p, lab = vf.load_sh(); table("ShanghaiTech", lab, teclip, p, tr, trclip, te)
elif ds in ("ub", "av"):
    path = "/home/user/vad/ub_eval.py" if ds == "ub" else "/home/user/vad/av/av_eval.py"
    src = open(path).read()
    if "gemma" in H: src = src.replace("/vlm/", "/vlm_gemma/").replace('f"{AV}/vlm"', 'f"{AV}/vlm_gemma"')
    src = src.split("q = np.clip(pb")[0] if ds == "ub" else src.split("cov, z = vf.prep")[0]
    os.chdir("/home/user/vad"); g = {}; exec(compile(src, ds, "exec"), g)
    table("UBnormal" if ds == "ub" else "Avenue", g["lab"], g["teclip"], g["p"], g["tr"], g["trclip"], g["te"])
