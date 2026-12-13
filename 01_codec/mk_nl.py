s = open("/home/user/vad/s1x_eval.py").read()
head = s.split('print("== %s %s')[0]
# s1x_eval builds p1 and then restricts to clips that have 1x scores; we want ALL clips plus a 1x mask.
head = head.replace("cl_in = [c for c in np.unique(clip) if not np.isnan(p1[clip == c]).any()]",
                    "cl_in = list(np.unique(clip))")
body = r'''
has1 = ~np.isnan(p1)
np.savez("/home/user/vad/cdf/nl_%s.npz" % ds, lab=lab, clip=clip, p=p, p1=np.nan_to_num(p1, nan=0.5), has1=has1,
         intra=it, s95=b["s95"], r=b["r"], mb=mb, eb=eb, cov=cov)
print("NL FEATS", ds, len(lab), "with 1x", int(has1.sum()))
'''
open("/home/user/vad/nl_feats.py", "w").write(head + body)
