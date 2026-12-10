"""Make a parse-only copy of the instrumented HM decoder in ~/vad/hm_parse.
With HM_PARSE_ONLY=1 the decoder still entropy-decodes every CTU, derives motion
vectors (merge/AMVP and TMVP need only parsed data and compressed motion), walks
every leaf CU and writes the same CSV row -- but skips intra/inter prediction,
inverse transform, picture copy, deblocking and SAO.  HEVC parsing never reads
reconstructed samples, so the CSV must be identical; that is checked separately."""
import os, re, shutil, sys
src = os.path.expanduser("~/vad/codes/HM")
dst = os.path.expanduser("~/vad/hm_parse")
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("build", "bin", "*.csv"))

cu = f"{dst}/source/Lib/TLibDecoder/TDecCu.cpp"
s = open(cu).read()
old = "  m_ppcCU[uiDepth]->copySubCU( pCtu, uiAbsPartIdx );\n"
assert s.count(old) == 1
s = s.replace(old, old + (
    "  static const Bool s_parseOnly = (getenv(\"HM_PARSE_ONLY\") != NULL);\n"
    "  if (s_parseOnly) { CU_EXTRACT( m_ppcCU[uiDepth], 0 ); return; }\n"))
if "#include <cstdlib>" not in s:
    s = "#include <cstdlib>\n" + s
open(cu, "w").write(s)

gop = f"{dst}/source/Lib/TLibDecoder/TDecGop.cpp"
g = open(gop).read()
a = "  m_pcLoopFilter->loopFilterPic( pcPic );\n"
b = "  if( pcSlice->getSPS()->getUseSAO() )\n"
assert g.count(a) == 1 and g.count(b) == 1
g = g.replace(a, "  const Bool parseOnly = (getenv(\"HM_PARSE_ONLY\") != NULL);\n"
                 "  if (!parseOnly) m_pcLoopFilter->loopFilterPic( pcPic );\n")
g = g.replace(b, "  if( !parseOnly && pcSlice->getSPS()->getUseSAO() )\n")
if "#include <cstdlib>" not in g:
    g = "#include <cstdlib>\n" + g
open(gop, "w").write(g)
print("patched", dst)
