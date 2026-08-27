#!/usr/bin/env python3
"""
apply_hm_patch.py — compatibility-safe HM patch helper
======================================================

The current pipeline expects the patched HM decoder to emit `cu_decode_info.csv`
with the schema checked by validate_cu_csv.py:

  POC,CTUAddr,AbsPartIdx,Depth,CUSize,PosX,PosY,PredMode,PartMode,
  MVL0x,MVL0y,MVL1x,MVL1y,RefIdxL0,RefIdxL1,CBF_Y,SumAbsCoeffY

The older patch embedded in previous revisions emitted `cu_dump.csv` with a
legacy schema and no motion-vector columns. Using that old patch would silently
break pipeline_hm.py / parse_hm_decode_info.py. Therefore this script now fails
fast by default.

Use `--legacy-cudump` only if you intentionally want the old cu_dump.csv path
for parse_cu_dump.py. Do NOT use it for the current compressed-domain pipeline.
"""
import argparse
import sys
from pathlib import Path

LEGACY_SOURCE = '#!/usr/bin/env python3\n"""\napply_hm_patch.py  --  patch HM-16.20 to dump per-CU info + residual energy\n===========================================================================\n\nInstead of a line-number diff (fragile), this finds the right anchors in\nTDecCu.cpp by their code text and injects the dump logic. Idempotent: running\ntwice does nothing the second time.\n\nWHAT IT ADDS\n------------\nWrites `cu_dump.csv` during decoding, one row per leaf CU:\n    poc,ctu_addr,cu_x,cu_y,cu_w,cu_h,depth,pred_mode,part_size,resi_energy\n\nUSAGE\n-----\n    python apply_hm_patch.py /path/to/HM-16.20/source/Lib/TLibDecoder/TDecCu.cpp\n    # then rebuild HM:\n    #   cd HM-16.20/build/linux && make\n    #   ./bin/TAppDecoderStatic -b in.265 -o /dev/null   -> cu_dump.csv\n\nPass --revert to undo.\n"""\nimport argparse, os, re, sys\n\nMARK = "/*__CUDUMP__*/"   # marker so we never double-inject\n\n# ---- block A: globals + helpers, injected right after the last #include ----\nBLOCK_A = f"""\n{MARK}\n#include <cstdio>\nstatic FILE* g_cuDump = NULL;\nstatic long long g_lastResiEnergy = 0;\nstatic inline void __openCuDump() {{\n  if (!g_cuDump) {{\n    g_cuDump = fopen("cu_dump.csv", "w");\n    fprintf(g_cuDump,\n      "poc,ctu_addr,cu_x,cu_y,cu_w,cu_h,depth,pred_mode,part_size,resi_energy\\\\n");\n  }}\n}}\nstatic long long __resiEnergyLuma(TComYuv* resi, Int w, Int h) {{\n  long long e = 0;\n  const Pel* p = resi->getAddr(COMPONENT_Y);\n  const Int  stride = resi->getStride(COMPONENT_Y);\n  for (Int y = 0; y < h; ++y)\n    for (Int x = 0; x < w; ++x) {{ Pel v = p[y*stride+x]; e += (v<0)?-v:v; }}\n  return e;\n}}\nstatic inline void __dumpCU(TComDataCU* pcCU, UInt uiAbsPartIdx, UInt uiDepth) {{\n  __openCuDump();\n  const Int  poc  = pcCU->getSlice()->getPOC();\n  const UInt ctu  = pcCU->getCtuRsAddr();\n  const Int  cuX  = pcCU->getCUPelX() + g_auiRasterToPelX[g_auiZscanToRaster[uiAbsPartIdx]];\n  const Int  cuY  = pcCU->getCUPelY() + g_auiRasterToPelY[g_auiZscanToRaster[uiAbsPartIdx]];\n  const Int  cuW  = (Int)pcCU->getWidth (uiAbsPartIdx);\n  const Int  cuH  = (Int)pcCU->getHeight(uiAbsPartIdx);\n  const Int  mode = (pcCU->getPredictionMode(uiAbsPartIdx) == MODE_INTRA) ? 1 : 0;\n  const Int  part = (Int)pcCU->getPartitionSize(uiAbsPartIdx);\n  fprintf(g_cuDump, "%d,%u,%d,%d,%d,%d,%u,%d,%d,%lld\\\\n",\n          poc, ctu, cuX, cuY, cuW, cuH, uiDepth, mode, part, g_lastResiEnergy);\n  fflush(g_cuDump);\n  g_lastResiEnergy = 0;\n}}\n"""\n\n# ---- residual capture, injected just before the reconstruction addClip ----\n# HM-16.20 TDecCu.cpp has, in xReconInter / xReconIntraQT / xDecodeInterTexture,\n# calls like:  m_ppcYuvReco[uiDepth]->addClip( ... m_ppcYuvResi[uiDepth] ... );\nRESI_ANCHOR_RE = re.compile(\n    r"(m_ppcYuvReco\\[uiDepth\\]->addClip\\(\\s*m_ppcYuvReco\\[uiDepth\\],\\s*m_ppcYuvResi\\[uiDepth\\])")\nRESI_INJECT = (\n    "g_lastResiEnergy = __resiEnergyLuma(m_ppcYuvResi[uiDepth], "\n    "pcCU->getWidth(0), pcCU->getHeight(0)); " + MARK + "\\n      \\\\1")\n\n# ---- CU dump call, injected at the end of a decoded leaf CU ----\n# In HM-16.20, xDecodeCU(...) calls xFinishDecodeCU(...) for a leaf. We inject\n# the dump right after that call. Signature varies slightly, so match loosely.\nFINISH_ANCHOR_RE = re.compile(\n    r"(xFinishDecodeCU\\(\\s*pcCU,\\s*uiAbsPartIdx,\\s*uiDepth[^;]*\\);)")\nFINISH_INJECT = r"\\1 __dumpCU(pcCU, uiAbsPartIdx, uiDepth); " + MARK\n\n\ndef patch(path):\n    src = open(path, encoding="utf-8", errors="surrogateescape").read()\n    if MARK in src:\n        print("[skip] already patched.")\n        return\n    orig = src\n\n    # A) inject globals after the last top-of-file #include line\n    inc_iter = list(re.finditer(r\'^#include[^\\n]*\\n\', src, flags=re.M))\n    if not inc_iter:\n        sys.exit("[error] no #include found; is this TDecCu.cpp?")\n    last_inc_end = inc_iter[-1].end()\n    src = src[:last_inc_end] + BLOCK_A + src[last_inc_end:]\n\n    # B) residual capture before addClip (may match 0..n times; that\'s fine)\n    src, nresi = RESI_ANCHOR_RE.subn(RESI_INJECT, src)\n\n    # C) CU dump after xFinishDecodeCU\n    src, nfin = FINISH_ANCHOR_RE.subn(FINISH_INJECT, src)\n\n    if nfin == 0:\n        sys.exit("[error] could not find xFinishDecodeCU call anchor.\\n"\n                 "        Open TDecCu.cpp and search \'xFinishDecodeCU\' to inject __dumpCU manually.")\n\n    open(path + ".bak", "w", encoding="utf-8", errors="surrogateescape").write(orig)\n    open(path, "w", encoding="utf-8", errors="surrogateescape").write(src)\n    print(f"[ok] patched {path}")\n    print(f"      - residual capture sites: {nresi}")\n    print(f"      - CU dump sites        : {nfin}")\n    print(f"      - backup written       : {path}.bak")\n    if nresi == 0:\n        print("[warn] residual anchor not found -> resi_energy column will be 0.\\n"\n              "       CU size/depth/mode still work. Tell me and I\'ll widen the anchor.")\n\n\ndef revert(path):\n    bak = path + ".bak"\n    if not os.path.exists(bak):\n        sys.exit("[error] no .bak to revert from.")\n    open(path, "w", encoding="utf-8", errors="surrogateescape").write(\n        open(bak, encoding="utf-8", errors="surrogateescape").read())\n    os.remove(bak)\n    print(f"[ok] reverted {path}")\n\n\nif __name__ == "__main__":\n    ap = argparse.ArgumentParser()\n    ap.add_argument("tdeccu_cpp", help="path to HM-16.20 .../Lib/TLibDecoder/TDecCu.cpp")\n    ap.add_argument("--revert", action="store_true")\n    a = ap.parse_args()\n    if not os.path.isfile(a.tdeccu_cpp):\n        sys.exit(f"[error] not found: {a.tdeccu_cpp}")\n    revert(a.tdeccu_cpp) if a.revert else patch(a.tdeccu_cpp)\n'

LEGACY_NOTICE = """
[blocked] This legacy patch creates cu_dump.csv, not cu_decode_info.csv.
          The current pipeline requires MV/residual/CU columns in cu_decode_info.csv.
          Use the current CUExtractor/HM patch for this project, or run with
          --legacy-cudump only for the old parse_cu_dump.py workflow.
""".strip()


def write_legacy_copy(out_path: Path) -> None:
    out_path.write_text(LEGACY_SOURCE, encoding="utf-8")
    print(f"[ok] wrote legacy patch script to {out_path}")
    print("     Run it only for the old cu_dump.csv workflow, not for current pipeline_hm.py.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Safe wrapper preventing the old HM cu_dump patch from being used with the current cu_decode_info pipeline.")
    ap.add_argument("tdeccu_cpp", nargs="?", help="path to HM TDecCu.cpp; blocked unless --legacy-cudump is set")
    ap.add_argument("--revert", action="store_true", help="legacy option; blocked unless --legacy-cudump is set")
    ap.add_argument("--legacy-cudump", action="store_true", help="allow/export the old cu_dump.csv patch workflow")
    ap.add_argument("--write-legacy-script", default="apply_hm_patch_legacy_cudump.py", help="where to write the old patch script when --legacy-cudump is used")
    args = ap.parse_args()

    if not args.legacy_cudump:
        sys.exit(LEGACY_NOTICE)

    write_legacy_copy(Path(args.write_legacy_script))


if __name__ == "__main__":
    main()
