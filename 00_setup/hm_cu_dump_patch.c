/* =====================================================================
 * HM DECODER PATCH  --  dump per-CU (size, depth, type) + residual energy
 * =====================================================================
 *
 * Target: HM reference software (any 16.x).  Two small edits, both in
 *         Lib/TLibDecoder/TDecCu.cpp.  No header changes required.
 *
 * What you get, one CSV row per coded CU:
 *     poc, ctu_addr, cu_x, cu_y, cu_w, cu_h, depth, pred_mode, part_size, resi_energy
 *   - poc        : picture order count (frame index in display order)
 *   - cu_x,cu_y  : luma pixel position of the CU top-left
 *   - cu_w,cu_h  : CU size in luma samples (8,16,32,64)  <-- the quad-tree leaf size
 *   - depth      : quad-tree split depth (0=64x64 CTU ... larger=smaller CU)
 *   - pred_mode  : 0=INTER, 1=INTRA   (i.e. per-CU I/P/B-ish coding mode)
 *   - part_size  : PU partition enum (2Nx2N, NxN, 2NxN, ...)
 *   - resi_energy: sum of |residual| over the luma reconstruction block
 *                  (a cheap proxy for "how much residual this CU carried")
 *
 * NOTE on residual: HM does not keep raw quantized coefficients lying around
 * conveniently per-CU after parsing; the *simplest robust* residual proxy is
 * to read the residual YUV buffer (m_ppcYuvResi) right where the decoder adds
 * it back to the prediction.  That is what we sum below.  If you need the
 * exact quantized transform coefficients instead, that requires hooking
 * TComTrQuant::invRecurTransformNxN -- ask and I'll write that variant.
 *
 * ---------------------------------------------------------------------
 * STEP 0 -- add a global file handle (top of TDecCu.cpp, after #includes)
 * --------------------------------------------------------------------- */

#include <cstdio>
static FILE* g_cuDump = NULL;
static inline void openCuDump()
{
  if (!g_cuDump)
  {
    g_cuDump = fopen("cu_dump.csv", "w");
    fprintf(g_cuDump,
      "poc,ctu_addr,cu_x,cu_y,cu_w,cu_h,depth,pred_mode,part_size,resi_energy\n");
  }
}

/* ---------------------------------------------------------------------
 * STEP 1 -- dump CU geometry + mode.
 *
 * Find TDecCu::xDecodeCU(...).  After the CU has been fully decoded for a
 * leaf (i.e. in the branch where it is NOT further split -- right after
 * xFinishDecodeCU is called, or at the end of the leaf-CU handling),
 * insert the block below.  `pcCU`, `uiAbsPartIdx`, `uiDepth` are in scope.
 *
 * If you prefer, drop it inside xFinishDecodeCU(pcCU, uiAbsPartIdx,
 * uiDepth, ...) which is the natural per-leaf-CU finish point.
 * --------------------------------------------------------------------- */

void __dumpCU(TComDataCU* pcCU, UInt uiAbsPartIdx, UInt uiDepth)
{
  openCuDump();

  const Int poc   = pcCU->getSlice()->getPOC();
  const UInt ctu  = pcCU->getCtuRsAddr();
  const Int cuX   = pcCU->getCUPelX()
                  + g_auiRasterToPelX[g_auiZscanToRaster[uiAbsPartIdx]];
  const Int cuY   = pcCU->getCUPelY()
                  + g_auiRasterToPelY[g_auiZscanToRaster[uiAbsPartIdx]];
  const Int cuW   = (Int)pcCU->getWidth (uiAbsPartIdx);
  const Int cuH   = (Int)pcCU->getHeight(uiAbsPartIdx);
  const Int mode  = (pcCU->getPredictionMode(uiAbsPartIdx) == MODE_INTRA) ? 1 : 0;
  const Int part  = (Int)pcCU->getPartitionSize(uiAbsPartIdx);

  /* residual energy filled in by STEP 2; default 0 if not measured */
  fprintf(g_cuDump, "%d,%u,%d,%d,%d,%d,%u,%d,%d,%lld\n",
          poc, ctu, cuX, cuY, cuW, cuH, uiDepth, mode, part,
          (long long)0);
  fflush(g_cuDump);
}

/* ---------------------------------------------------------------------
 * STEP 2 (optional) -- residual energy.
 *
 * In TDecCu::xReconInter(...) and TDecCu::xReconIntraQT(...) the decoder
 * holds the residual block in m_ppcYuvResi[uiDepth] just before it is
 * clipped/added to prediction (see the addClip line ~466 in TDecCu.cpp:
 *     m_ppcYuvReco[uiDepth]->addClip(... m_ppcYuvResi[uiDepth] ...)
 * Right BEFORE that addClip call, insert:
 *
 *     g_lastResiEnergy = __resiEnergyLuma(m_ppcYuvResi[uiDepth],
 *                                         pcCU->getWidth(0),
 *                                         pcCU->getHeight(0));
 *
 * and change STEP 1's fprintf to print g_lastResiEnergy instead of 0.
 * --------------------------------------------------------------------- */

static long long g_lastResiEnergy = 0;

long long __resiEnergyLuma(TComYuv* resi, Int w, Int h)
{
  long long e = 0;
  const Pel* p = resi->getAddr(COMPONENT_Y);
  const Int  stride = resi->getStride(COMPONENT_Y);
  for (Int y = 0; y < h; ++y)
    for (Int x = 0; x < w; ++x)
    {
      Pel v = p[y * stride + x];
      e += (v < 0) ? -v : v;
    }
  return e;
}

/* =====================================================================
 * BUILD
 * =====================================================================
 *  cd HM-16.xx/build/linux        (or use the provided makefiles)
 *  make
 *  ./bin/TAppDecoderStatic -b input.265 -o /dev/null
 *  -> produces cu_dump.csv in the working directory
 *
 * The decoder already has a `-d` / DecodingRefreshType debug; you do NOT
 * need it.  The CSV is written unconditionally once openCuDump() runs.
 * ===================================================================== */
