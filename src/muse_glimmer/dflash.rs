//! DFlash2 parallel block-diffusion drafter for Muse Glimmer 1.5 (`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`).
//! Uses `GroupedDynamicCausalConv` (prepare/finish), sliding-window bidirectional block attention with
//! QK-RMSNorm + NeoX RoPE, SwiGLU FFN, and low-rank `CandidateSelector` (`top_k = 16`).
//!
//! With the device forward the whole drafter runs on the GPU (`DfGpu`): the target's captured layer rows stay in VRAM
//! (`MuseDevice::capture_buf`), `commit_ctx` projects them (`fc` as one column slice per captured layer, `enc_norm`,
//! K/V, QK norm + RoPE) into a windowed K/V ring, and `draft_block` runs the 5 layers, the target `lm_head` and the
//! selector projection with no host round trip; only the top-k candidates (`topk_rows`) and the `k_eff x rank`
//! selector rows come back. The host reference below stays for `dev == None` and `STRATA_DFLASH_HOST=1`.
use super::device::{MuseDevice, upload_mat, upload_vec, VERIFY_MAX};
use super::forward::MuseModel;
use crate::backend::{att_gqa_min, Backend, Buf, GpuTensor, ATT_SPLITS, SAME_X};
use crate::deepseek::mat::{Mat, matvec_rows, vec_f32};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::quant::GgmlType;
use crate::weights::dot;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;

/// Positions a device commit projects per launch sequence (a prefill chunk takes several).
const COMMIT_CH: usize = 64;
/// The windowed K/V ring drops rows in multiples of this (as `MuseDevice`).
const DROP_STEP: usize = 128;
/// Graph keys of the device drafter (its backend is the target's own, which records no other graphs).
const KEY_DRAFT: u64 = 0x4D47_DF00_0000_0000;
const KEY_COMMIT: u64 = 0x4D47_DC00_0000_0000;

/// `STRATA_DFLASH_HOST=1`: run the host reference drafter even when the target runs on a device.
pub fn host_forced() -> bool {
    static H: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *H.get_or_init(|| std::env::var_os("STRATA_DFLASH_HOST").is_some_and(|v| !v.is_empty() && v != "0"))
}

fn env_on(name: &str) -> bool { std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0") }

/// A drafter matrix: the host view, plus its device copy for the host reference's `mv_rows` (forced host drafter).
struct Dw<'a> {
    m: Mat<'a>,
    g: Option<GpuTensor>,
}

impl<'a> Dw<'a> {
    fn load(g: &'a Gguf, name: &str, dev: Option<&dyn Backend>) -> Result<Self> {
        let m = Mat::load_host(g, name)?;
        let gpu = match dev {
            Some(b) => Some(upload_mat(g, name, b)?),
            None => None,
        };
        Ok(Dw { m, g: gpu })
    }

    /// Rows of `W x`, on the device when it holds the matrix.
    fn mv(&self, dev: Option<&MuseDevice>, xs: &[&[f32]]) -> Vec<f32> {
        match (dev, &self.g) {
            (Some(d), Some(t)) => d.mv_rows(t, xs).unwrap_or_else(|e| { crate::say!("dflash: device matvec failed ({e:#}); using the host"); matvec_rows(&self.m, xs) }),
            _ => matvec_rows(&self.m, xs),
        }
    }
}

struct DfConv<'a> {
    base: Vec<f32>, // [2, K, H]
    proj: Dw<'a>,   // [H, 2*K*G]
}

struct DfLayer<'a> {
    attn_norm: Vec<f32>,
    attn_conv: Option<DfConv<'a>>,
    wq: Dw<'a>,
    wk: Dw<'a>,
    wv: Dw<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: Dw<'a>,
    ffn_norm: Vec<f32>,
    ffn_conv: Option<DfConv<'a>>,
    gate: Dw<'a>,
    up: Dw<'a>,
    down: Dw<'a>,
}

struct Selector<'a> {
    hidden: Dw<'a>,       // [H, rank]
    pred: Dw<'a>,         // [rank, vocab], host only (16 rows read per draft)
    succ: Dw<'a>,         // [rank, vocab], host only
    rank: usize,
    top_k: usize,
}

/// One drafter conv on the device: the dynamic-weight projection and the `[2, K, H]` base.
struct GConv {
    proj: GpuTensor,
    base: Buf,
}

/// One drafter layer on the device, with its windowed K/V ring.
struct GLayer {
    attn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    ffn_norm: Buf,
    attn_conv: Option<GConv>,
    ffn_conv: Option<GConv>,
    wq: GpuTensor,
    wk: GpuTensor,
    wv: GpuTensor,
    wo: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    kc: Buf,
    vc: Buf,
    swa: bool,
}

/// Shapes the device kernels need.
#[derive(Clone, Copy)]
struct DfShape {
    n: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    n_ff: usize,
    eps: f32,
    rope_base: f32,
    conv_gs: usize,
    conv_k: usize,
    window: usize,
}

/// The device drafter: weights, the K/V ring and activation scratch (draft rows: `VERIFY_MAX`; commit rows:
/// `COMMIT_CH`).
struct DfGpu {
    sh: DfShape,
    /// `fc.weight` cut into one `[n, n]` column slice per captured target layer, so the commit reads each layer's
    /// captured rows where the target's forward left them.
    fc: Vec<GpuTensor>,
    enc_norm: Buf,
    out_norm: Buf,
    layers: Vec<GLayer>,
    sel_hidden: Option<GpuTensor>,
    /// Ring rows per layer, and bytes of one K / V row.
    rows: usize,
    k_row: usize,
    v_row: usize,
    /// All layers are windowed: old rows are dropped (`swa_base` positions so far), so VRAM stays fixed.
    ring: bool,
    swa_base: usize,
    x: Buf,
    h: Buf,
    h2: Buf,
    mix: Buf,
    ye: Buf,
    dynw: Buf,
    q: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
    hproj: Buf,
    amax: Buf,
    /// Per layer `[COMMIT_CH, kvw]` (the commit projects all layers before the norms).
    kraw: Buf,
    kn: Buf,
    v: Buf,
    /// fc slice outputs (`[parts][VERIFY_MAX][n]`, or one `[COMMIT_CH][n]` accumulator for the GEMM path) and the
    /// normed `target_hidden`.
    fcy: Buf,
    th: Buf,
    /// Quantized-x scratch (`quant_xq` layout): the n-wide rows, one region per fc slice, attention output, SwiGLU.
    hq: Buf,
    fcq: Buf,
    fcq_stride: usize,
    attq: Buf,
    ffq: Buf,
    step_abs: Buf,
    step_row: Buf,
    step_att: Buf,
    graph: bool,
    /// `STRATA_DFLASH_GEMM=<rows>`: draft blocks of at least this many rows run their projections as the int8
    /// `gemm_dense` instead of `gemvq` (0: never).
    gemm_from: usize,
}

pub struct DFlashCheckpoint {
    ctx_len: usize,
    ctx_base: Vec<usize>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    gpu_ring: bool,
    gpu_swa_base: usize,
    gpu_k: Vec<Vec<u8>>,
    gpu_v: Vec<Vec<u8>>,
}

pub struct MuseDFlash<'a> {
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layers: Vec<usize>, // 0-indexed Raon layer outputs to capture
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    eps: f32,
    rope_base: f32,
    conv_k: usize,
    conv_gs: usize,
    swa_window: usize,
    /// Per-layer sliding-window flag (`dflash.attention.sliding_window_pattern`).
    swa: Vec<bool>,
    fc: Dw<'a>,
    enc_norm: Vec<f32>,
    out_norm: Vec<f32>,
    layers: Vec<DfLayer<'a>>,
    selector: Option<Selector<'a>>,
    // Per-layer cached context K/V: [pos * n_head_kv * head_dim]
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    /// Absolute position of cache row 0 for each layer (old sliding-window rows are dropped).
    ctx_base: Vec<usize>,
    ctx_len: usize,
    /// The device drafter (target on a device and no `STRATA_DFLASH_HOST`).
    gpu: Option<DfGpu>,
    /// A device error stopped drafting (decode goes on without it).
    broken: bool,
    /// The mask token's raw embedding, read once.
    mask_emb: Vec<f32>,
    // Kept last so its mmap outlives all matrix views above.
    _gguf: Option<Box<Gguf>>,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// NeoX-style rotary embedding in-place on `n_heads` heads of dimension `hd` at position `pos`.
fn rope_neox_inplace(v: &mut [f32], n_heads: usize, hd: usize, pos: usize, base: f32) {
    let half = hd / 2;
    let p = pos as f32;
    for i in 0..half {
        let inv_freq = base.powf(-2.0 * i as f32 / hd as f32);
        let (si, co) = (p * inv_freq).sin_cos();
        for s in v.chunks_exact_mut(hd).take(n_heads) {
            let (a, b) = (s[i], s[i + half]);
            s[i] = a * co - b * si;
            s[i + half] = a * si + b * co;
        }
    }
}

/// DFlash2 `GroupedDynamicCausalConv` (matches `src/vulkan/shaders/dflash2_conv.comp`).
/// `x`: `[T, H]`, `dyn_w`: `[T, 2, K, G]`, `base`: `[2, K, H]`, `part`: 0 (prepare) or 1 (finish).
fn dflash2_conv(x: &[f32], dyn_w: &[f32], base: &[f32], h: usize, gs: usize, k: usize, t_len: usize, part: usize) -> Vec<f32> {
    let g_cnt = h / gs;
    let mut out = vec![0.0f32; t_len * h];
    for t in 0..t_len {
        let dst = &mut out[t * h..(t + 1) * h];
        for off in 0..k {
            if t >= off {
                let src = &x[(t - off) * h..(t - off + 1) * h];
                let b_row = &base[(part * k + off) * h..(part * k + off + 1) * h];
                let d_row = &dyn_w[((t * 2 + part) * k + off) * g_cnt..((t * 2 + part) * k + off + 1) * g_cnt];
                for (((dst, b), src), &d) in dst.chunks_exact_mut(gs).zip(b_row.chunks_exact(gs))
                    .zip(src.chunks_exact(gs)).zip(d_row) {
                    for i in 0..gs { dst[i] += (b[i] + d) * src[i]; }
                }
            }
        }
    }
    out
}

/// `STRATA_DFLASH_QUANT=q3k|q2k`: requantize large drafter matrices on upload (shrinks Q4_K 1.53 GiB -> ~1.16 GiB
/// Q3_K or ~0.90 GiB Q2_K so IQ3_XXS + DFlash-2 fits in 12 GB VRAM and reads fewer bytes per draft step).
fn requant_target() -> Option<GgmlType> {
    match std::env::var("STRATA_DFLASH_QUANT").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("q3k") | Some("q3_k") => Some(GgmlType::Q3K),
        Some("q2k") | Some("q2_k") => Some(GgmlType::Q2K),
        _ => None,
    }
}

fn requant_rows(src_ty: GgmlType, src: &[u8], rows: usize, cols: usize, dst_ty: GgmlType) -> Vec<u8> {
    let srb = src_ty.row_bytes(cols as u64);
    let drb = dst_ty.row_bytes(cols as u64);
    let mut dst = vec![0u8; rows * drb];
    dst.par_chunks_exact_mut(drb).enumerate().for_each(|(r, out_row)| {
        let mut f32_row = vec![0.0f32; cols];
        crate::quant::dequant_row(src_ty, &src[r * srb..(r + 1) * srb], &mut f32_row);
        match dst_ty {
            GgmlType::Q3K => crate::quant::quantize_row_q3k(&f32_row, out_row),
            GgmlType::Q2K => crate::quant::quantize_row_q2k(&f32_row, out_row),
            _ => unreachable!(),
        }
    });
    dst
}

fn upload_dflash_mat(g: &Gguf, name: &str, dev: &dyn Backend, target: Option<GgmlType>, stats: &mut (usize, usize)) -> Result<GpuTensor> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    let ty = GgmlType::from_u32(t.ty)?;
    let cols = t.dims[0] as usize;
    let rows = t.dims[1..].iter().product::<u64>() as usize;
    let scale = name
        .strip_suffix(".weight")
        .and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
        .filter(|st| st.ty == 0)
        .and_then(|st| g.bytes(st).try_into().ok())
        .map_or(1.0, f32::from_le_bytes);
    let raw = g.bytes(t);
    stats.0 += raw.len();
    if let Some(tty) = target
        && cols % 256 == 0
        && rows * cols >= 262_144
        && tty.row_bytes(cols as u64) < ty.row_bytes(cols as u64)
    {
        let buf = requant_rows(ty, raw, rows, cols, tty);
        stats.1 += buf.len();
        let tensor = crate::weights::Tensor { ty: tty, cols, rows, data: &buf, scale };
        return dev.upload(&tensor).with_context(|| format!("upload {name} ({})", tty.name()));
    }
    stats.1 += raw.len();
    let tensor = crate::weights::Tensor { ty, cols, rows, data: raw, scale };
    dev.upload(&tensor).with_context(|| format!("upload {name}"))
}

/// `name` (`rows` x `parts * pc` columns) uploaded as `parts` matrices of `pc` columns each: slice k holds columns
/// `k * pc .. (k + 1) * pc` of every row, so `W [x_0; ..; x_{p-1}] = sum_k W_k x_k`.
fn upload_col_slices(g: &Gguf, name: &str, parts: usize, dev: &dyn Backend, target: Option<GgmlType>, stats: &mut (usize, usize)) -> Result<Vec<GpuTensor>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    let ty = GgmlType::from_u32(t.ty)?;
    let cols = t.dims[0] as usize;
    let rows = t.dims[1..].iter().product::<u64>() as usize;
    ensure!(parts > 0 && cols % parts == 0, "{name}: {cols} columns do not split into {parts} slices");
    let pc = cols / parts;
    ensure!(pc % ty.block_elems() == 0, "{name}: a slice of {pc} columns cuts a {} block", ty.name());
    let (rb, pb) = (ty.row_bytes(cols as u64), ty.row_bytes(pc as u64));
    ensure!(pb * parts == rb, "{name}: slice rows of {pb} bytes do not tile rows of {rb}");
    let scale = name
        .strip_suffix(".weight")
        .and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
        .filter(|st| st.ty == 0)
        .and_then(|st| g.bytes(st).try_into().ok())
        .map_or(1.0, f32::from_le_bytes);
    let data = g.bytes(t);
    ensure!(data.len() >= rows * rb, "{name}: {} bytes for {rows} rows of {rb}", data.len());
    stats.0 += rows * rb;
    let do_rq = target.filter(|&tty| pc % 256 == 0 && tty.row_bytes(pc as u64) < pb);
    let mut out = Vec::with_capacity(parts);
    let mut buf = vec![0u8; rows * pb];
    for k in 0..parts {
        for r in 0..rows {
            let src = r * rb + k * pb;
            buf[r * pb..(r + 1) * pb].copy_from_slice(&data[src..src + pb]);
        }
        if let Some(tty) = do_rq {
            let rbuf = requant_rows(ty, &buf, rows, pc, tty);
            stats.1 += rbuf.len();
            let tensor = crate::weights::Tensor { ty: tty, cols: pc, rows, data: &rbuf, scale };
            out.push(dev.upload(&tensor).with_context(|| format!("upload {name} slice {k} ({})", tty.name()))?);
        } else {
            stats.1 += buf.len();
            let tensor = crate::weights::Tensor { ty, cols: pc, rows, data: &buf, scale };
            out.push(dev.upload(&tensor).with_context(|| format!("upload {name} slice {k}"))?);
        }
    }
    Ok(out)
}

/// Pick the drafter token per position: the top-k target candidates of each row, rescored by the low-rank
/// predecessor/successor selector (`u + <pred[prev] * h_proj, succ[cand]>`), chained through the chosen tokens.
fn select_path(sel: &Selector, anchor: u32, cands: &[Vec<(usize, f32)>], h_proj: &[f32]) -> Vec<u32> {
    let rank = sel.rank;
    let mut pred = anchor;
    let mut out = Vec::with_capacity(cands.len());
    let mut pred_vec = vec![0.0f32; rank];
    let mut succ_vec = vec![0.0f32; rank];
    let mut q_vec = vec![0.0f32; rank];
    for (pos, row) in cands.iter().enumerate() {
        sel.pred.m.row_into(pred as usize, &mut pred_vec);
        let hp = &h_proj[pos * rank..(pos + 1) * rank];
        for r in 0..rank { q_vec[r] = pred_vec[r] * hp[r]; }
        let mut best_tok = row.first().map_or(0, |c| c.0 as u32);
        let mut best_s = f32::NEG_INFINITY;
        for &(idx, u) in row {
            sel.succ.m.row_into(idx, &mut succ_vec);
            let s = u + dot(&q_vec, &succ_vec);
            if s > best_s {
                best_s = s;
                best_tok = idx as u32;
            }
        }
        pred = best_tok;
        out.push(pred);
    }
    out
}

/// Top `k_top` (index, logit) of each `n_voc`-wide row, unordered (the host fallback of `topk_rows`).
fn host_topk(logits: &[f32], n_voc: usize, k_top: usize) -> Vec<Vec<(usize, f32)>> {
    logits.par_chunks_exact(n_voc).map_init(
        || Vec::with_capacity(n_voc),
        |cands, row| {
            cands.clear();
            cands.extend(row.iter().copied().enumerate());
            cands.select_nth_unstable_by(k_top - 1, |a, b| b.1.total_cmp(&a.1));
            cands[..k_top].to_vec()
        },
    ).collect()
}

impl DfGpu {
    /// Make room in the ring for `nt` rows from absolute position `start` (the committed length: rows below it are
    /// the context, `used` of them still held). Drops whole `DROP_STEP`s from the front, never a row a query at
    /// `start` or later still reads (`window` back).
    fn ensure_rows(&mut self, g: &dyn Backend, start: usize, nt: usize) -> Result<()> {
        if !self.ring {
            ensure!(start + nt <= self.rows, "dflash: draft K/V holds {} positions, {} needed (set STRATA_DFLASH_CTX)", self.rows, start + nt);
            return Ok(());
        }
        let need = start + nt - self.swa_base;
        if need <= self.rows { return Ok(()); }
        let keep = self.sh.window + 2;
        let max_d = (start + 1).saturating_sub(keep).saturating_sub(self.swa_base) / DROP_STEP * DROP_STEP;
        let d = (need - self.rows).div_ceil(DROP_STEP) * DROP_STEP;
        ensure!(d <= max_d, "dflash: windowed K/V has no room for {nt} more rows at {start} (cap {}, window {})", self.rows, self.sh.window);
        let used = (start - self.swa_base).min(self.rows);
        let (kr, vr) = (self.k_row, self.v_row);
        for l in &self.layers {
            // Pieces of `d` rows from the front, so no copy overlaps the rows it reads.
            let mut i = d;
            while i < used {
                let c = d.min(used - i);
                g.dtod(&l.kc, i * kr, &l.kc, (i - d) * kr, c * kr)?;
                g.dtod(&l.vc, i * vr, &l.vc, (i - d) * vr, c * vr)?;
                i += d;
            }
        }
        self.swa_base += d;
        Ok(())
    }

    fn kv_off(&self, li: usize) -> u64 { (4 * li * COMMIT_CH * self.sh.nkv * self.sh.hd) as u64 }

    /// `target_hidden = enc_norm(fc(captured rows c0 .. c0 + nt))`, then every layer's K (QK norm + RoPE at the
    /// absolute positions in `step_abs`) and V into the ring rows `step_row`.
    fn commit_body(&self, g: &dyn Backend, dev: &MuseDevice, c0: usize, nt: usize) -> Result<()> {
        let s = self.sh;
        let (n, kvw) = (s.n, s.nkv * s.hd);
        let parts = self.fc.len();
        let feat = |k: usize| -> Result<u64> {
            Ok(dev.capture_buf(k).context("dflash: no captured target rows on the device")?.addr() + (4 * c0 * n) as u64)
        };
        let fcy = |k: usize| self.fcy.addr() + (4 * k * VERIFY_MAX * n) as u64;
        let (th, hq) = (self.th.addr(), self.hq.addr());
        if nt <= VERIFY_MAX {
            for k in 0..parts { g.quant_xq(feat(k)?, n, n, nt, self.fcq.addr() + (k * self.fcq_stride) as u64)?; }
            g.batch(&mut || {
                for k in 0..parts {
                    g.gemvq(&self.fc[k], feat(k)?, n, self.fcq.addr() + (k * self.fcq_stride) as u64, fcy(k), n, nt)?;
                }
                Ok(())
            })?;
            for k in 1..parts.saturating_sub(1) { g.add(fcy(0), fcy(k), nt * n)?; }
            let res = if parts > 1 { fcy(parts - 1) } else { 0 };
            g.rms_norm_q(fcy(0), n, self.enc_norm.addr(), th, n, n, nt, s.eps, hq, res)?;
            g.batch(&mut || {
                for (li, l) in self.layers.iter().enumerate() {
                    let o = self.kv_off(li);
                    g.gemvq2(&l.wk, &l.wv, th, n, hq, self.kraw.addr() + o, self.v.addr() + o, nt)?;
                }
                Ok(())
            })?;
        } else {
            // A prefill chunk: the int8 GEMM, the fc slices summed in place (act 2).
            let acc = self.fcy.addr();
            for k in 0..parts { g.gemm_dense(&self.fc[k], nt, feat(k)?, n, acc, n, if k == 0 { 0 } else { 2 })?; }
            g.rms_norm_q(acc, n, self.enc_norm.addr(), th, n, n, nt, s.eps, 0, 0)?;
            for (li, l) in self.layers.iter().enumerate() {
                let o = self.kv_off(li);
                g.gemm_dense(&l.wk, nt, th, n, self.kraw.addr() + o, kvw, if li == 0 { 0 } else { SAME_X })?;
                g.gemm_dense(&l.wv, nt, th, n, self.v.addr() + o, kvw, SAME_X)?;
            }
        }
        g.batch(&mut || {
            for (li, l) in self.layers.iter().enumerate() {
                let o = self.kv_off(li);
                g.rms_norm_rope(self.kraw.addr() + o, s.hd, l.k_norm.addr(), self.kn.addr() + o, s.hd, nt * s.nkv, s.eps, s.nkv, s.hd,
                    self.step_abs.addr(), s.rope_base)?;
            }
            Ok(())
        })?;
        g.batch(&mut || {
            for (li, l) in self.layers.iter().enumerate() {
                let o = self.kv_off(li);
                g.kv_store(self.kn.addr() + o, self.v.addr() + o, l.kc.addr(), l.vc.addr(), kvw, nt, self.step_row.addr(), s.hd)?;
            }
            Ok(())
        })
    }

    /// The draft block forward on `b` rows of `x` (anchor + masks), as the host reference `draft_host`: every layer,
    /// then `out_norm` of rows 1.., the target's `lm_head` into `dev.logits_buf()` and the selector projection.
    fn draft_body(&self, g: &dyn Backend, dev: &MuseDevice, b: usize) -> Result<()> {
        let s = self.sh;
        let (n, nh, nkv, hd, n_ff) = (s.n, s.nh, s.nkv, s.hd, s.n_ff);
        let (qw, kvw) = (nh * hd, nkv * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let gq_min = att_gqa_min();
        let (x, h, h2, hq) = (self.x.addr(), self.h.addr(), self.h2.addr(), self.hq.addr());
        let dynw = self.dynw.addr();
        let gemm = self.gemm_from > 0 && b >= self.gemm_from;
        // GEMM path: the int8 GEMM quantizes its own x (SAME_X reuses that copy), so the norms skip `quant_xq`.
        let nq = if gemm { 0 } else { hq };
        let conv_prepare = |cv: &Option<GConv>, inp: u64| -> Result<u64> {
            let Some(cv) = cv else { return Ok(inp) };
            if gemm {
                g.gemm_dense(&cv.proj, b, inp, n, dynw, cv.proj.rows, 0)?;
            } else {
                g.gemvq(&cv.proj, inp, n, hq, dynw, cv.proj.rows, b)?;
            }
            g.dflash2_conv(inp, dynw, cv.base.addr(), h2, n, s.conv_gs, s.conv_k, b, 0)?;
            if !gemm { g.quant_xq(h2, n, n, b, hq)?; }
            Ok(h2)
        };
        let conv_finish = |cv: &Option<GConv>, inp: u64| -> Result<u64> {
            let Some(cv) = cv else { return Ok(inp) };
            g.dflash2_conv(inp, dynw, cv.base.addr(), h2, n, s.conv_gs, s.conv_k, b, 1)?;
            Ok(h2)
        };
        let (kraw, kn, v) = (self.kraw.addr(), self.kn.addr(), self.v.addr());
        let mut res = 0u64;
        for l in &self.layers {
            g.rms_norm_q(x, n, l.attn_norm.addr(), h, n, n, b, s.eps, nq, res)?;
            let q_in = conv_prepare(&l.attn_conv, h)?;
            if gemm {
                g.gemm_dense(&l.wq, b, q_in, n, self.q.addr(), qw, 0)?;
                g.batch(&mut || {
                    g.gemm_dense(&l.wk, b, q_in, n, kraw, kvw, SAME_X)?;
                    g.gemm_dense(&l.wv, b, q_in, n, v, kvw, SAME_X)
                })?;
            } else {
                g.batch(&mut || {
                    g.gemvq(&l.wq, q_in, n, hq, self.q.addr(), qw, b)?;
                    g.gemvq2(&l.wk, &l.wv, q_in, n, hq, kraw, v, b)
                })?;
            }
            // Per-head QK norm + NeoX RoPE at the absolute positions start + t; the block's K/V go to the ring rows
            // after the context (the next commit overwrites them with the accepted tokens).
            g.rms_norm_rope_qk(self.q.addr(), hd, l.q_norm.addr(), self.q.addr(), b * nh, nh,
                kraw, l.k_norm.addr(), kn, b * nkv, nkv, hd, s.eps, hd, self.step_abs.addr(), s.rope_base, 0, 0, 0)?;
            g.kv_store(kn, v, l.kc.addr(), l.vc.addr(), kvw, b, self.step_row.addr(), hd)?;
            // Bidirectional block attention: every query sits at the block's last row, so each sees the whole block
            // and the context window ending there (the host reference's window starts at each query's own position;
            // they differ only in up to b - 1 keys at the far edge of a full 2048-row window).
            let win = if l.swa { s.window } else { 0 };
            g.attn_decode_q(self.q.addr(), l.kc.addr(), l.vc.addr(), 0, self.att.addr(), self.attp.addr(), self.step_att.addr(),
                nh, nkv, hd, scale, gq_min, b, 0, 0, 0, 0, win)?;
            if gemm {
                g.gemm_dense(&l.wo, b, self.att.addr(), qw, self.mix.addr(), n, 0)?;
            } else {
                g.quant_xq(self.att.addr(), qw, qw, b, self.attq.addr())?;
                g.gemvq(&l.wo, self.att.addr(), qw, self.attq.addr(), self.mix.addr(), n, b)?;
            }
            let post = conv_finish(&l.attn_conv, self.mix.addr())?;
            g.rms_norm_q(x, n, l.ffn_norm.addr(), h, n, n, b, s.eps, nq, post)?;
            let m_in = conv_prepare(&l.ffn_conv, h)?;
            if gemm {
                // act 1: ge = silu(ge) * up(m_in), the SwiGLU fused into the second GEMM.
                g.gemm_dense(&l.gate, b, m_in, n, self.ge.addr(), n_ff, 0)?;
                g.gemm_dense(&l.up, b, m_in, n, self.ge.addr(), n_ff, 1 | SAME_X)?;
                g.gemm_dense(&l.down, b, self.ge.addr(), n_ff, self.ye.addr(), n, 0)?;
            } else {
                g.batch(&mut || g.gemvq2(&l.gate, &l.up, m_in, n, hq, self.ge.addr(), self.ue.addr(), b))?;
                let dq = if l.down.ty.float_x() {
                    g.swiglu(self.ge.addr(), self.ue.addr(), b * n_ff)?;
                    0
                } else {
                    g.swiglu_q(self.ge.addr(), self.ue.addr(), n_ff, b, self.ffq.addr())?
                };
                g.gemvq(&l.down, self.ge.addr(), n_ff, dq, self.ye.addr(), n, b)?;
            }
            res = conv_finish(&l.ffn_conv, self.ye.addr())?;
        }
        // Draft rows 1..b: final norm (with the last layer's residual), the target lm_head (raw logits) and the
        // selector's hidden projection, both on the same quantized rows.
        let k = b - 1;
        let row = (4 * n) as u64;
        g.rms_norm_q(x + row, n, self.out_norm.addr(), h, n, n, k, s.eps, hq, if res != 0 { res + row } else { 0 })?;
        if let Some(sh) = &self.sel_hidden {
            g.gemvq(sh, h, n, hq, self.hproj.addr(), sh.rows, k)?;
        }
        let out_w = dev.out_w();
        if gemm && out_w.cols % 64 == 0 {
            g.gemm_dense(out_w, k, h, n, dev.logits_buf().addr(), dev.n_vocab(), 0)
        } else {
            g.gemvq(out_w, h, n, hq, dev.logits_buf().addr(), dev.n_vocab(), k)
        }
    }
}

impl MuseDFlash<'static> {
    /// Open a drafter GGUF and keep its mmap alive inside the drafter.
    pub fn open(path: &Path, dev: Option<&dyn Backend>) -> Result<Self> {
        let t_open = std::time::Instant::now();
        let g = Box::new(Gguf::open(path)?);
        if std::env::var_os("STRATA_MUSE_DEBUG").is_some() { eprintln!("muse dbg: dflash Gguf::open {:.0} ms", t_open.elapsed().as_secs_f64()*1e3); }
        // SAFETY: `_gguf` owns the box and is declared last; the matrices only borrow its mmap while it lives.
        let gref: &'static Gguf = unsafe { &*(&*g as *const Gguf) };
        let t_load = std::time::Instant::now();
        let mut df = Self::load(gref, dev)?;
        if std::env::var_os("STRATA_MUSE_DEBUG").is_some() {
            eprintln!("muse dbg: dflash load+upload {:.0} ms ({})", t_load.elapsed().as_secs_f64()*1e3,
                if df.gpu.is_some() { "device drafter" } else { "host drafter" });
        }
        df._gguf = Some(g);
        Ok(df)
    }
}

impl<'a> MuseDFlash<'a> {
    pub fn load(g: &'a Gguf, dev: Option<&dyn Backend>) -> Result<Self> {
        let u = |k: &str, def: usize| -> usize { g.get(k).ok().and_then(|v| v.as_u64()).map_or(def, |v| v as usize) };
        let f = |k: &str, def: f32| -> f32 { g.get(k).ok().and_then(|v| v.as_f32()).unwrap_or(def) };

        let n_layer = u("dflash.block_count", 5);
        let n_embd = u("dflash.embedding_length", 2560);
        let n_head = u("dflash.attention.head_count", 20);
        let n_head_kv = u("dflash.attention.head_count_kv", 5);
        let head_dim = u("dflash.attention.key_length", 128);
        let eps = f("dflash.attention.layer_norm_rms_epsilon", 1e-5);
        let rope_base = f("dflash.rope.freq_base", 10_000_000.0);
        let block_size = u("dflash.block_size", 8);
        let conv_k = u("dflash.conv_kernel_size", 0);
        let conv_gs = u("dflash.conv_group_size", 16);
        let swa_window = u("dflash.attention.sliding_window", 0);
        let swa: Vec<bool> = if swa_window == 0 {
            vec![false; n_layer]
        } else {
            g.get("dflash.attention.sliding_window_pattern").ok()
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x != 0).collect())
                .filter(|v: &Vec<bool>| v.len() == n_layer)
                .unwrap_or_else(|| vec![true; n_layer])
        };
        let mask_token_id = u("tokenizer.ggml.mask_token_id", u("dflash.mask_token_id", 259_839)) as u32;
        ensure!(n_embd > 0 && n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0 && head_dim > 0,
            "bad DFlash attention shape: hidden {n_embd}, heads {n_head}/{n_head_kv}, head_dim {head_dim}");
        if conv_k > 0 {
            ensure!(conv_gs > 0 && n_embd % conv_gs == 0,
                "bad DFlash conv group: size {conv_gs}, hidden {n_embd}");
        }

        // `dflash.target_layers` in GGUF stores 1-indexed hidden-state IDs (e.g. [2, 7, 12, 17, 22]),
        // corresponding to 0-indexed Raon layer outputs [1, 6, 11, 16, 21].
        let target_layers: Vec<usize> = g.get("dflash.target_layers")
            .ok()
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|id| (id as usize).saturating_sub(1)).collect())
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![1, 6, 11, 16, 21]);

        // The device drafter owns its own weight copies; the host views below are then mmap views only. A forced
        // host drafter keeps the old split (host math, device matvecs through `mv_rows`).
        let on_dev = dev.filter(|_| !host_forced());
        let dw_dev = if on_dev.is_some() { None } else { dev };
        let hm = |name: &str| Dw::load(g, name, dw_dev);
        let fc = hm("fc.weight")?;
        let enc_norm = vec_f32(g, "enc.output_norm.weight")?;
        let out_norm = vec_f32(g, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let attn_conv = if conv_k > 0 && g.tensors.contains_key(&format!("blk.{il}.attn_conv_base")) {
                Some(DfConv {
                    base: vec_f32(g, &format!("blk.{il}.attn_conv_base"))?,
                    proj: hm(&format!("blk.{il}.attn_conv_proj.weight"))?,
                })
            } else {
                None
            };
            let ffn_conv = if conv_k > 0 && g.tensors.contains_key(&format!("blk.{il}.ffn_conv_base")) {
                Some(DfConv {
                    base: vec_f32(g, &format!("blk.{il}.ffn_conv_base"))?,
                    proj: hm(&format!("blk.{il}.ffn_conv_proj.weight"))?,
                })
            } else {
                None
            };
            layers.push(DfLayer {
                attn_norm: vec_f32(g, &format!("blk.{il}.attn_norm.weight"))?,
                attn_conv,
                wq: hm(&format!("blk.{il}.attn_q.weight"))?,
                wk: hm(&format!("blk.{il}.attn_k.weight"))?,
                wv: hm(&format!("blk.{il}.attn_v.weight"))?,
                q_norm: vec_f32(g, &format!("blk.{il}.attn_q_norm.weight"))?,
                k_norm: vec_f32(g, &format!("blk.{il}.attn_k_norm.weight"))?,
                wo: hm(&format!("blk.{il}.attn_output.weight"))?,
                ffn_norm: vec_f32(g, &format!("blk.{il}.ffn_norm.weight"))?,
                ffn_conv,
                gate: hm(&format!("blk.{il}.ffn_gate.weight"))?,
                up: hm(&format!("blk.{il}.ffn_up.weight"))?,
                down: hm(&format!("blk.{il}.ffn_down.weight"))?,
            });
        }

        let selector_rank = u("dflash.selector_rank", 0);
        let selector_top_k = u("dflash.selector_top_k", 16);
        let selector = if selector_rank > 0 && g.tensors.contains_key("selector_hidden.weight") {
            Some(Selector {
                hidden: hm("selector_hidden.weight").context("selector_hidden.weight")?,
                // Read a row at a time on the host: never uploaded.
                pred: Dw::load(g, "selector_predecessor.weight", None).context("selector_predecessor.weight")?,
                succ: Dw::load(g, "selector_successor.weight", None).context("selector_successor.weight")?,
                rank: selector_rank,
                top_k: selector_top_k,
            })
        } else {
            None
        };

        let mut df = Self {
            block_size,
            mask_token_id,
            target_layers,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            eps,
            rope_base,
            conv_k,
            conv_gs,
            swa_window,
            swa,
            fc,
            enc_norm,
            out_norm,
            k_cache: vec![Vec::new(); n_layer],
            v_cache: vec![Vec::new(); n_layer],
            layers,
            selector,
            ctx_base: vec![0; n_layer],
            ctx_len: 0,
            gpu: None,
            broken: false,
            mask_emb: Vec::new(),
            _gguf: None,
        };
        if let Some(b) = on_dev {
            df.gpu = Some(df.load_gpu(g, b).context("dflash: device drafter")?);
        }
        Ok(df)
    }

    /// Upload the drafter (all but the host-only selector codebooks) and allocate its K/V ring and scratch.
    fn load_gpu(&self, g: &Gguf, b: &dyn Backend) -> Result<DfGpu> {
        let (n, nh, nkv, hd) = (self.n_embd, self.n_head, self.n_head_kv, self.head_dim);
        let (qw, kvw) = (nh * hd, nkv * hd);
        let parts = self.target_layers.len();
        ensure!(self.fc.m.cols == parts * n, "dflash: fc.weight has {} columns for {parts} captured layers of {n}", self.fc.m.cols);
        ensure!(self.block_size <= VERIFY_MAX + 1, "dflash: block size {} is over the device drafter's {}", self.block_size, VERIFY_MAX + 1);
        let target_q = requant_target();
        let mut rq_stats = (0usize, 0usize);
        let t_rq = std::time::Instant::now();
        let m_exact = |name: &str| upload_mat(g, name, b);
        let v = |name: &str| upload_vec(g, name, b);
        let conv = |il: usize, part: &str, has: bool| -> Result<Option<GConv>> {
            if !has { return Ok(None) }
            Ok(Some(GConv { proj: m_exact(&format!("blk.{il}.{part}_conv_proj.weight"))?, base: v(&format!("blk.{il}.{part}_conv_base"))? }))
        };
        // Windowed ring: the window, a commit chunk, a draft block and the DROP_STEP rounding of a compaction.
        let ring = self.swa_window > 0 && self.swa.iter().all(|&s| s);
        let rows = if ring {
            (self.swa_window + COMMIT_CH + VERIFY_MAX + 2 * DROP_STEP).div_ceil(DROP_STEP) * DROP_STEP
        } else {
            std::env::var("STRATA_DFLASH_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32768).div_ceil(DROP_STEP) * DROP_STEP
        };
        let kb = b.kv_words(rows * kvw, hd);
        let vb = b.kv_words_v(rows * kvw, hd);
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut n_ff = 0;
        let mut dyn_rows = 1;
        for (il, dl) in self.layers.iter().enumerate() {
            let gl = GLayer {
                attn_norm: v(&format!("blk.{il}.attn_norm.weight"))?,
                q_norm: v(&format!("blk.{il}.attn_q_norm.weight"))?,
                k_norm: v(&format!("blk.{il}.attn_k_norm.weight"))?,
                ffn_norm: v(&format!("blk.{il}.ffn_norm.weight"))?,
                attn_conv: conv(il, "attn", dl.attn_conv.is_some())?,
                ffn_conv: conv(il, "ffn", dl.ffn_conv.is_some())?,
                wq: upload_dflash_mat(g, &format!("blk.{il}.attn_q.weight"), b, target_q, &mut rq_stats)?,
                wk: upload_dflash_mat(g, &format!("blk.{il}.attn_k.weight"), b, target_q, &mut rq_stats)?,
                wv: upload_dflash_mat(g, &format!("blk.{il}.attn_v.weight"), b, target_q, &mut rq_stats)?,
                wo: upload_dflash_mat(g, &format!("blk.{il}.attn_output.weight"), b, target_q, &mut rq_stats)?,
                gate: upload_dflash_mat(g, &format!("blk.{il}.ffn_gate.weight"), b, target_q, &mut rq_stats)?,
                up: upload_dflash_mat(g, &format!("blk.{il}.ffn_up.weight"), b, target_q, &mut rq_stats)?,
                down: upload_dflash_mat(g, &format!("blk.{il}.ffn_down.weight"), b, target_q, &mut rq_stats)?,
                kc: b.zeros::<u16>(kb)?,
                vc: b.zeros::<u16>(vb)?,
                swa: self.swa.get(il).copied().unwrap_or(false),
            };
            ensure!(gl.wq.rows == qw && gl.wk.rows == kvw && gl.wv.rows == kvw && gl.wo.rows == n && gl.wo.cols == qw,
                "dflash: layer {il} attention shapes do not match {nh}/{nkv} heads of {hd}");
            ensure!(gl.up.rows == gl.gate.rows && gl.down.cols == gl.gate.rows && gl.down.rows == n, "dflash: layer {il} FFN shapes disagree");
            n_ff = n_ff.max(gl.gate.rows);
            for c in [&gl.attn_conv, &gl.ffn_conv].into_iter().flatten() {
                ensure!(c.proj.rows == 2 * self.conv_k * (n / self.conv_gs), "dflash: layer {il} conv projection has {} rows", c.proj.rows);
                dyn_rows = dyn_rows.max(c.proj.rows);
            }
            layers.push(gl);
        }
        let sel_hidden = match &self.selector {
            Some(_) => Some(m_exact("selector_hidden.weight")?),
            None => None,
        };
        let fc_slices = upload_col_slices(g, "fc.weight", parts, b, target_q, &mut rq_stats)?;
        if let Some(tty) = target_q && rq_stats.1 < rq_stats.0 {
            let (orig_mb, new_mb) = (rq_stats.0 as f64 / (1024.0 * 1024.0), rq_stats.1 as f64 / (1024.0 * 1024.0));
            crate::say!("dflash: requantized weights to {} ({new_mb:.0} MiB vs {orig_mb:.0} MiB, saved {:.0} MiB in {:.2} s)", tty.name(), orig_mb - new_mb, t_rq.elapsed().as_secs_f64());
        }
        let rank = self.selector.as_ref().map_or(1, |s| s.rank);
        let vm = VERIFY_MAX;
        let nl = self.layers.len();
        let xq_bytes = |rows: usize, cols: usize| (rows * cols * 9 / 8).next_multiple_of(256) + 256;
        let fcq_stride = xq_bytes(vm, n);
        let f = |len: usize| b.zeros::<f32>(len.max(1));
        let sh = DfShape { n, nh, nkv, hd, n_ff, eps: self.eps, rope_base: self.rope_base, conv_gs: self.conv_gs, conv_k: self.conv_k, window: self.swa_window };
        // The GEMM path needs every projection's columns in 64s.
        let gemm_ok = layers.iter().all(|l| {
            [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down].iter().all(|w| w.cols % 64 == 0)
                && [&l.attn_conv, &l.ffn_conv].into_iter().flatten().all(|c| c.proj.cols % 64 == 0)
        });
        let gemm_from = if gemm_ok { std::env::var("STRATA_DFLASH_GEMM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) } else { 0 };
        Ok(DfGpu {
            sh,
            fc: fc_slices,
            enc_norm: v("enc.output_norm.weight")?,
            out_norm: v("output_norm.weight")?,
            layers,
            sel_hidden,
            rows,
            k_row: kb / rows * 2,
            v_row: vb / rows * 2,
            ring,
            swa_base: 0,
            x: f(vm * n)?,
            h: f(vm * n)?,
            h2: f(vm * n)?,
            mix: f(vm * n)?,
            ye: f(vm * n)?,
            dynw: f(vm * dyn_rows)?,
            q: f(vm * qw)?,
            att: f(vm * qw)?,
            attp: f(vm * nh * ATT_SPLITS * (hd + 2))?,
            ge: f(vm * n_ff)?,
            ue: f(vm * n_ff)?,
            hproj: f(vm * rank)?,
            amax: b.zeros::<i32>(vm)?,
            kraw: f(nl * COMMIT_CH * kvw)?,
            kn: f(nl * COMMIT_CH * kvw)?,
            v: f(nl * COMMIT_CH * kvw)?,
            fcy: f((parts * vm).max(COMMIT_CH) * n)?,
            th: f(COMMIT_CH * n)?,
            hq: b.zeros::<u8>(xq_bytes(vm, n))?,
            fcq: b.zeros::<u8>(parts * fcq_stride)?,
            fcq_stride,
            attq: b.zeros::<u8>(xq_bytes(vm, qw))?,
            ffq: b.zeros::<u8>(xq_bytes(vm, n_ff))?,
            step_abs: b.zeros::<i32>(2 * vm)?,
            step_row: b.zeros::<i32>(2 * vm)?,
            step_att: b.zeros::<i32>(2 * vm)?,
            // Vulkan graphs are on by default (STRATA_DFLASH_GRAPH=0 turns them off): the 5-layer draft block and
            // the commit replay from one recorded command buffer, cutting the per-step submit overhead.
            graph: std::env::var_os("STRATA_DFLASH_GRAPH").is_none_or(|v| !v.is_empty() && v != "0"),
            gemm_from,
        })
    }

    /// Whether the drafter runs on the device.
    pub fn is_gpu(&self) -> bool { self.gpu.is_some() }

    /// Positions older than this many tokens before the current position are never read by the drafter: the
    /// sliding window when every layer is windowed (the ring case), 0 otherwise. The target's prefill then skips
    /// capturing and committing hidden rows outside it.
    pub fn capture_window(&self) -> usize {
        if self.swa_window > 0 && self.swa.iter().all(|&s| s) { self.swa_window } else { 0 }
    }

    pub fn reset(&mut self) {
        for k in &mut self.k_cache { k.clear(); }
        for v in &mut self.v_cache { v.clear(); }
        self.ctx_base.fill(0);
        self.ctx_len = 0;
        if let Some(gp) = self.gpu.as_mut() { gp.swa_base = 0; }
    }

    pub fn checkpoint(&self, dev: Option<&MuseDevice>) -> Result<DFlashCheckpoint> {
        let mut gpu_k = Vec::new();
        let mut gpu_v = Vec::new();
        let mut gpu_swa_base = 0usize;
        let mut gpu_ring = false;
        if let (Some(gp), Some(d)) = (self.gpu.as_ref(), dev) {
            gpu_ring = gp.ring;
            gpu_swa_base = gp.swa_base;
            if gp.ring {
                let g = d.backend();
                let used = self.ctx_len.saturating_sub(gp.swa_base).min(gp.rows);
                for l in &gp.layers {
                    let mut kb = vec![0u8; used * gp.k_row];
                    let mut vb = vec![0u8; used * gp.v_row];
                    if !kb.is_empty() { g.dtoh(&l.kc, 0, &mut kb)?; }
                    if !vb.is_empty() { g.dtoh(&l.vc, 0, &mut vb)?; }
                    gpu_k.push(kb);
                    gpu_v.push(vb);
                }
            }
        }
        let host = self.gpu.is_none();
        Ok(DFlashCheckpoint {
            ctx_len: self.ctx_len,
            ctx_base: if host { self.ctx_base.clone() } else { Vec::new() },
            k_cache: if host { self.k_cache.clone() } else { Vec::new() },
            v_cache: if host { self.v_cache.clone() } else { Vec::new() },
            gpu_ring,
            gpu_swa_base,
            gpu_k,
            gpu_v,
        })
    }

    pub fn restore(&mut self, ck: &DFlashCheckpoint, dev: Option<&MuseDevice>) -> Result<()> {
        if let (Some(gp), Some(d)) = (self.gpu.as_mut(), dev) {
            if gp.ring && ck.gpu_ring {
                let g = d.backend();
                ensure!(ck.gpu_k.len() == gp.layers.len(), "dflash: checkpoint layer count mismatch");
                for (i, l) in gp.layers.iter().enumerate() {
                    if !ck.gpu_k[i].is_empty() { g.htod(&ck.gpu_k[i], &l.kc, 0)?; }
                    if !ck.gpu_v[i].is_empty() { g.htod(&ck.gpu_v[i], &l.vc, 0)?; }
                }
            }
            gp.swa_base = ck.gpu_swa_base;
        } else {
            self.ctx_base = ck.ctx_base.clone();
            self.k_cache = ck.k_cache.clone();
            self.v_cache = ck.v_cache.clone();
        }
        self.ctx_len = ck.ctx_len;
        Ok(())
    }

    /// Project newly accepted target hidden features into each drafter layer's K/V context cache. The device drafter
    /// takes the rows the target's forward left on the device (`feats` is then empty) and queues the work without
    /// waiting for it.
    pub fn commit_ctx(&mut self, feats: &[Vec<f32>], dev: Option<&MuseDevice>) {
        if self.gpu.is_some() {
            let Some(d) = dev.filter(|d| d.capture_on_gpu()) else { return };
            let (skip, rows) = d.take_capture();
            if self.broken || (skip == 0 && rows == 0) { return; }
            match self.commit_gpu(d, skip, rows) {
                Ok(()) => if std::env::var_os("STRATA_MUSE_DEBUG").is_some() {
                    // Debug timings: let the commit's GPU time land in commit_ctx, not in the next draft.
                    let _ = d.backend().sync();
                },
                Err(e) => { crate::say!("dflash: device commit failed ({e:#}); drafting stops"); self.broken = true; }
            }
            return;
        }
        const CHUNK: usize = 256;
        for chunk in feats.chunks(CHUNK) { self.commit_ctx_chunk(chunk, dev); }
    }

    fn commit_gpu(&mut self, dev: &MuseDevice, skip: usize, rows: usize) -> Result<()> {
        let g = dev.backend();
        let gp = self.gpu.as_mut().unwrap();
        // Rows nobody committed in time (no drafter ran): their positions stay unfilled.
        self.ctx_len += skip;
        let mut c0 = 0;
        while c0 < rows {
            let nt = (rows - c0).min(COMMIT_CH);
            gp.ensure_rows(g, self.ctx_len, nt)?;
            g.put(&[self.ctx_len as i32, 0], &gp.step_abs, 0)?;
            g.put(&[(self.ctx_len - gp.swa_base) as i32, 0], &gp.step_row, 0)?;
            let gpr: &DfGpu = gp;
            if gpr.graph && c0 == 0 && nt <= VERIFY_MAX {
                g.graph(KEY_COMMIT | nt as u64, &mut || gpr.commit_body(g, dev, 0, nt))?;
            } else {
                gpr.commit_body(g, dev, c0, nt)?;
            }
            self.ctx_len += nt;
            c0 += nt;
        }
        Ok(())
    }

    fn commit_ctx_chunk(&mut self, feats: &[Vec<f32>], dev: Option<&MuseDevice>) {
        if feats.is_empty() { return; }
        let nt = feats.len();
        let frefs: Vec<&[f32]> = feats.iter().map(Vec::as_slice).collect();
        let fc_out = self.fc.mv(dev, &frefs);
        let mut h = vec![0.0f32; nt * self.n_embd];
        for t in 0..nt {
            rms_norm_w(
                &fc_out[t * self.n_embd..(t + 1) * self.n_embd],
                &self.enc_norm,
                self.eps,
                &mut h[t * self.n_embd..(t + 1) * self.n_embd],
            );
        }
        let hrefs: Vec<&[f32]> = h.chunks_exact(self.n_embd).collect();
        let kv_dim = self.n_head_kv * self.head_dim;
        let hd = self.head_dim;
        for (il, dl) in self.layers.iter().enumerate() {
            let mut ks = dl.wk.mv(dev, &hrefs);
            let vs = dl.wv.mv(dev, &hrefs);
            let mut kn = vec![0.0f32; hd];
            for t in 0..nt {
                let row = &mut ks[t * kv_dim..(t + 1) * kv_dim];
                for kh in 0..self.n_head_kv {
                    let s = &mut row[kh * hd..(kh + 1) * hd];
                    rms_norm_w(s, &dl.k_norm, self.eps, &mut kn);
                    s.copy_from_slice(&kn);
                }
                rope_neox_inplace(row, self.n_head_kv, hd, self.ctx_len + t, self.rope_base);
            }
            self.k_cache[il].extend_from_slice(&ks);
            self.v_cache[il].extend_from_slice(&vs);
        }
        self.ctx_len += nt;
        if self.swa_window > 0 {
            for il in 0..self.layers.len() {
                if !self.swa.get(il).copied().unwrap_or(false) { continue; }
                let rows = self.ctx_len - self.ctx_base[il];
                if rows > self.swa_window + 256 {
                    let drop = rows - self.swa_window;
                    let cut = drop * kv_dim;
                    for cache in [&mut self.k_cache[il], &mut self.v_cache[il]] {
                        let len = cache.len();
                        cache.copy_within(cut..len, 0);
                        cache.truncate(len - cut);
                    }
                    self.ctx_base[il] += drop;
                }
            }
        }
    }

    /// Draft `k_eff` (`<= block_size - 1`) speculative tokens following `anchor`.
    pub fn draft_block(&mut self, anchor: u32, target: &MuseModel, k_eff: usize) -> Vec<u32> {
        let k_eff = k_eff.min(self.block_size.saturating_sub(1));
        if k_eff == 0 { return Vec::new(); }
        if self.gpu.is_none() { return self.draft_host(anchor, target, k_eff); }
        if self.broken { return Vec::new(); }
        let Some(dev) = target.device() else { return Vec::new() };
        match self.draft_gpu(anchor, target, dev, k_eff) {
            Ok(v) => v,
            Err(e) => {
                crate::say!("dflash: device draft failed ({e:#}); drafting stops");
                self.broken = true;
                Vec::new()
            }
        }
    }

    fn draft_gpu(&mut self, anchor: u32, target: &MuseModel, dev: &MuseDevice, k_eff: usize) -> Result<Vec<u32>> {
        let g = dev.backend();
        let ne = self.n_embd;
        let b_len = k_eff + 1;
        let start = self.ctx_len;
        if self.mask_emb.len() != ne {
            self.mask_emb = vec![0.0f32; ne];
            target.embed_tok(self.mask_token_id, &mut self.mask_emb);
        }
        // Input block embeddings: [anchor, mask, mask, ...] (raw, as the host reference).
        let mut x = vec![0.0f32; b_len * ne];
        target.embed_tok(anchor, &mut x[..ne]);
        for t in 1..b_len { x[t * ne..(t + 1) * ne].copy_from_slice(&self.mask_emb); }

        let gp = self.gpu.as_mut().unwrap();
        gp.ensure_rows(g, start, b_len)?;
        let row0 = start - gp.swa_base;
        let last = (row0 + b_len - 1) as i32;
        let att_steps: Vec<i32> = (0..b_len).flat_map(|_| [last, 0]).collect();
        g.put(&x, &gp.x, 0)?;
        g.put(&[start as i32, 0], &gp.step_abs, 0)?;
        g.put(&[row0 as i32, 0], &gp.step_row, 0)?;
        g.put(&att_steps, &gp.step_att, 0)?;
        let gpr: &DfGpu = gp;
        if gpr.graph {
            g.graph(KEY_DRAFT | b_len as u64, &mut || gpr.draft_body(g, dev, b_len))?;
        } else {
            gpr.draft_body(g, dev, b_len)?;
        }

        let n_voc = dev.n_vocab();
        let logits = dev.logits_buf();
        if let Some(sel) = &self.selector {
            let k_top = sel.top_k.min(n_voc).max(1);
            // 1 KB of candidates instead of k_eff x vocab floats.
            let topk = g.topk_rows(logits.addr(), n_voc, k_eff, k_top)?
                .filter(|t| t.len() == k_eff * k_top && t.iter().all(|&(i, _)| (i as usize) < n_voc));
            let h_proj = g.get::<f32>(&gpr.hproj, 0, k_eff * sel.rank)?;
            let cands: Vec<Vec<(usize, f32)>> = match topk {
                Some(t) => t.chunks_exact(k_top).map(|r| r.iter().map(|&(i, v)| (i as usize, v)).collect()).collect(),
                None => host_topk(&g.get::<f32>(logits, 0, k_eff * n_voc)?, n_voc, k_top),
            };
            Ok(select_path(sel, anchor, &cands, &h_proj))
        } else {
            g.argmax_rows(logits.addr(), n_voc, k_eff, gpr.amax.addr())?;
            Ok(g.get::<i32>(&gpr.amax, 0, k_eff)?.into_iter().map(|t| t as u32).collect())
        }
    }

    /// The host reference drafter (no device forward, or `STRATA_DFLASH_HOST=1`).
    fn draft_host(&mut self, anchor: u32, target: &MuseModel, k_eff: usize) -> Vec<u32> {
        let dev = target.device();
        let b_len = k_eff + 1;
        let (ne, nh, nkv, hd, eps) = (self.n_embd, self.n_head, self.n_head_kv, self.head_dim, self.eps);
        let kv_dim = nkv * hd;
        let gqa = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let start = self.ctx_len;

        // Input block embeddings: [anchor, mask, mask, ...]
        let mut x = vec![0.0f32; b_len * ne];
        target.embed_tok(anchor, &mut x[..ne]);
        let mut mask_emb = vec![0.0f32; ne];
        target.embed_tok(self.mask_token_id, &mut mask_emb);
        for t in 1..b_len {
            x[t * ne..(t + 1) * ne].copy_from_slice(&mask_emb);
        }

        let mut h = vec![0.0f32; b_len * ne];
        for (il, dl) in self.layers.iter().enumerate() {
            // 1. Attention norm + optional DFlash2 conv prepare
            for t in 0..b_len {
                rms_norm_w(&x[t * ne..(t + 1) * ne], &dl.attn_norm, eps, &mut h[t * ne..(t + 1) * ne]);
            }
            let (q_in, attn_dyn) = if let Some(cv) = &dl.attn_conv {
                let hrefs: Vec<&[f32]> = h.chunks_exact(ne).collect();
                let dyn_w = cv.proj.mv(dev, &hrefs);
                let pre = dflash2_conv(&h, &dyn_w, &cv.base, ne, self.conv_gs, self.conv_k, b_len, 0);
                (pre, Some(dyn_w))
            } else {
                (h.clone(), None)
            };

            let qrefs: Vec<&[f32]> = q_in.chunks_exact(ne).collect();
            let mut qs = dl.wq.mv(dev, &qrefs);
            let mut ks_blk = dl.wk.mv(dev, &qrefs);
            let vs_blk = dl.wv.mv(dev, &qrefs);

            let mut tmp = vec![0.0f32; hd];
            for t in 0..b_len {
                let qrow = &mut qs[t * nh * hd..(t + 1) * nh * hd];
                for qh in 0..nh {
                    let s = &mut qrow[qh * hd..(qh + 1) * hd];
                    rms_norm_w(s, &dl.q_norm, eps, &mut tmp);
                    s.copy_from_slice(&tmp);
                }
                rope_neox_inplace(qrow, nh, hd, start + t, self.rope_base);

                let krow = &mut ks_blk[t * kv_dim..(t + 1) * kv_dim];
                for kh in 0..nkv {
                    let s = &mut krow[kh * hd..(kh + 1) * hd];
                    rms_norm_w(s, &dl.k_norm, eps, &mut tmp);
                    s.copy_from_slice(&tmp);
                }
                rope_neox_inplace(krow, nkv, hd, start + t, self.rope_base);
            }

            // Bidirectional block attention over the cached context + the noise block. llama.cpp
            // masks SWA keys by `key_pos - query_pos >= n_swa` (non-causal), so the context lower
            // bound depends on the query position `start + t`.
            let swa = self.swa.get(il).copied().unwrap_or(false);
            let k_ctx = &self.k_cache[il];
            let v_ctx = &self.v_cache[il];
            let base = self.ctx_base[il];
            let mut att = vec![0.0f32; b_len * nh * hd];
            att.par_chunks_mut(hd).enumerate().for_each(|(idx, oh)| {
                let (t, qh) = (idx / nh, idx % nh);
                let kh = qh / gqa;
                let qv = &qs[(t * nh + qh) * hd..(t * nh + qh + 1) * hd];
                let lo = if swa {
                    (start + t + 1).saturating_sub(self.swa_window.max(1)).max(base)
                } else {
                    base
                };
                let n_ctx = start.saturating_sub(lo);
                let mut scores = Vec::with_capacity(n_ctx + b_len);
                let mut mx = f32::NEG_INFINITY;
                for i in 0..n_ctx {
                    let p = lo - base + i;
                    let kv = &k_ctx[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    let s = dot(qv, kv) * scale;
                    if s > mx { mx = s; }
                    scores.push(s);
                }
                for p in 0..b_len {
                    let kv = &ks_blk[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    let s = dot(qv, kv) * scale;
                    if s > mx { mx = s; }
                    scores.push(s);
                }
                let mut sum = 0.0f32;
                for s in &mut scores { *s = (*s - mx).exp(); sum += *s; }
                let inv = 1.0 / sum;
                for (i, &s) in scores[..n_ctx].iter().enumerate() {
                    let w = s * inv;
                    let p = lo - base + i;
                    let vv = &v_ctx[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    for j in 0..hd { oh[j] += w * vv[j]; }
                }
                for (p, &s) in scores[n_ctx..].iter().enumerate() {
                    let w = s * inv;
                    let vv = &vs_blk[p * kv_dim + kh * hd..p * kv_dim + (kh + 1) * hd];
                    for j in 0..hd { oh[j] += w * vv[j]; }
                }
            });

            let arefs: Vec<&[f32]> = att.chunks_exact(nh * hd).collect();
            let mut o = dl.wo.mv(dev, &arefs);
            if let (Some(cv), Some(dyn_w)) = (&dl.attn_conv, &attn_dyn) {
                o = dflash2_conv(&o, dyn_w, &cv.base, ne, self.conv_gs, self.conv_k, b_len, 1);
            }
            for (xv, &ov) in x.iter_mut().zip(&o) { *xv += ov; }

            // 2. FFN norm + optional DFlash2 conv prepare + SwiGLU + conv finish
            for t in 0..b_len {
                rms_norm_w(&x[t * ne..(t + 1) * ne], &dl.ffn_norm, eps, &mut h[t * ne..(t + 1) * ne]);
            }
            let (m_in, ffn_dyn) = if let Some(cv) = &dl.ffn_conv {
                let hrefs: Vec<&[f32]> = h.chunks_exact(ne).collect();
                let dyn_w = cv.proj.mv(dev, &hrefs);
                let pre = dflash2_conv(&h, &dyn_w, &cv.base, ne, self.conv_gs, self.conv_k, b_len, 0);
                (pre, Some(dyn_w))
            } else {
                (h.clone(), None)
            };
            let mrefs: Vec<&[f32]> = m_in.chunks_exact(ne).collect();
            let mut gy = dl.gate.mv(dev, &mrefs);
            let uy = dl.up.mv(dev, &mrefs);
            for (g, u) in gy.iter_mut().zip(&uy) { *g = silu(*g) * *u; }
            let nf = dl.gate.m.rows;
            let grefs: Vec<&[f32]> = gy.chunks_exact(nf).collect();
            let mut fo = dl.down.mv(dev, &grefs);
            if let (Some(cv), Some(dyn_w)) = (&dl.ffn_conv, &ffn_dyn) {
                fo = dflash2_conv(&fo, dyn_w, &cv.base, ne, self.conv_gs, self.conv_k, b_len, 1);
            }
            for (xv, &ov) in x.iter_mut().zip(&fo) { *xv += ov; }
        }

        // 3. Final norm + shared target lm_head on draft positions [1..b_len]
        let mut h_draft = vec![0.0f32; k_eff * ne];
        for i in 0..k_eff {
            rms_norm_w(&x[(i + 1) * ne..(i + 2) * ne], &self.out_norm, eps, &mut h_draft[i * ne..(i + 1) * ne]);
        }
        let drefs: Vec<&[f32]> = h_draft.chunks_exact(ne).collect();
        let logits = target.lm_head_rows(&drefs);
        let n_voc = logits.len() / k_eff;

        if let Some(sel) = &self.selector {
            let h_proj = sel.hidden.mv(dev, &drefs);
            let k_top = sel.top_k.min(n_voc).max(1);
            // The selector depends on the preceding token, but the vocabulary scans do not.
            let candidates = host_topk(&logits, n_voc, k_top);
            select_path(sel, anchor, &candidates, &h_proj)
        } else {
            (0..k_eff)
                .map(|i| {
                    let row = &logits[i * n_voc..(i + 1) * n_voc];
                    crate::ops::argmax(row) as u32
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_rope_matches_per_head_rotation() {
        let (nh, hd, base) = (4, 128, 500_000f32);
        for pos in [0, 2047, 8192, 1_048_575] {
            let mut x: Vec<_> = (0..nh * hd).map(|i| (i as f32 - 200.0) / 53.0).collect();
            let mut expected = x.clone();
            for head in expected.chunks_exact_mut(hd) {
                for i in 0..hd / 2 {
                    let freq = base.powf(-2.0 * i as f32 / hd as f32);
                    let (s, c) = (pos as f32 * freq).sin_cos();
                    let (a, b) = (head[i], head[i + hd / 2]);
                    head[i] = a * c - b * s;
                    head[i + hd / 2] = a * s + b * c;
                }
            }
            rope_neox_inplace(&mut x, nh, hd, pos, base);
            assert_eq!(x, expected);
        }
    }

    #[test]
    fn grouped_conv_matches_scalar_prepare_and_finish() {
        let (h, gs, k, nt) = (12, 4, 3, 5);
        let seq = |n| (0..n).map(|i| (i as f32 - 32.0) / 16.0).collect::<Vec<_>>();
        let x = seq(nt * h);
        let base = seq(2 * k * h);
        let dyn_w = seq(nt * 2 * k * (h / gs));
        for part in 0..2 {
            let y = dflash2_conv(&x, &dyn_w, &base, h, gs, k, nt, part);
            for t in 0..nt {
                for i in 0..h {
                    let mut sum = 0.0;
                    for off in 0..k.min(t + 1) {
                        let d = dyn_w[((t * 2 + part) * k + off) * (h / gs) + i / gs];
                        sum += (base[(part * k + off) * h + i] + d) * x[(t - off) * h + i];
                    }
                    assert_eq!(y[t * h + i], sum);
                }
            }
        }
    }

    #[test]
    fn host_topk_keeps_the_largest() {
        let row: Vec<f32> = (0..64).map(|i| ((i * 37) % 64) as f32).collect();
        let mut got = host_topk(&row, 64, 4).remove(0);
        got.sort_by(|a, b| b.1.total_cmp(&a.1));
        assert_eq!(got.iter().map(|c| c.1).collect::<Vec<_>>(), vec![63.0, 62.0, 61.0, 60.0]);
    }
}
