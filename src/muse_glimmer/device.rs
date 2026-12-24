//! Device (Vulkan/CUDA) forward for Muse Glimmer 1.5: a dense 30B transformer whose whole weight set fits in 12 GB
//! because the BF16 token embedding stays in host RAM.
//!
//! The host keeps one job only: the embedding lookup + its weightless RMS norm (`MuseModel::forward_seq`), the logit
//! scale/tanh softcap and the greedy acceptance test. Every layer runs as the op sequence of `forward::MuseModel`,
//! mapped onto the backend's kernels:
//!
//! ```text
//! rms_norm(attn_norm) -> q, k, v, gate projections -> per-head rms_norm(q_norm/k_norm)
//!   -> NORM rope (sliding-window layers only) -> kv_store -> attention (window = sliding_window)
//!   -> att * sigmoid(gate) -> attn_output -> rms_norm(post_attention_norm) -> residual
//!   -> rms_norm(ffn_norm) -> gate/up -> swiglu -> down -> rms_norm(post_ffw_norm) -> residual
//! ```
//!
//! Sliding-window layers only need the last `window` positions, so their K/V ring is `window + SWA_SLACK` rows and is
//! compacted in `DROP_STEP`-row steps; the 13 global layers keep the whole context and grow on demand. All windowed
//! layers share one drop offset, so a forward needs two tiny `step` updates (global and windowed) instead of one per
//! layer.

use super::forward::MuseConfig;
use crate::backend::{att_gqa_min, Backend, Buf, GpuTensor, ATT_SPLITS};
use crate::gguf::Gguf;
use crate::quant::GgmlType;
use anyhow::{Context, Result, ensure};

/// Default tokens per prefill forward (`STRATA_MUSE_CHUNK` overrides, 64..=1024; falls back to 256 if tight on VRAM).
pub const PREFILL_CHUNK: usize = 512;
/// Most tokens one verify forward carries (DFlash block: anchor + up to 15 drafts).
pub const VERIFY_MAX: usize = 16;
/// Windowed layers drop rows in multiples of this, keeping every row's position mod 128 intact.
const DROP_STEP: usize = 128;
/// Global K/V rows allocated at the start; grows in `KV_STEP` increments up to `kv_max`. 16384 covers the full 12.7K
/// needle without a mid-prefill reallocation, which needs old and new rows alive at once and failed on the 12 GB
/// card when the desktop had the process within ~30 MB of the WDDM budget.
const KV_START: usize = 16384;
/// Global K/V growth increment past `KV_START` (8192 rows = ~31 MiB q4 across 13 global layers, avoiding 2x doubling spikes).
const KV_STEP: usize = 8192;

/// Snapshot of the sliding-window K/V ring right after prefill (global layers keep all rows 0..pos and need no copy).
pub struct DeviceCheckpoint {
    pos: usize,
    swa_base: usize,
    swa_k: Vec<Vec<u8>>,
    swa_v: Vec<Vec<u8>>,
}

/// One layer's weights and norms, resident on the device.
struct DLayer {
    attn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    post_attn_norm: Buf,
    ffn_norm: Buf,
    post_ffw_norm: Buf,
    wq: GpuTensor,
    wk: GpuTensor,
    wv: GpuTensor,
    wgate: GpuTensor,
    wo: GpuTensor,
    fg: GpuTensor,
    fu: GpuTensor,
    fd: GpuTensor,
}

/// Activation scratch, sized for `PREFILL_CHUNK` rows (attention partials for `VERIFY_MAX`).
struct Scratch {
    x: Buf,
    xn: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    gate: Buf,
    att: Buf,
    attp: Buf,
    fg: Buf,
    fu: Buf,
    fd: Buf,
    post: Buf,
    xq: Buf,
    logits: Buf,
    amax: Buf,
}

pub struct MuseDevice {
    g: Box<dyn Backend>,
    /// Grow-only scratch for the host-driven `mv_rows` path (the DFlash drafter's projections).
    dx: std::cell::RefCell<(Buf, usize)>,
    dy: std::cell::RefCell<(Buf, usize)>,
    n: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    n_ff: usize,
    n_vocab: usize,
    eps: f32,
    post_eps: f32,
    rope_base: f32,
    window: usize,
    swa: Vec<bool>,
    rope: Vec<bool>,
    layers: Vec<DLayer>,
    out_norm: Buf,
    out_w: GpuTensor,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    cap: Vec<usize>,
    k_row: Vec<usize>,
    v_row: Vec<usize>,
    /// Rows of the global (non-windowed) caches; grows on demand up to `kv_max`.
    kv_ctx: usize,
    kv_max: usize,
    /// Positions dropped from the front of the windowed caches (shared by every windowed layer).
    swa_base: usize,
    step_g: Buf,
    step_s: Buf,
    sc: Scratch,
    /// Positions attended so far.
    pub pos: usize,
    /// Maximum tokens per prefill forward (sized by `STRATA_MUSE_CHUNK`, default 512 with 256 fallback).
    prefill_chunk: usize,
    /// Rows of each device-resident DFlash capture buffer (`prefill_chunk + 2 * VERIFY_MAX`).
    cap_capacity: usize,
    /// Verify batches of this many tokens and up go through `gemm_dense` instead of `gemvn`.
    mv_gemm_from: usize,
    /// DFlash capture kept on the device: captured layer k's hidden rows go to `capt[k]` (`CAP_ROWS` rows of n) from
    /// row `cap_rows` on, so the drafter's commit reads them in place instead of a download and re-upload.
    cap_gpu: bool,
    capt: Vec<Buf>,
    /// Captured rows not yet committed by the drafter (rolled back with `set_pos`).
    cap_rows: std::cell::Cell<usize>,
    /// Positions whose captured rows were dropped because nobody committed them before the buffer filled.
    cap_skip: std::cell::Cell<usize>,
    /// Positions below this are outside a windowed drafter's context: their captured rows are skipped (only the
    /// drafter's absolute position counter advances). 0 captures every position.
    cap_drop_before: usize,
}

fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    Ok(crate::weights::Tensor {
        ty: GgmlType::from_u32(t.ty)?,
        cols: t.dims[0] as usize,
        rows: t.dims.iter().skip(1).product::<u64>() as usize,
        data: g.bytes(t),
        scale: 1.0,
    }
    .to_f32())
}

pub(super) fn upload_mat(g: &Gguf, name: &str, dev: &dyn Backend) -> Result<GpuTensor> {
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
    let tensor = crate::weights::Tensor { ty, cols, rows, data: g.bytes(t), scale };
    dev.upload(&tensor).with_context(|| format!("upload {name}"))
}

pub(super) fn upload_vec(g: &Gguf, name: &str, dev: &dyn Backend) -> Result<Buf> {
    let v = vec_f32(g, name)?;
    let b = dev.zeros::<f32>(v.len())?;
    dev.put(&v, &b, 0)?;
    Ok(b)
}

impl MuseDevice {
    /// Upload the whole model. `ctx` bounds the global-layer K/V capacity (the windowed layers keep
    /// `window + SWA_SLACK` rows whatever `ctx` is).
    pub fn new(g: &Gguf, cfg: &MuseConfig, ctx: usize) -> Result<Self> {
        let t_new = std::time::Instant::now();
        let gpu = crate::backend::open(None, 0).context("no GPU backend for the Muse forward")?;
        let t_open = t_new.elapsed();
        let (n, nh, nkv, hd, n_ff, n_vocab) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_ff, cfg.n_vocab);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let m = |name: &str| upload_mat(g, &format!("blk.{il}.{name}.weight"), gpu.as_ref());
            let v = |name: &str| upload_vec(g, &format!("blk.{il}.{name}.weight"), gpu.as_ref());
            layers.push(DLayer {
                attn_norm: v("attn_norm")?,
                q_norm: v("attn_q_norm")?,
                k_norm: v("attn_k_norm")?,
                post_attn_norm: v("post_attention_norm")?,
                ffn_norm: v("ffn_norm")?,
                post_ffw_norm: v("post_ffw_norm")?,
                wq: m("attn_q")?,
                wk: m("attn_k")?,
                wv: m("attn_v")?,
                wgate: m("attn_gate")?,
                wo: m("attn_output")?,
                fg: m("ffn_gate")?,
                fu: m("ffn_up")?,
                fd: m("ffn_down")?,
            });
        }
        let out_norm = upload_vec(g, "output_norm.weight", gpu.as_ref())?;
        let out_w = upload_mat(g, "output.weight", gpu.as_ref())?;

        let kvw = nkv * hd;
        let req_chunk = std::env::var("STRATA_MUSE_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|c| c.clamp(64, 1024))
            .unwrap_or(PREFILL_CHUNK);
        let alloc_scratch = |t: usize| -> Result<Scratch> {
            Ok(Scratch {
                x: gpu.zeros::<f32>(t * n)?,
                xn: gpu.zeros::<f32>(t * n)?,
                q: gpu.zeros::<f32>(t * nh * hd)?,
                k: gpu.zeros::<f32>(t * kvw)?,
                v: gpu.zeros::<f32>(t * kvw)?,
                gate: gpu.zeros::<f32>(t * nh * hd)?,
                att: gpu.zeros::<f32>(t * nh * hd)?,
                attp: gpu.zeros::<f32>(VERIFY_MAX * nh * ATT_SPLITS * (hd + 2))?,
                fg: gpu.zeros::<f32>(t * n_ff)?,
                fu: gpu.zeros::<f32>(t * n_ff)?,
                fd: gpu.zeros::<f32>(t * n)?,
                post: gpu.zeros::<f32>(t * n)?,
                xq: gpu.zeros::<u8>(VERIFY_MAX * (n_ff.max(n).max(nh * hd)) * 9 / 8 + 4096)?,
                logits: gpu.zeros::<f32>(VERIFY_MAX * n_vocab)?,
                amax: gpu.zeros::<i32>(VERIFY_MAX)?,
            })
        };
        let (prefill_chunk, sc) = match alloc_scratch(req_chunk.max(VERIFY_MAX)) {
            Ok(sc) => (req_chunk, sc),
            Err(_) if req_chunk > 256 => (256, alloc_scratch(256)?),
            Err(e) => return Err(e),
        };
        let swa_slack = prefill_chunk + VERIFY_MAX + 16;
        let swa_rows = (cfg.window + swa_slack).div_ceil(DROP_STEP) * DROP_STEP;
        let kv_ctx = KV_START.min(ctx.max(1));
        let mut kc = Vec::with_capacity(cfg.n_layer);
        let mut vc = Vec::with_capacity(cfg.n_layer);
        let mut cap = Vec::with_capacity(cfg.n_layer);
        let mut k_row = Vec::with_capacity(cfg.n_layer);
        let mut v_row = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let rows = if cfg.swa[il] { swa_rows } else { kv_ctx };
            let kb = gpu.kv_words(rows * kvw, hd);
            let vb = gpu.kv_words_v(rows * kvw, hd);
            k_row.push(kb / rows * 2);
            v_row.push(vb / rows * 2);
            kc.push(gpu.zeros::<u16>(kb)?);
            vc.push(gpu.zeros::<u16>(vb)?);
            cap.push(rows);
        }
        let t = prefill_chunk.max(VERIFY_MAX);
        let cap_capacity = prefill_chunk + 2 * VERIFY_MAX;
        if std::env::var_os("STRATA_MUSE_DEBUG").is_some() {
            eprintln!("muse dbg: device open {:.0} ms, weights+scratch upload {:.0} ms (chunk {prefill_chunk})", t_open.as_secs_f64()*1e3, t_new.elapsed().as_secs_f64()*1e3);
        }
        let step_g = gpu.zeros::<i32>(2 * t)?;
        let step_s = gpu.zeros::<i32>(2 * t)?;
        let dx = std::cell::RefCell::new((gpu.zeros::<f32>(1)?, 0));
        let dy = std::cell::RefCell::new((gpu.zeros::<f32>(1)?, 0));
        Ok(Self {
            g: gpu,
            dx,
            dy,
            n,
            nh,
            nkv,
            hd,
            n_ff,
            n_vocab,
            eps: cfg.eps,
            post_eps: cfg.post_eps,
            rope_base: cfg.rope_base,
            window: cfg.window,
            swa: cfg.swa.clone(),
            rope: cfg.rope.clone(),
            out_norm,
            out_w,
            layers,
            kc,
            vc,
            cap,
            k_row,
            v_row,
            kv_ctx,
            kv_max: ctx.max(1),
            swa_base: 0,
            step_g,
            step_s,
            sc,
            pos: 0,
            prefill_chunk,
            cap_capacity,
            mv_gemm_from: std::env::var("STRATA_MUSE_MV_GEMM").ok().and_then(|v| v.parse().ok()).unwrap_or(VERIFY_MAX + 1),
            cap_gpu: false,
            capt: Vec::new(),
            cap_rows: std::cell::Cell::new(0),
            cap_skip: std::cell::Cell::new(0),
            cap_drop_before: 0,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.swa_base = 0;
        self.cap_rows.set(0);
        self.cap_skip.set(0);
        self.cap_drop_before = 0;
    }

    /// Snapshot the windowed K/V layers to host RAM (~26 MB for Muse 30B q4) so a prefix mismatch inside the
    /// assistant's reply can rewind to the end of the previous prompt without re-prefilling the whole context.
    pub fn checkpoint(&self) -> Result<DeviceCheckpoint> {
        let mut swa_k = Vec::new();
        let mut swa_v = Vec::new();
        for il in 0..self.layers.len() {
            if !self.swa[il] { continue; }
            let used = self.pos.saturating_sub(self.swa_base).min(self.cap[il]);
            let mut kb = vec![0u8; used * self.k_row[il]];
            let mut vb = vec![0u8; used * self.v_row[il]];
            if !kb.is_empty() { self.g.dtoh(&self.kc[il], 0, &mut kb)?; }
            if !vb.is_empty() { self.g.dtoh(&self.vc[il], 0, &mut vb)?; }
            swa_k.push(kb);
            swa_v.push(vb);
        }
        Ok(DeviceCheckpoint { pos: self.pos, swa_base: self.swa_base, swa_k, swa_v })
    }

    /// Restore a checkpoint taken earlier in the same session (global layers retained rows 0..ck.pos in place).
    pub fn restore(&mut self, ck: &DeviceCheckpoint) -> Result<()> {
        ensure!(ck.pos <= self.kv_ctx, "muse: checkpoint pos {} exceeds global kv_ctx {}", ck.pos, self.kv_ctx);
        let mut si = 0usize;
        for il in 0..self.layers.len() {
            if !self.swa[il] { continue; }
            if !ck.swa_k[si].is_empty() { self.g.htod(&ck.swa_k[si], &self.kc[il], 0)?; }
            if !ck.swa_v[si].is_empty() { self.g.htod(&ck.swa_v[si], &self.vc[il], 0)?; }
            si += 1;
        }
        self.pos = ck.pos;
        self.swa_base = ck.swa_base;
        self.cap_rows.set(0);
        self.cap_skip.set(0);
        self.cap_drop_before = 0;
        Ok(())
    }

    /// Skip capture (and the drafter's commit work) for positions below `pos`: a windowed drafter never reads them.
    pub fn set_capture_drop_before(&mut self, pos: usize) { self.cap_drop_before = pos; }

    /// Roll the position back to `pos` (a verify block that accepted fewer tokens than it carried). The captured rows
    /// of the rejected tail go too.
    pub fn set_pos(&mut self, pos: usize) {
        if self.cap_gpu && pos < self.pos {
            let back = self.pos - pos;
            self.cap_rows.set(self.cap_rows.get().saturating_sub(back));
        }
        self.pos = pos;
    }

    pub fn backend(&self) -> &dyn Backend { self.g.as_ref() }

    /// Keep captured layers on the device (`capt`) instead of returning them from `forward`.
    pub fn set_capture_gpu(&mut self, on: bool) {
        self.cap_gpu = on;
        self.cap_rows.set(0);
        self.cap_skip.set(0);
    }

    pub fn capture_on_gpu(&self) -> bool { self.cap_gpu }

    pub fn prefill_chunk(&self) -> usize { self.prefill_chunk }

    pub fn cap_capacity(&self) -> usize { self.cap_capacity }

    pub fn pending_capture_rows(&self) -> usize { self.cap_rows.get() }

    /// Captured layer `k`'s rows (`CAP_ROWS` x n floats; the first `take_capture().1` rows are pending).
    pub fn capture_buf(&self, k: usize) -> Option<&Buf> { self.capt.get(k) }

    /// Hand the pending captured rows to the drafter: (positions skipped before them, rows), and mark them taken.
    /// The rows stay valid until the next forward writes the buffer again.
    pub fn take_capture(&self) -> (usize, usize) {
        (self.cap_skip.replace(0), self.cap_rows.replace(0))
    }

    /// Drop the pending captured rows (decode without a drafter).
    pub fn drop_capture(&self) {
        self.cap_rows.set(0);
        self.cap_skip.set(0);
    }

    /// The target's output projection, for the drafter's candidate logits.
    pub fn out_w(&self) -> &GpuTensor { &self.out_w }

    /// Logit scratch of `VERIFY_MAX * n_vocab` floats. The drafter borrows it between forwards (its rows are read
    /// back before the next verify writes them).
    pub fn logits_buf(&self) -> &Buf { &self.sc.logits }

    pub fn n_vocab(&self) -> usize { self.n_vocab }

    /// Most positions the context may hold (`--ctx`).
    pub fn ctx_max(&self) -> usize { self.kv_max }

    fn scratch(slot: &std::cell::RefCell<(Buf, usize)>, g: &dyn Backend, n: usize) -> Result<()> {
        let mut s = slot.borrow_mut();
        if s.1 < n {
            *s = (g.zeros::<f32>(n)?, n);
        }
        Ok(())
    }

    /// One matrix times `xs` host rows (one row per call or a small block), all on this device: the DFlash drafter's
    /// projections and the target's `lm_head` rows. Rows stay on the host side of the boundary, so the drafter keeps
    /// its f32 host code and only the matrix-vector work moves to the GPU.
    pub fn mv_rows(&self, w: &GpuTensor, xs: &[&[f32]]) -> Result<Vec<f32>> {
        let nt = xs.len();
        if nt == 0 { return Ok(Vec::new()); }
        let (cols, rows) = (w.cols, w.rows);
        Self::scratch(&self.dx, self.g.as_ref(), nt * cols)?;
        Self::scratch(&self.dy, self.g.as_ref(), nt * rows)?;
        let (xb, yb) = (self.dx.borrow().0.clone(), self.dy.borrow().0.clone());
        let mut flat = vec![0f32; nt * cols];
        for (i, r) in xs.iter().enumerate() {
            ensure!(r.len() == cols, "mv_rows: row {i} has {} values, expected {cols}", r.len());
            flat[i * cols..(i + 1) * cols].copy_from_slice(r);
        }
        self.g.put(&flat, &xb, 0)?;
        if nt == 1 {
            self.g.gemv(w, xb.addr(), yb.addr())?;
        } else if nt <= VERIFY_MAX {
            self.g.gemvn(w, xb.addr(), cols, yb.addr(), rows, nt)?;
        } else {
            self.g.gemm_dense(w, nt, xb.addr(), cols, yb.addr(), rows, 0)?;
        }
        self.g.get::<f32>(&yb, 0, nt * rows)
    }

    /// The target's output projection for `xs` hidden rows (DFlash candidate selection), on this device.
    pub fn lm_head_rows(&self, xs: &[&[f32]]) -> Result<Vec<f32>> { self.mv_rows(&self.out_w, xs) }

    fn qw(&self) -> usize { self.nh * self.hd }
    fn kvw(&self) -> usize { self.nkv * self.hd }

    /// Grow the global-layer caches in `KV_STEP` increments so they hold `upto` rows without 2x doubling spikes.
    fn grow_kv(&mut self, upto: usize) -> Result<()> {
        if upto <= self.kv_ctx { return Ok(()) }
        ensure!(upto <= self.kv_max, "muse: context of {upto} positions exceeds --ctx {}", self.kv_max);
        let new_cap = upto.div_ceil(KV_STEP).saturating_mul(KV_STEP).min(self.kv_max).max(upto);
        let kvw = self.kvw();
        let used = self.pos;
        for il in 0..self.layers.len() {
            if self.swa[il] { continue }
            let kb = self.g.kv_words(new_cap * kvw, self.hd);
            let vb = self.g.kv_words_v(new_cap * kvw, self.hd);
            let nk = self.g.zeros::<u16>(kb)?;
            let nv = self.g.zeros::<u16>(vb)?;
            if used > 0 {
                self.g.dtod(&self.kc[il], 0, &nk, 0, used * self.k_row[il])?;
                self.g.dtod(&self.vc[il], 0, &nv, 0, used * self.v_row[il])?;
            }
            self.k_row[il] = kb / new_cap * 2;
            self.v_row[il] = vb / new_cap * 2;
            self.kc[il] = nk;
            self.vc[il] = nv;
            self.cap[il] = new_cap;
        }
        self.kv_ctx = new_cap;
        Ok(())
    }

    /// Drop `d` rows from the front of every windowed cache (they hold positions `swa_base .. swa_base + used`).
    fn drop_swa_rows(&mut self, d: usize, used: usize) -> Result<()> {
        if d == 0 { return Ok(()) }
        for il in 0..self.layers.len() {
            if !self.swa[il] { continue }
            let (kr, vr) = (self.k_row[il], self.v_row[il]);
            // Copy in pieces of `d` rows from the front, so no copy overlaps the rows it reads.
            for i in (d..used).step_by(d) {
                let n = d.min(used - i);
                self.g.dtod(&self.kc[il], i * kr, &self.kc[il], (i - d) * kr, n * kr)?;
                self.g.dtod(&self.vc[il], i * vr, &self.vc[il], (i - d) * vr, n * vr)?;
            }
        }
        self.swa_base += d;
        Ok(())
    }

    /// Make room for `nt` more positions starting at `self.pos`, then fill the two `step` buffers.
    fn prepare(&mut self, nt: usize) -> Result<()> {
        self.grow_kv(self.pos + nt)?;
        if let Some(swa_cap) = self.swa.iter().zip(&self.cap).find(|(s, _)| **s).map(|(_, &c)| c) {
            let used = self.pos - self.swa_base;
            let need = used + nt;
            if need > swa_cap {
                // Never drop a row the window still reads.
                let keep = self.window + 2;
                let max_d = (self.pos + 1).saturating_sub(keep).saturating_sub(self.swa_base) / DROP_STEP * DROP_STEP;
                let d = (need - swa_cap).div_ceil(DROP_STEP) * DROP_STEP;
                ensure!(d <= max_d, "muse: windowed K/V has no room for {nt} more tokens at {} (cap {swa_cap}, window {})", self.pos, self.window);
                self.drop_swa_rows(d, used)?;
            }
        }
        let mut g_rows = vec![0i32; 2 * nt];
        let mut s_rows = vec![0i32; 2 * nt];
        for i in 0..nt {
            g_rows[2 * i] = (self.pos + i) as i32;
            s_rows[2 * i] = (self.pos + i - self.swa_base) as i32;
        }
        self.g.put(&g_rows, &self.step_g, 0)?;
        self.g.put(&s_rows, &self.step_s, 0)?;
        Ok(())
    }

    /// Matrix times `nt` vectors: GEMV for one token, the multi-input GEMV for a verify block, the batched GEMM for a
    /// prefill chunk.
    fn mv(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize, same_x: bool) -> Result<()> {
        let act = if same_x { crate::backend::SAME_X } else { 0 };
        if nt == 1 {
            self.g.gemv(w, x, y)
        } else if nt < self.mv_gemm_from {
            self.g.gemvn(w, x, x_stride, y, y_stride, nt)
        } else {
            // The batched int8/dp4a GEMM: a verify block reads the weights once and does nt dot products per tile.
            // gemvn (gemv_q with nt inputs) is ALU-bound past ~2 tokens, so a block goes through the GEMM instead.
            self.g.gemm_dense(w, nt, x, x_stride, y, y_stride, act)
        }
    }

    /// Run the 52 transformer layers and final output projection for `nt` tokens, leaving raw logits in `sc.logits`
    /// (`logit_rows.len() * n_vocab` floats) and captured layer hidden states in `fbuf`.
    fn forward_body(&mut self, x_host: &[f32], nt: usize, logit_rows: &[usize], capture: &[usize]) -> Result<Vec<Buf>> {
        ensure!(nt >= 1 && nt <= self.prefill_chunk, "muse: forward of {nt} tokens (chunk {})", self.prefill_chunk);
        ensure!(x_host.len() == nt * self.n, "muse: embedding has {} values, expected {}", x_host.len(), nt * self.n);
        self.prepare(nt)?;
        let sc = &self.sc;
        self.g.put(x_host, &sc.x, 0)?;

        let (n, nh, nkv, hd, n_ff, kvw, qw) = (self.n, self.nh, self.nkv, self.hd, self.n_ff, self.kvw(), self.qw());
        let scale = 1.0 / (hd as f32).sqrt();
        let gq_min = att_gqa_min();
        let use_q = nt < self.mv_gemm_from && nt <= VERIFY_MAX;
        let xq = sc.xq.addr();
        let mut fbuf: Vec<Buf> = Vec::new();
        let mut res = 0u64;
        // Device capture: rows go after the pending ones; a full buffer drops what nobody committed. Rows entirely
        // below `cap_drop_before` are outside a windowed drafter's context: skip them (pending rows still go first).
        let cap_gpu = self.cap_gpu && !capture.is_empty();
        let cap_keep = cap_gpu && (self.cap_rows.get() > 0 || self.pos + nt > self.cap_drop_before);
        if cap_keep {
            while self.capt.len() < capture.len() { self.capt.push(self.g.zeros::<f32>(self.cap_capacity * n)?); }
            if self.cap_rows.get() + nt > self.cap_capacity {
                self.cap_skip.set(self.cap_skip.get() + self.cap_rows.replace(0));
            }
        }
        let cap_off = self.cap_rows.get() * n * 4;
        let sc = &self.sc;

        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            let swa = self.swa[il];
            // K/V rows and attention use the (compacted) row index; RoPE needs the absolute position, or rows rotated
            // before a compaction would sit at the wrong relative distance from later queries.
            let step = if swa { self.step_s.addr() } else { self.step_g.addr() };
            let win = if swa { self.window } else { 0 };

            // Fuse prior layer residual add + attn_norm (+ quant_xq on decode/verify).
            self.g.rms_norm_q(sc.x.addr(), n, l.attn_norm.addr(), sc.xn.addr(), n, n, nt, self.eps, if use_q { xq } else { 0 }, res)?;

            if use_q {
                self.g.batch(&mut || {
                    self.g.gemvq2(&l.wq, &l.wgate, sc.xn.addr(), n, xq, sc.q.addr(), sc.gate.addr(), nt)?;
                    self.g.gemvq2(&l.wk, &l.wv, sc.xn.addr(), n, xq, sc.k.addr(), sc.v.addr(), nt)
                })?;
            } else {
                // One quantized copy of xn serves all four projections (SAME_X).
                self.mv(&l.wq, sc.xn.addr(), n, sc.q.addr(), qw, nt, false)?;
                self.mv(&l.wk, sc.xn.addr(), n, sc.k.addr(), kvw, nt, true)?;
                self.mv(&l.wv, sc.xn.addr(), n, sc.v.addr(), kvw, nt, true)?;
                self.mv(&l.wgate, sc.xn.addr(), n, sc.gate.addr(), qw, nt, true)?;
            }

            // Per-head QK RMS norm, then NORM RoPE on the sliding-window layers only (global layers are NoPE).
            self.g.batch(&mut || {
                self.g.rms_norm(sc.q.addr(), hd, l.q_norm.addr(), sc.q.addr(), hd, hd, nt * nh, self.eps)?;
                self.g.rms_norm(sc.k.addr(), hd, l.k_norm.addr(), sc.k.addr(), hd, hd, nt * nkv, self.eps)
            })?;
            if self.rope[il] {
                let pos = self.step_g.addr();
                self.g.batch(&mut || {
                    self.g.rope_pair(sc.q.addr(), hd, nt * nh, nh, hd, pos, self.rope_base)?;
                    self.g.rope_pair(sc.k.addr(), hd, nt * nkv, nkv, hd, pos, self.rope_base)
                })?;
            }
            self.g.kv_store(sc.k.addr(), sc.v.addr(), self.kc[il].addr(), self.vc[il].addr(), kvw, nt, step, hd)?;
            if nt <= VERIFY_MAX {
                self.g.attn_decode_q(sc.q.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, sc.att.addr(), sc.attp.addr(),
                    step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, 0, win)?;
            } else {
                self.g.attn_prefill_m(sc.q.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, sc.att.addr(), step, nt,
                    nh, nkv, hd, scale, 0, 0, 0, win)?;
            }
            self.g.sigmoid_mul(sc.att.addr(), sc.gate.addr(), nt * qw)?;
            if use_q {
                self.g.quant_xq(sc.att.addr(), qw, qw, nt, xq)?;
                self.g.gemvq(&l.wo, sc.att.addr(), qw, xq, sc.post.addr(), n, nt)?;
            } else {
                self.mv(&l.wo, sc.att.addr(), qw, sc.post.addr(), n, nt, false)?;
            }
            self.g.rms_norm(sc.post.addr(), n, l.post_attn_norm.addr(), sc.post.addr(), n, n, nt, self.post_eps)?;
            // Fuse residual add (sc.x += sc.post) + ffn_norm (+ quant_xq on decode/verify).
            self.g.rms_norm_q(sc.x.addr(), n, l.ffn_norm.addr(), sc.xn.addr(), n, n, nt, self.eps, if use_q { xq } else { 0 }, sc.post.addr())?;

            if use_q {
                self.g.batch(&mut || self.g.gemvq2(&l.fg, &l.fu, sc.xn.addr(), n, xq, sc.fg.addr(), sc.fu.addr(), nt))?;
                let dq = if l.fd.ty.float_x() {
                    self.g.swiglu(sc.fg.addr(), sc.fu.addr(), nt * n_ff)?;
                    0
                } else {
                    self.g.swiglu_q(sc.fg.addr(), sc.fu.addr(), n_ff, nt, xq)?
                };
                self.g.gemvq(&l.fd, sc.fg.addr(), n_ff, dq, sc.fd.addr(), n, nt)?;
            } else {
                self.mv(&l.fg, sc.xn.addr(), n, sc.fg.addr(), n_ff, nt, false)?;
                self.mv(&l.fu, sc.xn.addr(), n, sc.fu.addr(), n_ff, nt, true)?;
                self.g.swiglu(sc.fg.addr(), sc.fu.addr(), nt * n_ff)?;
                self.mv(&l.fd, sc.fg.addr(), n_ff, sc.fd.addr(), n, nt, false)?;
            }
            self.g.rms_norm(sc.fd.addr(), n, l.post_ffw_norm.addr(), sc.post.addr(), n, n, nt, self.post_eps)?;

            if cap_keep && let Some(k) = capture.iter().position(|&c| c == il) {
                self.g.add(sc.x.addr(), sc.post.addr(), nt * n)?;
                res = 0;
                if cap_gpu {
                    // Stays on the device for the drafter's commit.
                    self.g.dtod(&sc.x, 0, &self.capt[k], cap_off, nt * n * 4)?;
                } else {
                    // Park the layer's rows in their own buffer; every capture is read back after the last layer.
                    while fbuf.len() <= k { fbuf.push(self.g.zeros::<f32>(self.prefill_chunk * n)?); }
                    self.g.dtod(&sc.x, 0, &fbuf[k], 0, nt * n * 4)?;
                }
            } else {
                res = sc.post.addr();
            }
        }
        self.pos += nt;
        if cap_gpu {
            if cap_keep { self.cap_rows.set(self.cap_rows.get() + nt); } else { self.cap_skip.set(self.cap_skip.get() + nt); }
        }

        if !logit_rows.is_empty() {
            let nrows = logit_rows.len();
            let contiguous = logit_rows.iter().enumerate().all(|(i, &r)| r == logit_rows[0] + i);
            let out_q = nrows <= VERIFY_MAX && !self.out_w.ty.float_x();
            if contiguous {
                let byte_off = 4 * (logit_rows[0] * n) as u64;
                let r_ptr = if res != 0 { res + byte_off } else { 0 };
                self.g.rms_norm_q(sc.x.addr() + byte_off, n, self.out_norm.addr(), sc.xn.addr(), n, n, nrows, self.eps, if out_q { xq } else { 0 }, r_ptr)?;
            } else {
                if res != 0 { self.g.add(sc.x.addr(), res, nt * n)?; }
                for (i, &r) in logit_rows.iter().enumerate() {
                    self.g.rms_norm(sc.x.addr() + 4 * (r * n) as u64, n, self.out_norm.addr(), sc.xn.addr() + 4 * (i * n) as u64,
                        n, n, 1, self.eps)?;
                }
                if out_q { self.g.quant_xq(sc.xn.addr(), n, n, nrows, xq)?; }
            }
            if out_q {
                self.g.gemvq(&self.out_w, sc.xn.addr(), n, xq, sc.logits.addr(), self.n_vocab, nrows)?;
            } else if nrows == 1 {
                self.g.gemv(&self.out_w, sc.xn.addr(), sc.logits.addr())?;
            } else {
                self.g.gemvn(&self.out_w, sc.xn.addr(), n, sc.logits.addr(), self.n_vocab, nrows)?;
            }
        }
        Ok(fbuf)
    }

    /// One forward of `nt` tokens whose normed embeddings are `x_host` (nt * n floats), appending rows at `self.pos`.
    /// Returns the raw (unscaled, unsoftcapped) logits of `logit_rows` and the `capture` layers' hidden states
    /// (one `nt * n` vector per captured layer, in `capture` order).
    pub fn forward(&mut self, x_host: &[f32], nt: usize, logit_rows: &[usize], capture: &[usize]) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let fbuf = self.forward_body(x_host, nt, logit_rows, capture)?;
        let n = self.n;
        let mut out = Vec::with_capacity(logit_rows.len());
        if !logit_rows.is_empty() {
            let nrows = logit_rows.len();
            let flat = self.g.get::<f32>(&self.sc.logits, 0, nrows * self.n_vocab)?;
            for i in 0..nrows { out.push(flat[i * self.n_vocab..(i + 1) * self.n_vocab].to_vec()); }
        }
        let mut feats = Vec::with_capacity(capture.len());
        if !fbuf.is_empty() {
            self.g.sync()?;
            for b in fbuf.iter().take(capture.len()) { feats.push(self.g.get::<f32>(b, 0, nt * n)?); }
        }
        Ok((out, feats))
    }

    /// Greedy forward: runs GPU `argmax_rows` on raw logits (softcap * tanh is strictly monotonic) and reads back only
    /// `logit_rows.len()` token IDs instead of megabytes of float logits.
    pub fn forward_argmax(&mut self, x_host: &[f32], nt: usize, logit_rows: &[usize], capture: &[usize]) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let fbuf = self.forward_body(x_host, nt, logit_rows, capture)?;
        let n = self.n;
        let mut ids = Vec::with_capacity(logit_rows.len());
        if !logit_rows.is_empty() {
            let nrows = logit_rows.len();
            self.g.argmax_rows(self.sc.logits.addr(), self.n_vocab, nrows, self.sc.amax.addr())?;
            let raw = self.g.get::<i32>(&self.sc.amax, 0, nrows)?;
            for x in raw { ids.push(x as u32); }
        }
        let mut feats = Vec::with_capacity(capture.len());
        if !fbuf.is_empty() {
            self.g.sync()?;
            for b in fbuf.iter().take(capture.len()) { feats.push(self.g.get::<f32>(b, 0, nt * n)?); }
        }
        Ok((ids, feats))
    }
}

/// `softcap * tanh(x * logit_scale / softcap)`, as the reference forward applies to every logit.
pub fn post_logits(logits: &mut [f32], scale: f32, cap: f32) {
    for x in logits {
        let v = *x * scale;
        *x = if cap > 0.0 { cap * (v / cap).tanh() } else { v };
    }
}
