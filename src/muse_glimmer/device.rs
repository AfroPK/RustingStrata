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

/// Tokens per prefill forward (the activation scratch is sized for this many rows).
pub const PREFILL_CHUNK: usize = 256;
/// Most tokens one verify forward carries (DFlash block: anchor + up to 15 drafts).
pub const VERIFY_MAX: usize = 16;
/// Rows a windowed K/V keeps past the window, so a verify block and its compaction always fit.
const SWA_SLACK: usize = VERIFY_MAX + 16;
/// Windowed layers drop rows in multiples of this, keeping every row's position mod 128 intact.
const DROP_STEP: usize = 128;
/// Global K/V rows allocated at the start; grows (doubling) as the context fills.
const KV_START: usize = 8192;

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
    logits: Buf,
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
    softcap: f32,
    logit_scale: f32,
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
    /// Verify batches of this many tokens and up go through `gemm_dense` instead of `gemvn`.
    mv_gemm_from: usize,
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
        let swa_rows = (cfg.window + SWA_SLACK).div_ceil(DROP_STEP) * DROP_STEP;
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

        let t = PREFILL_CHUNK.max(VERIFY_MAX);
        let sc = Scratch {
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
            logits: gpu.zeros::<f32>(VERIFY_MAX * n_vocab)?,
        };
        if std::env::var_os("STRATA_MUSE_DEBUG").is_some() {
            eprintln!("muse dbg: device open {:.0} ms, weights+scratch upload {:.0} ms", t_open.as_secs_f64()*1e3, t_new.elapsed().as_secs_f64()*1e3);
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
            softcap: cfg.softcap,
            logit_scale: cfg.logit_scale,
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
            mv_gemm_from: std::env::var("STRATA_MUSE_MV_GEMM").ok().and_then(|v| v.parse().ok()).unwrap_or(VERIFY_MAX + 1),
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.swa_base = 0;
    }

    /// Roll the position back to `pos` (a verify block that accepted fewer tokens than it carried).
    pub fn set_pos(&mut self, pos: usize) { self.pos = pos; }

    pub fn backend(&self) -> &dyn Backend { self.g.as_ref() }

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

    /// Grow the global-layer caches so they hold `upto` rows.
    fn grow_kv(&mut self, upto: usize) -> Result<()> {
        if upto <= self.kv_ctx { return Ok(()) }
        ensure!(upto <= self.kv_max, "muse: context of {upto} positions exceeds --ctx {}", self.kv_max);
        let mut new_cap = self.kv_ctx.max(1);
        while new_cap < upto { new_cap = (new_cap * 2).min(self.kv_max).max(upto); }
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

    /// One forward of `nt` tokens whose normed embeddings are `x_host` (nt * n floats), appending rows at `self.pos`.
    /// Returns the raw (unscaled, unsoftcapped) logits of `logit_rows` and the `capture` layers' hidden states
    /// (one `nt * n` vector per captured layer, in `capture` order).
    pub fn forward(&mut self, x_host: &[f32], nt: usize, logit_rows: &[usize], capture: &[usize]) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        ensure!(nt >= 1 && nt <= PREFILL_CHUNK, "muse: forward of {nt} tokens");
        ensure!(x_host.len() == nt * self.n, "muse: embedding has {} values, expected {}", x_host.len(), nt * self.n);
        self.prepare(nt)?;
        let sc = &self.sc;
        self.g.put(x_host, &sc.x, 0)?;

        let (n, nh, nkv, hd, n_ff, kvw, qw) = (self.n, self.nh, self.nkv, self.hd, self.n_ff, self.kvw(), self.qw());
        let scale = 1.0 / (hd as f32).sqrt();
        let gq_min = att_gqa_min();
        let mut feats: Vec<Vec<f32>> = Vec::with_capacity(capture.len());
        let mut fbuf: Vec<Buf> = Vec::new();

        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            let swa = self.swa[il];
            let step = if swa { self.step_s.addr() } else { self.step_g.addr() };
            let win = if swa { self.window } else { 0 };

            self.g.rms_norm(sc.x.addr(), n, l.attn_norm.addr(), sc.xn.addr(), n, n, nt, self.eps)?;
            // One quantized copy of xn serves all four projections (SAME_X): the quantize is ~0.4 ms a call.
            self.mv(&l.wq, sc.xn.addr(), n, sc.q.addr(), qw, nt, false)?;
            self.mv(&l.wk, sc.xn.addr(), n, sc.k.addr(), kvw, nt, true)?;
            self.mv(&l.wv, sc.xn.addr(), n, sc.v.addr(), kvw, nt, true)?;
            self.mv(&l.wgate, sc.xn.addr(), n, sc.gate.addr(), qw, nt, true)?;

            // Per-head QK RMS norm, then NORM RoPE on the sliding-window layers only (global layers are NoPE).
            self.g.rms_norm(sc.q.addr(), hd, l.q_norm.addr(), sc.q.addr(), hd, hd, nt * nh, self.eps)?;
            self.g.rms_norm(sc.k.addr(), hd, l.k_norm.addr(), sc.k.addr(), hd, hd, nt * nkv, self.eps)?;
            if self.rope[il] {
                self.g.rope_pair(sc.q.addr(), hd, nt * nh, nh, hd, step, self.rope_base)?;
                self.g.rope_pair(sc.k.addr(), hd, nt * nkv, nkv, hd, step, self.rope_base)?;
            }
            self.g.kv_store(sc.k.addr(), sc.v.addr(), self.kc[il].addr(), self.vc[il].addr(), kvw, nt, step, hd)?;
            if nt == 1 {
                self.g.attn_decode_q(sc.q.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, sc.att.addr(), sc.attp.addr(),
                    step, nh, nkv, hd, scale, gq_min, 1, 0, 0, 0, 0, win)?;
            } else {
                self.g.attn_prefill_m(sc.q.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, sc.att.addr(), step, nt,
                    nh, nkv, hd, scale, 0, 0, 0, win)?;
            }
            self.g.sigmoid_mul(sc.att.addr(), sc.gate.addr(), nt * qw)?;
            self.mv(&l.wo, sc.att.addr(), qw, sc.post.addr(), n, nt, false)?;
            self.g.rms_norm(sc.post.addr(), n, l.post_attn_norm.addr(), sc.post.addr(), n, n, nt, self.post_eps)?;
            self.g.add(sc.x.addr(), sc.post.addr(), nt * n)?;

            self.g.rms_norm(sc.x.addr(), n, l.ffn_norm.addr(), sc.xn.addr(), n, n, nt, self.eps)?;
            self.mv(&l.fg, sc.xn.addr(), n, sc.fg.addr(), n_ff, nt, false)?;
            self.mv(&l.fu, sc.xn.addr(), n, sc.fu.addr(), n_ff, nt, true)?;
            self.g.swiglu(sc.fg.addr(), sc.fu.addr(), nt * n_ff)?;
            self.mv(&l.fd, sc.fg.addr(), n_ff, sc.fd.addr(), n, nt, false)?;
            self.g.rms_norm(sc.fd.addr(), n, l.post_ffw_norm.addr(), sc.post.addr(), n, n, nt, self.post_eps)?;
            self.g.add(sc.x.addr(), sc.post.addr(), nt * n)?;

            if let Some(k) = capture.iter().position(|&c| c == il) {
                // Park the layer's rows in their own buffer; every capture is read back after the last layer.
                while fbuf.len() <= k { fbuf.push(self.g.zeros::<f32>(PREFILL_CHUNK * n)?); }
                self.g.dtod(&sc.x, 0, &fbuf[k], 0, nt * n * 4)?;
            }
        }
        self.pos += nt;

        // Logits: norm the wanted rows, project them together, then one readback.
        let mut out = Vec::with_capacity(logit_rows.len());
        if !logit_rows.is_empty() {
            let nrows = logit_rows.len();
            for (i, &r) in logit_rows.iter().enumerate() {
                self.g.rms_norm(sc.x.addr() + 4 * (r * n) as u64, n, self.out_norm.addr(), sc.post.addr() + 4 * (i * n) as u64,
                    n, n, 1, self.eps)?;
            }
            if nrows == 1 {
                self.g.gemv(&self.out_w, sc.post.addr(), sc.logits.addr())?;
            } else {
                self.g.gemvn(&self.out_w, sc.post.addr(), n, sc.logits.addr(), self.n_vocab, nrows)?;
            }
            let flat = self.g.get::<f32>(&sc.logits, 0, nrows * self.n_vocab)?;
            for i in 0..nrows { out.push(flat[i * self.n_vocab..(i + 1) * self.n_vocab].to_vec()); }
        }
        if !fbuf.is_empty() {
            self.g.sync()?;
            for b in fbuf.iter().take(capture.len()) { feats.push(self.g.get::<f32>(b, 0, nt * n)?); }
        }
        Ok((out, feats))
    }
}

/// `softcap * tanh(x * logit_scale / softcap)`, as the reference forward applies to every logit.
pub fn post_logits(logits: &mut [f32], scale: f32, cap: f32) {
    for x in logits {
        let v = *x * scale;
        *x = if cap > 0.0 { cap * (v / cap).tanh() } else { v };
    }
}
