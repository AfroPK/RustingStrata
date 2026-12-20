//! Vulkan backend on a dynamically loaded libvulkan (`ash`). Every buffer has its own allocation and a device
//! address, so `Buf` addresses are real pointers that kernels take as push constants. Ops are recorded into an open
//! command buffer, which a host copy or `sync` submits and waits for. Every op ends with a full compute and transfer
//! barrier, which also orders it before the work of later submissions.

use crate::backend::{BATCHED, ATT_SPLITS, ATT_SPLITS_1, Backend, Buf, GpuTensor, SAME_X};
use crate::quant::GgmlType;
use anyhow::{Context, anyhow, ensure};
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

pub mod preflight;
pub mod spv_smem;

/// Host-visible buffer that host copies go through, in chunks of this size.
const STAGING: usize = 64 << 20;
/// Staged copies are submitted once this many bytes are queued: a submit per expert matrix costs more than the copy.
const SUBMIT_BYTES: usize = 4 << 20;

/// SPIR-V of every kernel, from `tools/gen_spirv.sh`.
const SPV: &[(&str, &[u8])] = &[
    ("add", include_bytes!("spv/add.spv")),
    ("argmax_rows", include_bytes!("spv/argmax_rows.spv")),
    ("attn_decode", include_bytes!("spv/attn_decode.spv")),
    ("attn_decode_llama", include_bytes!("spv/attn_decode_llama.spv")),
    ("attn_merge", include_bytes!("spv/attn_merge.spv")),
    ("attn_prefill_64", include_bytes!("spv/attn_prefill_64.spv")),
    ("attn_prefill_dp", include_bytes!("spv/attn_prefill_dp.spv")),
    ("attn_prefill_llama", include_bytes!("spv/attn_prefill_llama.spv")),
    ("attn_prefill_tile", include_bytes!("spv/attn_prefill_tile.spv")),
    ("attn_prefill_128", include_bytes!("spv/attn_prefill_128.spv")),
    ("attn_prefill_256", include_bytes!("spv/attn_prefill_256.spv")),
    ("conv_silu", include_bytes!("spv/conv_silu.spv")),
    ("conv_seq", include_bytes!("spv/conv_seq.spv")),
    ("conv_state", include_bytes!("spv/conv_state.spv")),
    ("deltanet", include_bytes!("spv/deltanet.spv")),
    ("deltanet_chunk", include_bytes!("spv/deltanet_chunk.spv")),
    ("dense_prefetch", include_bytes!("spv/dense_prefetch.spv")),
    ("dequant", include_bytes!("spv/dequant.spv")),
    ("dflash2_conv", include_bytes!("spv/dflash2_conv.spv")),
    ("dspark_attn", include_bytes!("spv/dspark_attn.spv")),
    ("dspark_markov", include_bytes!("spv/dspark_markov.spv")),
    ("dspark_mix_norm", include_bytes!("spv/dspark_mix_norm.spv")),
    ("gemm_f", include_bytes!("spv/gemm_f.spv")),
    ("gemm_f_dp", include_bytes!("spv/gemm_f_dp.spv")),
    ("gemm_f_r2", include_bytes!("spv/gemm_f_r2.spv")),
    ("gemm_fs", include_bytes!("spv/gemm_fs.spv")),
    ("gemmi", include_bytes!("spv/gemmi.spv")),
    ("gemmi_16", include_bytes!("spv/gemmi_16.spv")),
    ("gemmi_dp", include_bytes!("spv/gemmi_dp.spv")),
    ("gemmi_r2", include_bytes!("spv/gemmi_r2.spv")),
    ("gemmi_mm", include_bytes!("spv/gemmi_mm.spv")),
    ("gemm_f_mm", include_bytes!("spv/gemm_f_mm.spv")),
    ("gemmi_s", include_bytes!("spv/gemmi_s.spv")),
    ("gemm_red", include_bytes!("spv/gemm_red.spv")),
    ("gemmi_s_16", include_bytes!("spv/gemmi_s_16.spv")),
    ("gemmi_s2", include_bytes!("spv/gemmi_s2.spv")),
    ("gemmi_s2_16", include_bytes!("spv/gemmi_s2_16.spv")),
    ("gemv_f", include_bytes!("spv/gemv_f.spv")),
    ("gemv_q", include_bytes!("spv/gemv_q.spv")),
    ("hadamard", include_bytes!("spv/hadamard.spv")),
    ("hc_mix", include_bytes!("spv/hc_mix.spv")),
    ("hc_mix_q", include_bytes!("spv/hc_mix_q.spv")),
    ("hc_up_mix_q", include_bytes!("spv/hc_up_mix_q.spv")),
    ("hc_silu", include_bytes!("spv/hc_silu.spv")),
    ("hc_write", include_bytes!("spv/hc_write.spv")),
    ("hc_write_norm", include_bytes!("spv/hc_write_norm.spv")),
    ("ink_attn", include_bytes!("spv/ink_attn.spv")),
    ("ink_attn_merge", include_bytes!("spv/ink_attn_merge.spv")),
    ("ink_attn_prefill", include_bytes!("spv/ink_attn_prefill.spv")),
    ("ink_attn_prefill_tile", include_bytes!("spv/ink_attn_prefill_tile.spv")),
    ("ink_attn_verify", include_bytes!("spv/ink_attn_verify.spv")),
    ("ink_attn_verify_1p", include_bytes!("spv/ink_attn_verify_1p.spv")),
    ("ink_attn_verify_merge", include_bytes!("spv/ink_attn_verify_merge.spv")),
    ("attn_sel", include_bytes!("spv/attn_sel.spv")),
    ("vit_attn", include_bytes!("spv/vit_attn.spv")),
    ("vit_attn_cm", include_bytes!("spv/vit_attn_cm.spv")),
    ("vit_norm", include_bytes!("spv/vit_norm.spv")),
    ("vit_bias", include_bytes!("spv/vit_bias.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip.spv")),
    ("ink_commit_verify", include_bytes!("spv/ink_commit_verify.spv")),
    ("ink_conv", include_bytes!("spv/ink_conv.spv")),
    ("ink_conv_batch", include_bytes!("spv/ink_conv_batch.spv")),
    ("ink_conv_clip_kv", include_bytes!("spv/ink_conv_clip_kv.spv")),
    ("ink_conv_fused", include_bytes!("spv/ink_conv_fused.spv")),
    ("ink_ctrl_gate", include_bytes!("spv/ink_ctrl_gate.spv")),
    ("ink_ctrl_out", include_bytes!("spv/ink_ctrl_out.spv")),
    ("ink_ffn_sum", include_bytes!("spv/ink_ffn_sum.spv")),
    ("ink_mix", include_bytes!("spv/ink_mix.spv")),
    ("ink_mix_norm_q", include_bytes!("spv/ink_mix_norm_q.spv")),
    ("ink_route", include_bytes!("spv/ink_route.spv")),
    ("ink_route_compact", include_bytes!("spv/ink_route_compact.spv")),
    ("kv_store", include_bytes!("spv/kv_store.spv")),
    ("l2_norm", include_bytes!("spv/l2_norm.spv")),
    ("moe_combine", include_bytes!("spv/moe_combine.spv")),
    ("moe_down_combine", include_bytes!("spv/moe_down_combine.spv")),
    ("moe_combine_seq", include_bytes!("spv/moe_combine_seq.spv")),
    ("moe_gemv_f", include_bytes!("spv/moe_gemv_f.spv")),
    ("moe_gemv_q", include_bytes!("spv/moe_gemv_q.spv")),
    ("moe_gemv_q8", include_bytes!("spv/moe_gemv_q8.spv")),
    ("moe_gemv_iq8", include_bytes!("spv/moe_gemv_iq8.spv")),
    ("moe_route", include_bytes!("spv/moe_route.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate.spv")),
    ("ple_conv", include_bytes!("spv/ple_conv.spv")),
    ("ple_gate", include_bytes!("spv/ple_gate.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool.spv")),
    ("qsa_score", include_bytes!("spv/qsa_score.spv")),
    ("qsa_select", include_bytes!("spv/qsa_select.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox.spv")),
    ("router_topk", include_bytes!("spv/router_topk.spv")),
    ("ssm_gates", include_bytes!("spv/ssm_gates.spv")),
    ("situ", include_bytes!("spv/situ.spv")),
    ("situ_q", include_bytes!("spv/situ_q.spv")),
    ("softcap", include_bytes!("spv/softcap.spv")),
    ("swiglu", include_bytes!("spv/swiglu.spv")),
    ("swiglu_clamp", include_bytes!("spv/swiglu_clamp.spv")),
    // quant_xq under another name, so that it gets no barrier inside a batch: its output is read after the batch.
    ("swiglu_q", include_bytes!("spv/quant_xq.spv")),
    ("topk_rows", include_bytes!("spv/topk_rows.spv")),
];

/// The kernels that use `double` (RoPE angles, quantizer reciprocals), built again with `-DNO_FP64` by `tools/gen_spirv.sh`:
/// float-float arithmetic and `fdiv`, no Float64 capability. A device without shaderFloat64 (Intel Arc) runs these.
const SPV_NOFP64: &[(&str, &[u8])] = &[
    ("attn_merge", include_bytes!("spv/attn_merge_nofp64.spv")),
    ("dspark_mix_norm", include_bytes!("spv/dspark_mix_norm_nofp64.spv")),
    ("hc_mix_q", include_bytes!("spv/hc_mix_q_nofp64.spv")),
    ("hc_up_mix_q", include_bytes!("spv/hc_up_mix_q_nofp64.spv")),
    ("hc_write_norm", include_bytes!("spv/hc_write_norm_nofp64.spv")),
    ("ink_attn_verify_1p", include_bytes!("spv/ink_attn_verify_1p_nofp64.spv")),
    ("ink_attn_verify_merge", include_bytes!("spv/ink_attn_verify_merge_nofp64.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip_nofp64.spv")),
    ("ink_conv_clip_kv", include_bytes!("spv/ink_conv_clip_kv_nofp64.spv")),
    ("ink_mix_norm_q", include_bytes!("spv/ink_mix_norm_q_nofp64.spv")),
    ("kv_store", include_bytes!("spv/kv_store_nofp64.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate_nofp64.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool_nofp64.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8_nofp64.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq_nofp64.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm_nofp64.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox_nofp64.spv")),
    ("situ_q", include_bytes!("spv/situ_q_nofp64.spv")),
    ("swiglu_q", include_bytes!("spv/quant_xq_nofp64.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope_nofp64.spv")),
];

/// The device, a scratch buffer of XQ bytes for x quantized by `quant_xq` when an op does that itself, the IQ lookup
/// tables (`iq_tables`), the growable q8 rows for `gemmi` prefill, a fixed q8 buffer for `<= TMAX` graphed forwards,
/// and the split-K slices of batched-decode GEMMs (`SPLIT_SCR` bytes, made at first use).
pub struct Vk(Arc<Inner>, Buf, Buf, Mutex<(Buf, Option<[u64; 4]>)>, Mutex<(Buf, Option<[u64; 4]>)>, std::sync::OnceLock<Buf>);

/// Split-K scratch of a batched GEMM: ks * nd * rows floats, ks chosen so ks * workgroups <= SPLIT_WG (so it fits:
/// rows <= 64 g0 and nd <= 64 g1). 224, 448 and 896 measured alike at 16 rows; 448 was best at 64.
const SPLIT_WG: usize = 448;
const SPLIT_SCR: usize = SPLIT_WG * 64 * 64 * 4;

/// The IQ lookup tables in one buffer, and the `tables.glsl` that names each at its offset from the buffer's address
/// (spec constants 3 and 4). As GLSL const arrays the tables went to per-thread local memory on NVIDIA, which made
/// IQ2_XS expert GEMVs about 200 times slower than on CUDA.
pub fn iq_tables() -> (Vec<u8>, String) {
    use crate::quant::tables::*;
    let (mut b, mut g) = (Vec::new(), String::from("\
// Generated by vulkan::iq_tables via tests/backend.rs glsl_tables_are_fresh (STRATA_WRITE_TABLES=1).
layout(constant_id = 3) const uint TAB_LO = 0;
layout(constant_id = 4) const uint TAB_HI = 0;
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Tab64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Tab32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabI { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabF { float v[]; };
#define TAB (uint64_t(TAB_LO) | uint64_t(TAB_HI) << 32)
"));
    let mut add = |name: &str, ty: &str, v: Vec<u8>| { g += &format!("#define {name} {ty}(TAB + {}ul).v\n", b.len()); b.extend(v) };
    let le64 = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    add("iq2xs_grid", "Tab64", le64(&IQ2XS_GRID));
    add("iq2xxs_grid", "Tab64", le64(&IQ2XXS_GRID));
    add("iq2s_grid", "Tab64", le64(&IQ2S_GRID));
    add("iq1s_grid", "Tab64", le64(&IQ1S_GRID));
    add("iq3xxs_grid", "Tab32", le32(&IQ3XXS_GRID));
    add("iq3s_grid", "Tab32", le32(&IQ3S_GRID));
    add("ksigns_iq2xs", "Tab32", le32(&KSIGNS_IQ2XS.map(u32::from)));
    add("kvalues_iq4nl", "TabI", KVALUES_IQ4NL.iter().flat_map(|&x| i32::from(x).to_le_bytes()).collect());
    add("tq_lut", "TabF", crate::quant::TQ_LUT.iter().flatten().flat_map(|x| x.to_le_bytes()).collect());
    // Pre-packed 2-bit-per-trit IQ1_S/IQ1_M grid (1024 x u32 = 4 KB) so moe_gemv_iq8 loads it with 4 coalesced u32 reads.
    let iq1s_packed: Vec<u32> = IQ1S_GRID.chunks_exact(2).map(|pair| {
        let pack8 = |v: u64| -> u32 {
            let mut p = 0u32;
            for j in 0..8 {
                p |= ((((v >> (8 * j)) & 0xFF) as u32).wrapping_add(1) & 3) << (2 * j);
            }
            p
        };
        pack8(pair[0]) | (pack8(pair[1]) << 16)
    }).collect();
    add("iq1s_packed", "Tab32", le32(&iq1s_packed));
    (b, g)
}

/// Memory types to allocate from, in order of preference (`Inner::buffer`). Flags: 1 device-local, 2 host-visible,
/// 4 host-coherent, 8 host-cached.
const DEVICE: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(1)];
/// Host memory: cached if possible, as CUDA's pinned memory (host reads of uncached memory are slow).
const HOST: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];
/// Device memory the host maps through the PCIe BAR, for the CPU expert mailbox. A kernel polling host memory for the
/// worker's answer can keep reading a stale copy (in L2 on NVIDIA) for hundreds of milliseconds, even with an acquire
/// load; device memory written through the BAR is seen at once. Host reads of it are uncached and slow.
const BAR: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe),
    vk::MemoryPropertyFlags::from_raw(6)];
/// `BAR` with VK_AMD_device_coherent_memory: AMD's GPU caches device memory without seeing host writes through the
/// BAR (and holds its own writes from the host), so the mailbox is memory the GPU does not cache (flags 0x40, 0x80).
const BAR_AMD: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xc7), vk::MemoryPropertyFlags::from_raw(0xc6),
    vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];

/// A tuning flag the user can force: `NAME=1` / `NAME=0` overrides the value picked from the device, unset keeps it.
fn tune_flag(name: &str, auto: bool) -> bool {
    match std::env::var(name).ok().as_deref() { Some("0") => false, Some(_) => true, None => auto }
}

/// How long a waiting submit polls its fence before it sleeps in the driver.
const SPIN: std::time::Duration = std::time::Duration::from_micros(300);
/// How long the host waits for a submission before it tells MoE combines still waiting for the CPU worker to give up
/// (err[2], see `Inner::submit`).
const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(1);

/// Bytes of the quantized-x scratch buffer.
const XQ: usize = 4 << 20;

struct Inner {
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    /// A transfer-only queue (copy engines) for the copies inside `beside`, unless STRATA_VK_NO_TQ; its family and
    /// the compute family, which every buffer is shared between.
    tq: Option<vk::Queue>,
    qfs: [u32; 2],
    /// Timeline semaphores signalled by each compute submit (`State::cval`) and transfer submit (`State::tval`).
    csem: vk::Semaphore,
    tsem: vk::Semaphore,
    mem: vk::PhysicalDeviceMemoryProperties,
    budget: bool,
    /// Device-local bytes freed in the last second: RADV's budget counts them as used until the kernel releases them
    /// (up to half a second later, measured on gfx1201), so `mem_info` adds them back, as the HIP backend does.
    freed: crate::hip::RecentFrees,
    /// `--vram-margin` in bytes (`Backend::set_vram_margin`): device-local VRAM `alloc` keeps free. 0: no floor.
    margin: std::sync::atomic::AtomicUsize,
    /// Integrated GPU (APU sharing unified system LPDDR memory between device and host heaps).
    igpu: bool,
    /// The device runs fixed 64-lane subgroups, split into logical 32-lane warps.
    wave64: bool,
    /// Use double-precision quantizer reciprocals (`RCP_D`, spec constant 13) on AMD devices even in wave32.
    rcp_d: bool,
    /// deltanet: 4-float chunks of a state row per lane (4; 2 on Intel: fewer registers per lane).
    delta_nc: u32,
    /// gemm_raw runs `gemmi_mm` / `gemm_f_mm` (small per-invocation tile, any subgroup size) instead of gemmi_dp / gemm_f_dp; STRATA_VK_MM overrides.
    mm: bool,
    /// Subgroup size of gemmi_mm / gemm_f_mm (they use no subgroup operation).
    mm_sg: u32,
    /// deltanet subgroup size (32, or 16 on Intel; the kernel needs dk / (4 NC) lanes at most).
    delta_sg: u32,
    /// AMD RDNA3 / RDNA3.5 (gfx11xx) or iGPU whose small L2 cache hurts from next-layer MoE prefetch.
    gfx11: bool,
    /// gemv_q: a matrix with fewer rows than this many workgroups (rows / 8) splits each row over several subgroups
    /// (0 = never, except on Intel: 128).
    gemv_wgs: u32,
    /// moe_gemv_q: rows-per-warp numerator (`rpw = (moe_rpw_num / cols).clamp(1, 32)`) for multi-token `max_nm > 1`
    /// dispatches (default 8192; 0 falls back to 1). Cached at init to avoid per-dispatch env lookups.
    moe_rpw_num: usize,
    /// True when STRATA_VK_MOE_RPW_NUM was explicitly set by the user (overrides per-kernel RDNA2 defaults).
    moe_rpw_custom: bool,
    /// Discrete AMD RDNA2 (RX 6000 / W6000 / gfx103x).
    rdna2: bool,
    /// The device has (and the kernels use) shaderFloat64; without it the `SPV_NOFP64` variants run.
    fp64: bool,
    /// Decode attention never switches to its long-context kernel (attn_decode_gqa): the AMD proprietary driver gives
    /// NaN from it on Vega. AMD devices off RADV, unless STRATA_ATT_GQA_MIN is set.
    gqa1: bool,
    /// VK_KHR_cooperative_matrix with the 16 x 16 x 16 f16 / f32 shape is enabled (`gemm_f`, `attn_prefill`).
    coop: bool,
    /// Without cooperative matrices: run the tiled `attn_prefill_tile` (one KV-head tile shared by 32 query/head tasks)
    /// when the device allows it. STRATA_VK_DP_OLD=1 keeps the older per-query `attn_prefill_dp`.
    dp_tile: bool,
    /// Int8 cooperative matrix K-dimension (`32` for NVIDIA `16x16x32`, `16` for AMD RDNA3/3.5 `16x16x16`, `0` = off).
    coop_i8: u32,
    /// Without int8 cooperative matrices, GEMMs of quantized weights run as gemmi_dp (int8 dot products), else as
    /// gemm_f_dp (`gemm_raw`): false without hardware int8 dot products, except on RADV.
    dp4: bool,
    /// VK_AMD_device_coherent_memory is enabled (the mailbox uses `BAR_AMD`).
    amd_coherent: bool,
    /// An AMD GPU without it: the CPU expert mailbox cannot work (the GPU caches it), so a timeout names the fix.
    amd_plain: bool,
    /// VK_EXT_conditional_rendering, unless STRATA_VK_NO_COND or its self-test failed: a MoE combine whose wait for
    /// the CPU worker gave up skips the rest of the submission (`skip_rest`), and the host finishes the forward.
    cr: Option<ash::ext::conditional_rendering::Device>,
    /// Specialization constant 0 of kernels that quantize x: llama.cpp q8_K numerics (`--llama-numerics`).
    llama: u32,
    /// Specialization constants 15 and 16 of every kernel: independent K and V cache modes
    /// (0 = f16, 1 = q8, 2 = q4, 3 = q2, 4 = turbo4, 5 = turbo3, 6 = turbo2).
    kv_k_mode: u32,
    kv_v_mode: u32,
    /// `maxComputeSharedMemorySize` of the device (or STRATA_VK_SMEM_LIMIT, a test hook): no pipeline may need more
    /// `Workgroup` bytes than this (`Vk::pipeline`), or the driver accepts it and faults at dispatch (Xid 13 on Volta).
    smem_limit: u32,
    /// Nanoseconds per GPU timestamp tick (`VkPhysicalDeviceLimits::timestampPeriod`).
    ts_period: f32,
    /// STRATA_VK_STATS: print the driver's statistics (registers, ...) of each pipeline as it is created.
    stats: bool,
    /// The one pipeline layout: a 128-byte push constant range (the Vulkan minimum), no descriptor sets.
    layout: vk::PipelineLayout,
    st: Mutex<State>,
}

struct State {
    /// Command buffers for ops outside graphs, recycled after each wait.
    pool: vk::CommandPool,
    spare: Vec<vk::CommandBuffer>,
    /// Submitted since the last wait.
    used: Vec<vk::CommandBuffer>,
    /// Closed command buffers and graph replays queued in execution order for the next `submit`.
    queued: Vec<vk::CommandBuffer>,
    /// The open command buffer.
    cur: Option<vk::CommandBuffer>,
    /// The command buffer with conditional rendering on (`cond_on`), ended before the buffer is.
    cond: Option<vk::CommandBuffer>,
    /// Conditional rendering failed the self-test in `Vk::new`: not used.
    no_cond: bool,
    /// Set by `skip_rest` when a non-fast-path MoE combine (`mb != 0`) uses conditional rendering.
    need_cond: bool,
    /// A MoE combine gave up waiting for the CPU worker since the last `stalled` (see `Backend::stalled`).
    stalled: bool,
    /// Work was submitted since the last wait.
    busy: bool,
    /// Graph command buffers, kept for the backend's life.
    gpool: vk::CommandPool,
    graphs: HashMap<u64, vk::CommandBuffer>,
    /// The graph being recorded; ops go there instead of `cur`.
    rec: Option<vk::CommandBuffer>,
    /// Inside `batch`: dispatches get no barrier after them (except quant_xq, read by the GEMV after it). quant_xq
    /// output has one scratch buffer, so at most one GEMV in a batch may quantize its own input.
    batch: bool,
    /// Inside `beside` (with a transfer queue): staged copies go to `tcur` on the transfer queue, after the compute
    /// submit `bwait` (the work before `beside`).
    beside: bool,
    tpool: vk::CommandPool,
    tcur: Option<vk::CommandBuffer>,
    tspare: Vec<vk::CommandBuffer>,
    tused: Vec<vk::CommandBuffer>,
    /// Bytes copied in `tcur`, from `staging` at `tstart` on.
    tbytes: usize,
    tstart: usize,
    /// Submitted transfer command buffers that may still read `staging`: (start, end, `tsem` value when done). The
    /// copies inside `beside` use `staging` as a ring, waiting only for these; `cstaged`: a compute-queue copy reads
    /// it too (until the next wait).
    tring: std::collections::VecDeque<(usize, usize, u64)>,
    cstaged: bool,
    /// Last values signalled on `csem` and `tsem`; `bwait` as above; the next compute submit waits for `tsem` to
    /// reach `twait` (0: no wait).
    cval: u64,
    tval: u64,
    bwait: u64,
    twait: u64,
    /// `tval` after the last `beside`: the compute submit after the next `beside` waits for it.
    tlag: u64,
    /// `tval` after the last `copy_beside` / `copy_independent`: `copy_join` folds it into `twait`.
    cwait: u64,
    pipes: HashMap<(&'static str, Vec<u32>), vk::Pipeline>,
    fence: vk::Fence,
    staging: (vk::Buffer, vk::DeviceMemory),
    /// Mapped `staging` (a pointer kept as an integer so the state is `Send`).
    map: usize,
    /// Bytes of `staging` that queued host-to-device copies still read; freed by the next wait.
    staged: usize,
    /// `open_cb` calls; `copied` holds its value after the last staged copy and the staged bytes in `cur` not yet
    /// submitted, so `htod` knows when `cur` holds nothing but its own copies.
    ops: usize,
    copied: (usize, usize),
    /// Live buffers by start address: (buffer, bytes).
    bufs: BTreeMap<u64, (vk::Buffer, usize)>,
    /// Host-mapped words: the error that `moe_combine` sets when it gives up waiting for the CPU worker, then the
    /// polls the combines spent waiting since the last wait here (see mb_wait.glsl). Buffer, memory, host pointer,
    /// device address.
    err: (vk::Buffer, vk::DeviceMemory, usize, u64),
    /// Device-local scratch (512 B) for compacted unique MoE expert ids, slot bitmasks, and VkDispatchIndirectCommand args.
    moe_ind: (vk::Buffer, vk::DeviceMemory, u64),
    /// STRATA_VK_PROF: timestamps before and after each dispatch outside graphs (its own time, without the copies and
    /// waits before it), names in order, and per-name totals (ns, calls)
    /// printed on drop.
    prof: Option<(vk::QueryPool, Vec<String>, HashMap<String, (u64, usize)>)>,
    /// The prefill position last read from a `step` buffer, and that buffer's address. A host copy into the buffer
    /// clears it, so a chunk reads it once, not once per layer.
    step_pos: Option<(u64, usize)>,
}

/// Owner of one `Buf`: the buffer and its memory, freed on drop.
struct Mem { vk: Arc<Inner>, buf: vk::Buffer, mem: vk::DeviceMemory, addr: u64, device_bytes: usize }

impl Drop for Mem {
    fn drop(&mut self) {
        let mut st = self.vk.st();
        let _ = self.vk.flush(&mut st); // queued work may still use the buffer
        st.bufs.remove(&self.addr);
        // Host buffers are mapped in `buf` (`device_bytes` 0): unmapping precedes the free.
        if self.device_bytes == 0 { unsafe { self.vk.dev.unmap_memory(self.mem) }; }
        unsafe { self.vk.dev.destroy_buffer(self.buf, None); self.vk.dev.free_memory(self.mem, None) }
        self.vk.freed.note(self.device_bytes);
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        let st = self.st.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, tot)) = &st.prof {
            let scale = self.ts_period as f64;
            let mut v: Vec<_> = tot.iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
            let all: f64 = v.iter().filter(|(k, _)| k.as_str() != "_barrier_gap").map(|x| x.1.0 as f64 * scale).sum();
            eprintln!("vulkan prof (timestampPeriod = {:.2} ns, active kernel sum = {:.2} ms):", self.ts_period, all / 1e6);
            for (n, (ticks, c)) in v {
                let ns = *ticks as f64 * scale;
                eprintln!("prof {n:24} {:9.2} ms {:5.1}% {c:7} calls {:8.2} us", ns / 1e6, ns * 100.0 / all.max(1.0), ns / 1e3 / (*c).max(1) as f64);
            }
        }
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_buffer(st.staging.0, None);
            self.dev.free_memory(st.staging.1, None);
            self.dev.destroy_buffer(st.err.0, None);
            self.dev.free_memory(st.err.1, None);
            self.dev.destroy_buffer(st.moe_ind.0, None);
            self.dev.free_memory(st.moe_ind.1, None);
            if let Some((qp, ..)) = &st.prof { self.dev.destroy_query_pool(*qp, None) }
            self.dev.destroy_fence(st.fence, None);
            self.dev.destroy_command_pool(st.pool, None);
            self.dev.destroy_command_pool(st.gpool, None);
            self.dev.destroy_command_pool(st.tpool, None);
            self.dev.destroy_semaphore(self.csem, None);
            self.dev.destroy_semaphore(self.tsem, None);
            for &p in st.pipes.values() { self.dev.destroy_pipeline(p, None) }
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Why `pd` cannot run the kernels, if it cannot.
fn unusable(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<String> {
    let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut p11);
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let p = p2.properties;
    if p.device_type == vk::PhysicalDeviceType::CPU { return Some("a CPU device".into()); }
    if p.api_version < vk::API_VERSION_1_3 { return Some("Vulkan 1.3 is needed".into()); }
    if !((sg.min_subgroup_size..=sg.max_subgroup_size).contains(&32) && sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE))
        && !(sg.min_subgroup_size == 64 && sg.max_subgroup_size == 64 && p11.subgroup_size == 64) {
        return Some(format!("subgroup size 32 or fixed size 64 is needed (it has {}-{})", sg.min_subgroup_size, sg.max_subgroup_size));
    }
    let ops = vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE;
    if !p11.subgroup_supported_operations.contains(ops) || !p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Some("subgroup arithmetic and shuffle in compute shaders are needed".into());
    }
    let (mut f11, mut f12, mut f13) = Default::default();
    let mut f = features(&mut f11, &mut f12, &mut f13);
    unsafe { instance.get_physical_device_features2(pd, &mut f) };
    let (int16, int64) = (f.features.shader_int16, f.features.shader_int64);
    let missing: Vec<_> = [
        ("shaderInt16", int16), ("shaderInt64", int64), ("storageBuffer16BitAccess", f11.storage_buffer16_bit_access),
        ("bufferDeviceAddress", f12.buffer_device_address), ("storageBuffer8BitAccess", f12.storage_buffer8_bit_access),
        ("shaderInt8", f12.shader_int8), ("shaderFloat16", f12.shader_float16), ("vulkanMemoryModel", f12.vulkan_memory_model),
        ("vulkanMemoryModelDeviceScope", f12.vulkan_memory_model_device_scope),
        ("subgroupSizeControl", f13.subgroup_size_control), ("computeFullSubgroups", f13.compute_full_subgroups),
        ("shaderIntegerDotProduct", f13.shader_integer_dot_product),
    ].into_iter().filter(|f| f.1 == vk::FALSE).map(|f| f.0).collect();
    (!missing.is_empty()).then(|| format!("missing {}", missing.join(", ")))
}

/// Feature chain for querying (all false) or enabling (filled by the caller).
fn features<'a>(f11: &'a mut vk::PhysicalDeviceVulkan11Features<'static>, f12: &'a mut vk::PhysicalDeviceVulkan12Features<'static>,
                f13: &'a mut vk::PhysicalDeviceVulkan13Features<'static>) -> vk::PhysicalDeviceFeatures2<'a> {
    vk::PhysicalDeviceFeatures2::default().push_next(f11).push_next(f12).push_next(f13)
}

impl Vk {
    /// The usable GPU with index `device` (`backend::device_order`). Fails with "Vulkan init" (and the reasons) when there is none.
    pub fn new(device: usize) -> anyhow::Result<Vk> {
        Self::new_kv(device, crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode())
    }
    fn new_kv(device: usize, kv_k_mode: u32, kv_v_mode: u32) -> anyhow::Result<Vk> {
        ensure!(!(kv_k_mode.max(kv_v_mode) > 0 && crate::cuda::llama_numerics()), "--kv q8/q4/turbo* does not combine with --llama-numerics (its attention reads f16 KV)");
        // RADV hides VK_AMD_device_coherent_memory on RDNA4 (RX 9000) unless this driconf option is set, and without
        // it the GPU caches the CPU expert mailbox: MoE combines miss the worker's answer and wait until they give up.
        // Mesa reads the option from the environment when the device is created; other drivers ignore it.
        if std::env::var_os("radv_device_coherent_memory").is_none() { unsafe { std::env::set_var("radv_device_coherent_memory", "true") } }
        let entry = unsafe { ash::Entry::load() }.context("Vulkan init")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
            .context("Vulkan init")?;
        let mut usable = vec![];
        let mut why = vec![];
        for pd in unsafe { instance.enumerate_physical_devices() }.unwrap_or_default() {
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let name = p.device_name_as_c_str().map_or("?".into(), |s| s.to_string_lossy().into_owned());
            match unusable(&instance, pd) { None => usable.push((pd, name, p.device_type)), Some(w) => why.push(format!("{name}: {w}")) }
        }
        // Discrete GPUs first (stable), so device 0 is the dedicated card, not an integrated GPU that comes first in the driver's list.
        usable.sort_by_key(|u| match u.2 { vk::PhysicalDeviceType::DISCRETE_GPU => 0, vk::PhysicalDeviceType::INTEGRATED_GPU => 1, _ => 2 });
        let usable: Vec<_> = usable.into_iter().map(|u| (u.0, u.1)).collect();
        // `device` counts as CUDA does where CUDA knows the cards, so that an index is the same card on both backends:
        // CUDA puts the fastest card first and Vulkan does not, so device 1 of a run that fell back from CUDA to
        // Vulkan for that device only was the card device 0 already ran on.
        let ids: Vec<_> = usable.iter().map(|u| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            unsafe { instance.get_physical_device_properties2(u.0, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id)) };
            id.device_uuid
        }).collect();
        let pick = crate::backend::device_order(&crate::cuda::device_uuids(), &ids).get(device).copied().flatten();
        let Some((pd, name)) = pick.map(|i| usable[i].clone()) else {
            unsafe { instance.destroy_instance(None) };
            return Err(anyhow!("no usable Vulkan device {device} ({} usable; {})", usable.len(), why.join("; "))).context("Vulkan init");
        };
        crate::say!("vulkan device {device}: {name}");
        // ponytail: the instance leaks if device setup below fails; it is a one-time startup error.
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sg)) };
        let wave64 = sg.min_subgroup_size == 64;
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) }.iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).context("no compute queue")? as u32;
        let dexts = unsafe { instance.enumerate_device_extension_properties(pd) }?;
        let has = |n: &std::ffi::CStr| dexts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let budget = has(ash::ext::memory_budget::NAME);
        let mut exts = if budget { vec![ash::ext::memory_budget::NAME.as_ptr()] } else { vec![] };
        // 16 x 16 x 16 f16 products summed in f32 and 16 x 16 x 32 int8 ones summed in int32, per subgroup: the
        // mma.sync shapes of the CUDA kernels.
        // AMD RDNA has the f16 shape but int8 only as 16 x 16 x 16, so its gemmi runs without them.
        let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        let props = if has(ash::khr::cooperative_matrix::NAME) { unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
            .unwrap_or_default() } else { vec![] };
        let shape = |k, ab, cr| props.iter().any(|c| (c.m_size, c.n_size, c.k_size) == (16, 16, k) && c.scope == vk::ScopeKHR::SUBGROUP
            && c.a_type == ab && c.b_type == ab && c.c_type == cr && c.result_type == cr);
        let dev_props = unsafe { instance.get_physical_device_properties(pd) };
        let limits = dev_props.limits;
        let igpu = dev_props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let name_up = name.to_ascii_uppercase();
        // AMD RDNA2 (RX 6xxx / W6xxx / gfx103x) has no hardware WMMA; AMD's driver emulates VK_KHR_cooperative_matrix
        // in software (~13x slower), so disable coop & conditional rendering by default on RDNA2 (override with =0).
        let rdna2 = dev_props.vendor_id == 0x1002 && !igpu
            && ["RX 6", "W6", "GFX103", "NAVI2", "V620"].iter().any(|k| name_up.contains(k));
        let no_coop_env = std::env::var("STRATA_VK_NO_COOP").ok();
        let coop = !wave64 && shape(16, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32)
            && match no_coop_env.as_deref() { Some("0") => true, Some(_) => false, None => !rdna2 };
        let coop_i8 = if !coop || std::env::var_os("STRATA_VK_NO_COOP_I8").is_some() { 0 }
            else if shape(32, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 32 }
            else if shape(16, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 16 }
            else { 0 };
        // Without int8 cooperative matrices the int8 GEMM (gemmi_dp) sums with dotPacked4x8EXT. A device without a
        // 4 x int8 dot instruction (Vega 10 / gfx900: it came with gfx906) has the driver emulate it. The AMD
        // proprietary driver does that so slowly that its float GEMM is 11x faster there (issue #133: prefill 30 vs
        // 340 tok/s on a Vega 56), so gemm_raw takes gemm_f_dp, as llama.cpp does. RADV keeps gemmi_dp there, as before
        // 1.4.2: since gemm_f_dp became the default, a Vega 64 hangs in long agentic runs (issue #148). STRATA_VK_DP4=0
        // or 1 overrides the choice.
        let mut idp = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut idp).push_next(&mut drv)) };
        let dp4 = match std::env::var("STRATA_VK_DP4").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => idp.integer_dot_product4x8_bit_packed_signed_accelerated != 0 || drv.driver_id == vk::DriverId::MESA_RADV,
        };
        // shaderFloat64: the kernels that use double have FP64-free variants (`SPV_NOFP64`), taken when the device has none
        // (Intel Arc) or with STRATA_VK_NO_FP64 set, to try them on a device that does.
        let fp64 = std::env::var_os("STRATA_VK_NO_FP64").is_none() && {
            let mut f = vk::PhysicalDeviceFeatures2::default();
            unsafe { instance.get_physical_device_features2(pd, &mut f) };
            f.features.shader_float64 == vk::TRUE
        };
        let gfx11 = dev_props.vendor_id == 0x1002 && (igpu || (coop && coop_i8 != 32)
            || ["GFX11", "STRIX", "PHOENIX", "KRACKAN", "NAVI3", "RADEON 8", "RADEON 7", "RX 7"]
                .iter().any(|k| name_up.contains(k)));
        let dp_tile = !coop && limits.max_compute_work_group_invocations >= 1024 && limits.max_compute_shared_memory_size >= 32 << 10
            && std::env::var_os("STRATA_VK_DP_OLD").is_none();
        if coop { exts.push(ash::khr::cooperative_matrix::NAME.as_ptr()) }
        let mut fdc = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default();
        let amd_coherent = has(ash::amd::device_coherent_memory::NAME) && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fdc)) };
            fdc.device_coherent_memory == vk::TRUE
        };
        if amd_coherent { exts.push(ash::amd::device_coherent_memory::NAME.as_ptr()) }
        let amd_plain = !amd_coherent && dev_props.vendor_id == 0x1002;
        if amd_plain { crate::say!("warning: this AMD GPU has no VK_AMD_device_coherent_memory; experts on the CPU will make decode slow (the GPU \
            does not see the CPU worker's answers in time)"); }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let no_cond_env = std::env::var("STRATA_VK_NO_COND").ok();
        let cond = has(ash::ext::conditional_rendering::NAME)
            && match no_cond_env.as_deref() { Some("0") => true, Some(_) => false, None => !rdna2 }
            && {
                unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fcr)) };
                fcr.conditional_rendering == vk::TRUE
            };
        if cond { exts.push(ash::ext::conditional_rendering::NAME.as_ptr()) }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let stats = std::env::var_os("STRATA_VK_STATS").is_some() && has(ash::khr::pipeline_executable_properties::NAME);
        if stats { exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr()) }
        let mut fstats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut fcoop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true)
            .storage_buffer8_bit_access(true).timeline_semaphore(true).shader_int8(true).shader_float16(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true)
            .shader_integer_dot_product(true);
        let mut f = features(&mut f11, &mut f12, &mut f13);
        f.features.shader_int16 = vk::TRUE;
        f.features.shader_int64 = vk::TRUE;
        f.features.shader_float64 = if fp64 { vk::TRUE } else { vk::FALSE };
        if coop { f = f.push_next(&mut fcoop) }
        if stats { f = f.push_next(&mut fstats) }
        if amd_coherent { f = f.push_next(&mut fdc) }
        if cond { f = f.push_next(&mut fcr) }
        let prio = [1.0];
        let tf = unsafe { instance.get_physical_device_queue_family_properties(pd) }.iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER) && !q.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .filter(|_| std::env::var_os("STRATA_VK_NO_TQ").is_none()).map(|i| i as u32);
        // STRATA_VK_PRIORITY=low|medium|high: the compute queue's global priority, so a desktop on the same GPU stays
        // smooth (low). Without the driver extension it is ignored with a warning.
        let gp = std::env::var("STRATA_VK_PRIORITY").ok().and_then(|v| match v.as_str() {
            "low" => Some(vk::QueueGlobalPriorityKHR::LOW),
            "medium" => Some(vk::QueueGlobalPriorityKHR::MEDIUM),
            "high" => Some(vk::QueueGlobalPriorityKHR::HIGH),
            _ => { crate::say!("warning: STRATA_VK_PRIORITY={v} is not low, medium or high; ignored"); None }
        });
        let gp_ext = [ash::khr::global_priority::NAME, ash::ext::global_priority::NAME].into_iter().find(|n| has(n));
        if gp.is_some() && gp_ext.is_none() { crate::say!("warning: this driver has no queue priorities; STRATA_VK_PRIORITY ignored"); }
        let gp = gp.filter(|_| gp_ext.is_some());
        let mut gpi = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(gp.unwrap_or(vk::QueueGlobalPriorityKHR::MEDIUM));
        let mut qi: Vec<_> = [qf].into_iter().chain(tf).map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
        let base_exts = exts.len();
        if let (Some(_), Some(n)) = (gp, gp_ext) { qi[0] = qi[0].push_next(&mut gpi); exts.push(n.as_ptr()); }
        let mut dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
            .enabled_extension_names(&exts).push_next(&mut f), None) };
        if gp.is_some() && dev.is_err() {
            // High priority may need privileges (VK_ERROR_NOT_PERMITTED): the default queue then.
            crate::say!("warning: the driver refused STRATA_VK_PRIORITY ({:?}); default priority", dev.as_ref().err().unwrap());
            qi[0] = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio);
            exts.truncate(base_exts);
            dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
                .enabled_extension_names(&exts).push_next(&mut f), None) };
        }
        let dev = dev.with_context(|| format!("create device {name}"))?;
        let queue = unsafe { dev.get_device_queue(qf, 0) };
        let tq = tf.map(|f| unsafe { dev.get_device_queue(f, 0) });
        let tpool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(tf.unwrap_or(qf)), None) }?;
        let mut sti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let csem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let tsem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        // Workgroup shared memory of a pipeline may not exceed this. Volta has 48 KB: gemmi_dp's KS = 16
        // specialization needs exactly 49152 (the 49168-byte request of the pre-fix gemmi_dp crossed it and lost the
        // device with Xid 13). STRATA_VK_SMEM_LIMIT pretends the device reports another value, so a test can exercise
        // the refusal without a doctored shader.
        let mut smem_limit = unsafe { instance.get_physical_device_properties(pd) }.limits.max_compute_shared_memory_size;
        // The AMD proprietary driver on Windows reports 32768 on RDNA3/4 cards (cooperative matrices) and on GCN (Vega,
        // issue #133), which really have 64 KB (issue #20; vulkaninfo agrees with the driver, Linux RADV reports 65536).
        // No kernel needs more than 49152.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        if drv.driver_id == vk::DriverId::AMD_PROPRIETARY && smem_limit == 32768 { smem_limit = 49152; }
        if let Ok(v) = std::env::var("STRATA_VK_SMEM_LIMIT") { smem_limit = v.parse().context("STRATA_VK_SMEM_LIMIT")?; }
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(qf);
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let gpool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None) }?;
        let st = State { pool, spare: vec![], used: vec![], queued: vec![], cur: None, cond: None, no_cond: false, need_cond: false, stalled: false, busy: false, gpool, graphs: HashMap::new(), rec: None, batch: false, beside: false, tpool, tcur: None,
            tspare: vec![], tused: vec![], tbytes: 0, tstart: 0, tring: Default::default(), cstaged: false, cval: 0, tval: 0, bwait: 0, twait: 0, tlag: 0, cwait: 0,
            pipes: HashMap::new(), fence, staging: Default::default(), map: 0, staged: 0, ops: 0, copied: (0, 0), bufs: BTreeMap::new(), err: Default::default(), moe_ind: Default::default(),
            prof: if std::env::var_os("STRATA_VK_PROF").is_some() { Some((unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(65536), None) }?, vec![], HashMap::new())) } else { None }, step_pos: None };
        let cr = cond.then(|| ash::ext::conditional_rendering::Device::new(&instance, &dev));
        let ts_period = limits.timestamp_period;
        let rcp_d = dev_props.vendor_id == 0x1002;
        let intel = dev_props.vendor_id == 0x8086;
        let gemv_wgs = std::env::var("STRATA_VK_GEMV_WGS").ok().and_then(|v| v.parse().ok())
            .unwrap_or(if intel { 128 } else if rdna2 { 80 } else { 0 });
        let mm = tune_flag("STRATA_VK_MM", intel) && limits.max_compute_work_group_invocations >= 512;
        let has_sg = |n: u32| (sg.min_subgroup_size..=sg.max_subgroup_size).contains(&n);
        let mm_sg = if intel && sg.min_subgroup_size <= 8 { 8 } else { 32 };  // Intel: the smallest size, as llama.cpp
        let delta_sg = if intel && has_sg(16) { 16 } else { 32 };  // Intel Xe spills at SIMD32 (as llama.cpp's gated delta net scan notes)
        let delta_nc = if intel || rdna2 { 2 } else { 4 };  // Intel & RDNA2: 2 cuts VGPRs ~3x and doubles WGs
        let moe_rpw_env = std::env::var("STRATA_VK_MOE_RPW_NUM").ok().and_then(|v| v.parse().ok());
        let moe_rpw_custom = moe_rpw_env.is_some();
        let moe_rpw_num = moe_rpw_env.unwrap_or(if rdna2 { 24576 } else { 8192 });
        // Vega (wave64) on AMD's proprietary driver produced NaN in grouped decode attention (attn_decode_gqa);
        // RDNA2+ wave32 is clean, so only wave64 off-RADV stays pinned to one-head-per-block unless overridden.
        let gqa1 = rcp_d && wave64 && drv.driver_id != vk::DriverId::MESA_RADV && std::env::var_os("STRATA_ATT_GQA_MIN").is_none();
        let inner = Inner { _entry: entry, instance, pd, dev, queue, tq, qfs: [qf, tf.unwrap_or(qf)], csem, tsem, mem, budget, freed: Default::default(), margin: Default::default(), igpu, gfx11, wave64, rcp_d, delta_nc, mm, mm_sg, delta_sg, gemv_wgs, moe_rpw_num, moe_rpw_custom, rdna2, fp64, gqa1, coop, dp_tile, coop_i8, dp4, amd_coherent, amd_plain, cr, llama: crate::cuda::llama_numerics() as u32, kv_k_mode, kv_v_mode, smem_limit, ts_period, stats, layout, st: Mutex::new(st) };
        let staging = inner.buffer(STAGING, HOST)?;
        let map = unsafe { inner.dev.map_memory(staging.1, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
        let mut st = inner.st();
        st.staging = staging;
        st.map = map? as usize;
        // In mailbox memory: the GPU must see the host's give-up word (err[2]) at once, as it sees the worker's answers.
        let (b, m) = inner.buffer(12, if inner.amd_coherent { BAR_AMD } else { BAR })?;
        let p = unsafe { inner.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
        unsafe { (p as *mut [u32; 3]).write_volatile([0, 0, 0]) };
        st.err = (b, m, p as usize, unsafe { inner.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) });
        let (ib, im) = inner.buffer(512, DEVICE)?;
        st.moe_ind = (ib, im, unsafe { inner.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(ib)) });
        drop(st);
        let mut v = Vk(
            Arc::new(inner),
            Buf::new(0, 0, ()),
            Buf::new(0, 0, ()),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
        );
        v.1 = v.buf(XQ, DEVICE)?.0;
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        let t = iq_tables().0;
        v.2 = v.alloc(t.len())?;
        v.htod(&t, &v.2, 0)?;
        if v.0.cr.is_some() && !v.cond_test()? {
            v.0.st().no_cond = true;
            crate::say!("note: Vulkan conditional rendering failed its self-test; a CPU expert worker that is slow on \
                a layer will be an error");
        }
        // One line with what the device has, so a pasted bug report shows it.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { v.0.instance.get_physical_device_properties2(v.0.pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        let s = |c: &[std::ffi::c_char]| unsafe { std::ffi::CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
        let yn = |b: bool| if b { "yes" } else { "no" };
        let amd = if v.0.amd_plain || v.0.amd_coherent { format!(", device-coherent memory {}", yn(v.0.amd_coherent)) } else { String::new() };
        let i8_s = match v.0.coop_i8 { 32 => "yes (16x16x32)", 16 => "yes (16x16x16)", _ => "no" };
        let igpu_s = if v.0.igpu { ", iGPU unified" } else { "" };
        crate::detail!("vulkan: {name} ({} {}){amd}{igpu_s}, cooperative matrix f16 {} int8 {i8_s}, int8 dot product {}, conditional rendering {}, maxComputeSharedMemorySize {}",
            s(&drv.driver_name), s(&drv.driver_info), yn(v.0.coop), yn(v.0.dp4), yn(v.0.cr.is_some() && !v.0.st().no_cond), v.0.smem_limit);
        if !v.0.coop { crate::detail!("vulkan: prefill attention: {} (no cooperative matrices)", if v.0.dp_tile { "tiled" } else { "per-query" }); }
        Ok(v)
    }

    /// Whether conditional rendering skips dispatches after a nonzero error word and runs them after a zero one.
    fn cond_test(&self) -> anyhow::Result<bool> {
        let (mk, p) = self.buf(16, HOST)?;
        let p = p.cast::<f32>();
        unsafe { p.write_volatile(1.0) };
        let (one, err) = (mk.addr(), self.0.st().err.3);
        self.add(err, one, 1)?;  // err = bits of 1.0, nonzero
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 4, one, 1)?;
        self.sync()?;
        let stalled = self.stalled();
        let skipped = unsafe { p.add(1).read_volatile() } == 0.0 && stalled;
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 8, one, 1)?;
        self.sync()?;
        Ok(skipped && unsafe { p.add(2).read_volatile() } == 1.0 && !self.stalled())
    }
}

impl Inner {
    fn st(&self) -> MutexGuard<'_, State> { self.st.lock().unwrap_or_else(|e| e.into_inner()) }

    /// A buffer usable by kernels (device address) and copies, of at least `bytes`, in the first memory of `wants`
    /// (`DEVICE`, `HOST` or `BAR`) there is.
    fn buffer(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(vk::Buffer, vk::DeviceMemory)> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | if self.cr.is_some() { vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT } else { vk::BufferUsageFlags::empty() };
        let size = bytes.max(1).next_multiple_of(4) as u64;
        let mut bi = vk::BufferCreateInfo::default().size(size).usage(usage);
        if self.tq.is_some() { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.qfs); }
        let buf = unsafe { self.dev.create_buffer(&bi, None) }?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        // Memory the GPU does not cache (AMD flags 0xc0) only when asked for: it would be slow for anything else.
        let ok = |f: vk::MemoryPropertyFlags, want| f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty()
            && (!f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) || want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        // On an iGPU, device-local and GTT heaps live in the same LPDDR: fall back to HOST if DEVICE heap is full.
        let candidates: Vec<vk::MemoryPropertyFlags> = if wants == DEVICE && self.igpu {
            wants.iter().chain(HOST.iter()).copied().collect()
        } else {
            wants.to_vec()
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut last_err = anyhow::anyhow!("no matching memory type for {bytes} bytes");
        let mut mem_ok = None;
        'outer: for want in candidates {
            for i in 0..self.mem.memory_type_count {
                if req.memory_type_bits & (1 << i) != 0 && ok(self.mem.memory_types[i as usize].property_flags, want) {
                    match unsafe {
                        self.dev.allocate_memory(
                            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i).push_next(&mut flags),
                            None,
                        )
                    } {
                        Ok(m) => {
                            if bytes >= (32 << 20) && std::env::var_os("STRATA_VK_PROF_DETAIL").is_some() {
                                let mt = self.mem.memory_types[i as usize];
                                eprintln!("vk alloc {:6.1} MiB -> mem_type={i} heap={} flags={:?}", bytes as f64 / 1048576.0, mt.heap_index, mt.property_flags);
                            }
                            mem_ok = Some(m);
                            break 'outer;
                        }
                        Err(e) => last_err = anyhow::Error::from(e).context(format!("allocate {bytes} bytes")),
                    }
                }
            }
        }
        let mem = match mem_ok { Some(m) => m, None => { unsafe { self.dev.destroy_buffer(buf, None) }; return Err(last_err); } };
        unsafe { self.dev.bind_buffer_memory(buf, mem, 0) }?;
        Ok((buf, mem))
    }

    /// Where ops record: the graph being recorded, else the open command buffer.
    fn cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        match st.rec { Some(c) => Ok(c), None => self.open_cb(st) }
    }

    /// The open command buffer, begun if needed.
    fn open_cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        st.ops += 1;
        if let Some(c) = st.cur { return Ok(c); }
        let c = match st.spare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.pool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.cur = Some(c);
        if st.need_cond { self.cond_on(st, c); }
        Ok(c)
    }

    /// Orders everything recorded so far before what follows (`HOST`: also before host reads).
    fn barrier(&self, cb: vk::CommandBuffer, host: bool) {
        let all = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let (dst, dst_access) = if host { (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ) } else {
            (all, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
        };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access);
        unsafe { self.dev.cmd_pipeline_barrier(cb, all, dst, vk::DependencyFlags::empty(), &[m], &[], &[]) }
    }

    /// Orders shader writes before a subsequent indirect compute dispatch (`DRAW_INDIRECT` + `COMPUTE_SHADER`).
    fn barrier_indirect(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[m], &[], &[],
            );
        }
    }

    /// After a MoE combine that may give up waiting for the CPU worker: the dispatches `cb` records next run only
    /// while the error word is 0, so nothing after a combine that gave up runs until the host has seen it (no-op
    /// without conditional rendering). Every compute command buffer starts this way too, for the submissions after.
    fn skip_rest(&self, st: &mut State) -> anyhow::Result<()> {
        st.need_cond = true;
        let cb = self.cb(st)?;
        self.end_cond(st, cb);
        self.cond_on(st, cb);
        Ok(())
    }

    fn cond_on(&self, st: &mut State, cb: vk::CommandBuffer) {
        let Some(cr) = self.cr.as_ref().filter(|_| !st.no_cond) else { return };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT);
        unsafe {
            self.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(), &[m], &[], &[]);
            (cr.fp().cmd_begin_conditional_rendering_ext)(cb, &vk::ConditionalRenderingBeginInfoEXT::default().buffer(st.err.0)
                .flags(vk::ConditionalRenderingFlagsEXT::INVERTED));
        }
        st.cond = Some(cb);
    }

    /// End conditional rendering in `cb` if it is on there (before ending `cb`).
    fn end_cond(&self, st: &mut State, cb: vk::CommandBuffer) {
        if st.cond == Some(cb) {
            unsafe { (self.cr.as_ref().unwrap().fp().cmd_end_conditional_rendering_ext)(cb) };
            st.cond = None;
        }
    }

    /// Close `st.cur` if open and append it (plus `graph` if given) to `st.queued` in order.
    fn enqueue_cb(&self, st: &mut State, graph: Option<vk::CommandBuffer>) -> anyhow::Result<()> {
        if let Some(c) = st.cur.take() {
            st.copied.1 = 0;
            self.end_cond(st, c);
            unsafe { self.dev.end_command_buffer(c) }?;
            st.used.push(c);
            st.queued.push(c);
        }
        st.queued.extend(graph);
        Ok(())
    }

    /// Submit the open command buffer, then `graph`; with `wait`, wait for all submitted work.
    fn submit(&self, st: &mut State, graph: Option<vk::CommandBuffer>, wait: bool) -> anyhow::Result<()> {
        self.enqueue_cb(st, graph)?;
        let cbs = std::mem::take(&mut st.queued);
        if cbs.is_empty() && !(wait && st.busy) { return Ok(()); }
        let fence = if wait { st.fence } else { vk::Fence::null() };
        st.cval += 1;
        let (wv, sv, ws, ss, wst) = ([st.twait], [st.cval], [self.tsem], [self.csem], [vk::PipelineStageFlags::ALL_COMMANDS]);
        let n = (st.twait > 0) as usize;
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..n]).signal_semaphore_values(&sv);
        let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws[..n]).wait_dst_stage_mask(&wst[..n])
            .signal_semaphores(&ss).push_next(&mut tl);
        unsafe { self.dev.queue_submit(self.queue, &[si], fence) }?;
        st.twait = 0;
        st.busy = true;
        if wait {
            // A fence also covers every earlier submission on the queue; the transfer queue's copies are waited too.
            // A MoE combine waiting for the CPU worker gives up after SPINS polls, but a poll can be slow enough (RADV)
            // for that to outlast the driver's job timeout (amdgpu: 10 s, then the device is lost). So after GIVE_UP
            // the host raises err[2] and a waiting combine gives up within 256 polls. Without conditional rendering
            // giving up is an error, so only near the timeout.
            let e = st.err.2 as *mut u32;
            let give_up = if self.cr.is_some() && !st.no_cond { GIVE_UP } else { 8 * GIVE_UP };
            let t0 = std::time::Instant::now();
            // A short round trip (a matvec of one token) ends before a sleeping thread would wake: poll first.
            while t0.elapsed() < SPIN && !unsafe { self.dev.get_fence_status(st.fence) }? { std::hint::spin_loop(); }
            loop {
                match unsafe { self.dev.wait_for_fences(&[st.fence], true, 20_000_000) } {
                    Err(vk::Result::TIMEOUT) => if t0.elapsed() >= give_up && !e.is_null() { unsafe { e.add(2).write_volatile(1) } },
                    r => break r?,
                }
            }
            if !e.is_null() { unsafe { e.add(2).write_volatile(0) } }
            unsafe {
                self.dev.reset_fences(&[st.fence])?;
                self.dev.reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty())?;
                if st.tval > 0 {
                    self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[st.tval]), u64::MAX)?;
                    self.dev.reset_command_pool(st.tpool, vk::CommandPoolResetFlags::empty())?;
                    let t = std::mem::take(&mut st.tused);
                    st.tspare.extend(t);
                }
                st.tring.clear();
                st.cstaged = false;
                st.cwait = 0;
            }
            if let Some((qp, names, tot)) = &mut st.prof { if !names.is_empty() {
                let mut t = vec![0u64; 2 * names.len()];
                unsafe { self.dev.get_query_pool_results(*qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }?;
                for (i, n) in names.drain(..).enumerate() {
                    let e = tot.entry(n).or_default();
                    e.0 += t[2 * i + 1].saturating_sub(t[2 * i]);
                    e.1 += 1;
                    if i > 0 && t[2 * i] >= t[2 * i - 1] {
                        let g = tot.entry("_barrier_gap".to_string()).or_default();
                        g.0 += t[2 * i] - t[2 * i - 1];
                        g.1 += 1;
                    }
                }
            } }
            let used = std::mem::take(&mut st.used);
            st.spare.extend(used);
            st.busy = false;
            st.need_cond = false;
            st.staged = 0;
            if !e.is_null() { unsafe { e.add(1).write_volatile(0) }; }
            if !e.is_null() && unsafe { e.read_volatile() } != 0 {
                unsafe { e.write_volatile(0) };
                if self.cr.is_some() && !st.no_cond { st.stalled = true; return Ok(()); }
                anyhow::ensure!(!self.amd_plain, "moe_combine: the CPU expert worker did not answer in time. This AMD GPU \
                    has no VK_AMD_device_coherent_memory, which the CPU expert path needs; RADV hides it on RDNA4 \
                    (RX 9000) unless you set radv_device_coherent_memory=true in the environment");
                // Without conditional rendering the rest of the submission would run on a half-done layer.
                anyhow::bail!("moe_combine: the CPU expert worker did not answer in time, and without Vulkan conditional \
                    rendering the forward cannot resume");
            }
        }
        Ok(())
    }

    /// Submit and wait for everything queued.
    fn flush(&self, st: &mut State) -> anyhow::Result<()> {
        ensure!(st.rec.is_none(), "a host copy or sync while recording a graph");
        self.tsubmit(st)?;
        self.submit(st, None, true)
    }

    /// Submit the open transfer command buffer, after compute submit `bwait`.
    fn tsubmit(&self, st: &mut State) -> anyhow::Result<()> {
        let (Some(c), Some(q)) = (st.tcur.take(), self.tq) else { return Ok(()) };
        unsafe { self.dev.end_command_buffer(c) }?;
        st.tused.push(c);
        st.tval += 1;
        let (a, b, v) = (st.tstart, st.staged, st.tval);
        st.tring.push_back((a, b, v));
        st.tbytes = 0;
        let (wv, sv, ws, ss, wst) = ([st.bwait], [st.tval], [self.csem], [self.tsem], [vk::PipelineStageFlags::TRANSFER]);
        let nw = (st.bwait > 0) as usize;
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..nw]).signal_semaphore_values(&sv);
        let cs = [c];
        let si = vk::SubmitInfo::default().command_buffers(&cs).wait_semaphores(&ws[..nw]).wait_dst_stage_mask(&wst[..nw])
            .signal_semaphores(&ss).push_next(&mut tl);
        unsafe { self.dev.queue_submit(q, &[si], vk::Fence::null()) }?;
        st.busy = true;
        Ok(())
    }

    /// Wait for the transfer submits that read `staging` bytes `at .. at + n`.
    fn ring_wait(&self, st: &mut State, at: usize, n: usize) -> anyhow::Result<()> {
        if let Some(v) = st.tring.iter().filter(|r| r.0 < at + n && at < r.1).map(|r| r.2).max() {
            unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[v]), u64::MAX) }?;
            st.tring.retain(|r| r.2 > v);
        }
        Ok(())
    }

    /// The open transfer command buffer, begun if needed.
    fn topen(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        if let Some(c) = st.tcur { return Ok(c); }
        st.tstart = st.staged;
        let c = match st.tspare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.tpool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.tcur = Some(c);
        Ok(c)
    }

    /// The pipeline of kernel `name` with specialization constants `spec` (ids 0, 1, ...), created on first use.
    fn pipeline(&self, st: &mut State, name: &'static str, spec: &[u32]) -> anyhow::Result<vk::Pipeline> {
        if let Some(&p) = st.pipes.get(&(name, spec.to_vec())) { return Ok(p); }
        let code: &[u8] = (if self.fp64 { None } else { SPV_NOFP64.iter().find(|s| s.0 == name) })
            .or_else(|| SPV.iter().find(|s| s.0 == name)).with_context(|| format!("no Vulkan kernel {name}"))?.1;
        // One choke point for Workgroup shared memory: the driver creates such a pipeline and faults at dispatch.
        spv_smem::check_shared_memory(name, spec, self.kv_k_mode, self.kv_v_mode, self.smem_limit)?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))?;
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        let n = spec.len() as u32;
        let entries: Vec<_> = (0..n).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .chain([vk::SpecializationMapEntry::default().constant_id(15).offset(4 * n).size(4),
                    vk::SpecializationMapEntry::default().constant_id(16).offset(4 * n + 4).size(4),
                    vk::SpecializationMapEntry::default().constant_id(14).offset(4 * n + 8).size(4),
                    vk::SpecializationMapEntry::default().constant_id(13).offset(4 * n + 12).size(4)]).collect();
        let data: Vec<u8> = spec.iter().chain([&self.kv_k_mode, &self.kv_v_mode, &(self.wave64 as u32), &(self.rcp_d as u32)]).flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let sgs = if name == "deltanet" && spec.len() > 3 { spec[3] } else if name == "gemmi_mm" || name == "gemm_f_mm" { self.mm_sg } else { 32 };
        let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sgs);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&si);
        let stage = if self.wave64 { stage } else { stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut sub) };
        let r = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)
                .flags(if self.stats { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() })], None) };
        unsafe { self.dev.destroy_shader_module(m, None) };
        let p = r.map_err(|e| e.1).with_context(|| format!("create pipeline {name}"))?[0];
        if self.stats {
            let pe = ash::khr::pipeline_executable_properties::Device::new(&self.instance, &self.dev);
            let s = unsafe { pe.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(p)) }?;
            let v = s.iter().map(|s| format!("{} {}", s.name_as_c_str().map_or("?".into(), |n| n.to_string_lossy()), unsafe {
                match s.format { vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64.to_string(), _ => s.value.u64.to_string() } }));
            eprintln!("vk stats {name} {spec:?}: {}", v.collect::<Vec<_>>().join(", "));
        }
        st.pipes.insert((name, spec.to_vec()), p);
        Ok(p)
    }
}

impl Vk {
    /// `step[0]` on the host, cached until a host copy writes that step buffer. Prefill reads it once per chunk to
    /// choose how much attention work one submit may hold.
    fn step_pos(&self, step: u64) -> anyhow::Result<usize> {
        let st = self.0.st();
        if let Some((a, p)) = st.step_pos { if a == step { return Ok(p); } }
        drop(st);
        let mut b = [0u8; 4];
        self.dtoh(&Buf::new(step, 4, ()), 0, &mut b)?;
        let p = i32::from_le_bytes(b).max(0) as usize;
        self.0.st().step_pos = Some((step, p));
        Ok(p)
    }
}

/// A push constant argument: pointers are u64, the rest 32-bit, each at its natural alignment (std430).
trait Arg { fn put(&self, v: &mut Vec<u8>); }
impl Arg for u64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
impl Arg for f64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
/// The RoPE frequency step `ts`: the f64 the kernels read as `double ts`, or, for the FP64-free variants (`vec2 ts`, same 8
/// bytes and alignment), that value as a float-float pair (hi, lo).
struct Ts(f64, bool);
impl Arg for Ts {
    fn put(&self, v: &mut Vec<u8>) {
        if self.1 { return self.0.put(v) }
        let (hi, lo) = (self.0 as f32, (self.0 - self.0 as f32 as f64) as f32);
        v.resize(v.len().next_multiple_of(8), 0);
        v.extend(hi.to_le_bytes());
        v.extend(lo.to_le_bytes());
    }
}
impl Arg for u32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for i32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for f32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }

impl Vk {
    /// As the CUDA one: both kernels run, the step decides which one works, then attn_merge combines the splits (and
    /// writes out quantized into xq when not null).
    fn attn(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        ensure!([64, 128, 256, 512].contains(&hd), "attention head_dim {hd} unsupported (64, 128, 256 or 512)");
        let (per, pz) = ((hd / 32) as u32, (nh * splits * (hd + 2)) as u32);  // splits: of attn_decode_gqa
        if self.0.llama != 0 {  // one head per workgroup, merged as the attn_decode splits (empty ones weigh 0)
            self.run("attn_decode_llama", &[0, hd as u32], [nh * nt, ATT_SPLITS_1, 1], &[&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &pz, &(nt as u32), &(win as i32)])?;
            return self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(ATT_SPLITS as u32), &(ATT_SPLITS_1 as u32), &i32::MAX, &0u64, &sink]);
        }
        // gqa1: the one-head-per-block kernel at every position, the one tested clean on that driver.
        let gq_min = if self.0.gqa1 { i32::MAX } else { gq_min };
        // On AMD (rcp_d), cap G * hd <= 1024 (acc[<=32] floats/thread): G=8 at hd=256 (acc[64] + s_part[32])
        // spills VGPRs on RDNA2 and runs 1.63-1.77x slower than G=4.
        let g_max = if self.0.rcp_d { 1024 } else { 2048 };
        let g = [8, 4, 2, 1].into_iter().find(|&g| (nh / nkv) % g == 0 && g * hd <= g_max).unwrap();
        let args: [&dyn Arg; 15] = [&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &gq_min, &pz, &(nt as u32), &(win as i32), &kvt];
        // gq_min i32::MAX or 0 fixes the regime, so the dispatch that would exit at once is skipped.
        let wide = (nt >= 2) as u32;
        if gq_min != 0 { self.run("attn_decode", &[0, per, 1, 0, wide], [nh * nt, ATT_SPLITS_1, 1], &args)?; }
        if gq_min != i32::MAX { self.run("attn_decode", &[0, per, g as u32, 1, wide], [nh / g * nt, splits, 1], &args)?; }
        self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(splits as u32), &(ATT_SPLITS_1 as u32), &gq_min, &xq, &sink])
    }
    /// rms_norm with rope and (kc, or kvt with v) the K/V store; see rms_norm.comp.
    fn rope_rows(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64, kvt: u64) -> anyhow::Result<()> {
        if kc != 0 || (kvt != 0 && v != 0) {
            let turbo = self.0.kv_k_mode >= 4 || self.0.kv_v_mode >= 4;
            ensure!(!turbo || n % 128 == 0, "turbo KV cache: head_dim {n} is not a multiple of 128");
        }
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        let has_kv = kc != 0 || (kvt != 0 && v != 0);
        self.run("rms_norm", &[self.0.llama, 0, 1, has_kv as u32], [rows, 1, 1], &[&x, &w, &out, &0u64, &(x_stride as u32), &(n as u32), &(n as u32), &eps, &step, &Ts(ts, self.0.fp64), &(per as u32), &(n_rot as u32), &0u64, &v, &kc, &vc, &kvt])
    }
    /// Record kernel `name` over `groups` workgroups with push constants `args`.
    fn run(&self, name: &'static str, spec: &[u32], groups: [usize; 3], args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let d = &self.0.dev;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            d.cmd_dispatch(cb, groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
        if !st.batch || name == "quant_xq" { self.0.barrier(cb, false); }
        if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let label = match (name, spec.get(1).copied()) {
                ("gemv_q", Some(11)) => "gemv_q:Q3_K",
                ("gemv_q", Some(13)) => "gemv_q:Q5_K",
                ("gemv_q", Some(14)) => "gemv_q:Q6_K",
                ("gemv_q", Some(8)) => "gemv_q:Q8_0",
                ("gemv_q", Some(18)) => "gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(18)) => "moe_gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(11)) => "moe_gemv_q:Q3_K",
                ("moe_down_combine", Some(18)) => "moe_down_combine:IQ3_XXS",
                ("moe_down_combine", Some(11)) => "moe_down_combine:Q3_K",
                _ => name,
            };
            // STRATA_VK_PROF: the matrix shape (rows x cols, read back from the push constants) tells slow shapes apart.
            let rd = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap());
            let label: String = match name {
                "gemv_q" => {
                    let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
                    format!("gemv_q{ty} {}x{}", rd(52), rd(60))
                }
                "moe_gemv_q" => {
                    let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
                    if std::env::var_os("STRATA_VK_PROF_DETAIL").is_some() {
                        let wptr = u64::from_le_bytes(pc[0..8].try_into().unwrap());
                        format!("moe_gemv_q{ty} @{:010x} {}x{}", wptr, rd(56), rd(60))
                    } else {
                        format!("moe_gemv_q{ty} {}x{}", rd(56), rd(60))
                    }
                }
                "gemv_f" => format!("{label} {}x{}", rd(36), rd(32)),
                _ => label.to_string(),
            };
            // The dispatch size (workgroups of 256 invocations at most) shows how much of the GPU a call can fill.
            let label = format!("{label} g{}", groups[0] * groups[1] * groups[2]);
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        Ok(())
    }

    /// Record kernel `name` with indirect dispatch arguments from `(ind_buf, ind_off)` and push constants `args`.
    fn run_indirect(&self, name: &'static str, spec: &[u32], ind_buf: vk::Buffer, ind_off: u64, args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let d = &self.0.dev;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            d.cmd_dispatch_indirect(cb, ind_buf, ind_off);
        }
        if !st.batch { self.0.barrier(cb, false); }
        if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
            let rd = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap());
            let label = format!("{name}{ty} {}x{} ind", rd(56), rd(60));
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        Ok(())
    }

    /// A zeroed buffer of `bytes` in memory `wants`; unless `DEVICE`, mapped, with its host pointer.
    fn buf(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(Buf, *mut u8)> {
        let (buf, mem) = self.0.buffer(bytes, wants)?;
        let host = wants != DEVICE;
        let addr = unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let owner = Mem { vk: self.0.clone(), buf, mem, addr, device_bytes: if host { 0 } else { bytes } };
        let mut st = self.0.st();
        st.bufs.insert(addr, (buf, bytes));
        let mut ptr = std::ptr::null_mut();
        if host {
            ptr = unsafe { self.0.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?.cast::<u8>();
            unsafe { ptr.write_bytes(0, bytes) };
        } else {
            // Outside any graph being recorded: zeroing is done once, now.
            let cb = self.0.open_cb(&mut st)?;
            unsafe { self.0.dev.cmd_fill_buffer(cb, buf, 0, vk::WHOLE_SIZE, 0) };
            self.0.barrier(cb, false);
        }
        drop(st);
        Ok((Buf::new(addr, bytes, owner), ptr))
    }
}

impl State {
    /// The buffer holding `bytes` from device address `addr`, and the offset of `addr` in it.
    fn find(&self, addr: u64, bytes: usize) -> anyhow::Result<(vk::Buffer, u64)> {
        let (&a, &(b, len)) = self.bufs.range(..=addr).next_back().with_context(|| format!("{addr:#x} is not a device buffer"))?;
        ensure!(addr - a + bytes as u64 <= len as u64, "{bytes} bytes at {addr:#x} pass the end of its buffer");
        Ok((b, addr - a))
    }
}

/// An op the Vulkan backend does not have yet.

impl Vk {
    /// Specialization constants of the weight kernels (deq.glsl): llama numerics, the ggml type id, the bytes per
    /// 256-element super-block and the IQ tables' address (low, high).
    /// Subgroups per row for a gemv_q of `rows` x `cols`: the smallest of 1, 2, 4, 8 that gives `gemv_wgs` workgroups, while
    /// each subgroup still has at least two super-blocks (256 columns) to do.
    fn gemv_split(&self, rows: usize, cols: usize) -> u32 {
        let wgs = self.0.gemv_wgs as usize;
        let mut s = 1usize;
        while wgs > 0 && s < 8 && rows.div_ceil(8 / s) < wgs && cols / 256 >= 4 * s { s *= 2 }
        s as u32
    }
    /// deltanet: (chunks per lane, subgroup size, rows per 1/8 workgroup) for head dims dk/dv. A lane holds 4 NC floats of a state
    /// row, so a row takes L = dk / (4 NC) lanes; the subgroup must hold at least one row (else back to 32 lanes).
    /// Specialization of `deltanet`: nothing for the defaults (NC 4, SGS 32), so those pipelines keep the keys `preflight` warms.
    fn delta_spec(&self, snap_stride: usize, nc: u32, sgs: u32, strided: bool) -> Vec<u32> {
        if (nc, sgs) != (4, 32) { vec![0, snap_stride.max(1) as u32, nc, sgs] }
        else if strided && snap_stride > 1 { vec![0, snap_stride as u32] } else { vec![] }
    }
    fn delta_cfg(&self, dk: usize, dv: usize) -> anyhow::Result<(u32, u32, usize)> {
        let nc = self.0.delta_nc;
        let l = dk / (4 * nc as usize).max(1);
        ensure!(matches!(dk, 32 | 64 | 128 | 256) && l >= 2 && l <= 32, "deltanet: head dims {dk}/{dv} unsupported");
        let sgs = if (self.0.delta_sg as usize) < l { 32 } else { self.0.delta_sg };
        let rows = 32 * 128 * nc as usize / 32 / dk.max(1);  // = 32 / L: rows per 32 lanes, what the grid divides by
        ensure!(dv % (sgs as usize / l) == 0 && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        Ok((nc, sgs, rows))
    }
    fn wspec(&self, ty: GgmlType) -> [u32; 5] {
        let id = (0..256).find(|&i| GgmlType::from_u32(i).is_ok_and(|t| t == ty)).unwrap();
        let t = self.2.addr();
        [self.0.llama, id, (ty.block_bytes() * 256 / ty.block_elems()) as u32, t as u32, (t >> 32) as u32]
    }
}

impl Vk {
    fn q8_mutex(&self, n_x: usize, cols: usize) -> &Mutex<(Buf, Option<[u64; 4]>)> {
        let need = n_x * (cols + cols / 8 + cols / 4);
        if n_x <= crate::cpu_worker::TMAX && need <= (1 << 20) { &self.4 } else { &self.3 }
    }

    /// Whether `ty` runs on the int8 GEMM path on this Vulkan device. Like CUDA's `mmq_on`, dp4a devices
    /// (without int8 tensor cores) also take `IQ2_XS` and `IQ2_S` (~2.9x faster than scalar f16 GEMM).
    fn mmq_ty(&self, ty: GgmlType) -> bool {
        crate::cuda::Gpu::mmq(ty)
            || (self.0.coop_i8 == 0 && self.0.dp4 && matches!(ty, GgmlType::IQ2XS | GgmlType::IQ2S) && std::env::var_os("STRATA_MMQ").is_none())
    }

    /// Quantize `x` for the int8 GEMM, unless the cache already holds the same rows; `None` when `ty` or `cols`
    /// selects the f16 path. Shared by `gemm_raw` and `prequant_gemm_x`.
    fn q8_x(&self, q8: &mut (Buf, Option<[u64; 4]>), ty: GgmlType, cols: usize, n_x: usize, x: u64, x_stride: usize) -> anyhow::Result<Option<u64>> {
        if !self.mmq_ty(ty) || !cols.is_multiple_of(128) { return Ok(None); }
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        if q8.1 == key { return Ok(Some(q8.0.addr())); }
        let need = n_x * (cols + cols / 8 + cols / 4);
        if q8.0.len() < need { q8.0 = self.alloc(need)?; }  // dropping the old buffer waits for work that uses it
        let xq = q8.0.addr();
        self.run("quant_q8", &[self.0.llama], [n_x, 1, 1], &[&x, &xq, &(x_stride as u32), &(cols as u32)])?;
        q8.1 = key;
        Ok(Some(xq))
    }

    /// `gemm` over a tile list, or (tiles = 0) the dense matrix `wd` over positions 0 .. nd; as `gemm_raw` in
    /// src/cuda/mod.rs, with the same choice of f16 or int8 products (`Gpu::mmq`).
    fn gemm_raw(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32) -> anyhow::Result<()> {
        // Partial super-blocks (Q2_0's 640 columns, BF16's 320) are fine: K steps are 64 deep.
        ensure!(cols % 64 == 0, "{} matrix with {cols} columns: GEMM needs a multiple of 64", ty.name());
        if n_tiles == 0 { return Ok(()); }
        let (spec, grid, nk) = (self.wspec(ty), [rows.div_ceil(64), n_tiles, 1], (cols / 64) as u32);
        let (same, batched, act) = (act & SAME_X != 0, act & BATCHED != 0, act & 3);
        let mut q8 = self.q8_mutex(n_x, cols).lock().unwrap();
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);  // as on CUDA
        let reuse = same && q8.1 == key;
        // A gemm inside a batch cannot quantize x (the quantize and the gemm would not be ordered): when the cached
        // q8 rows are not x's (or, without SAME_X, may not be), use the f16 kernel (as on CUDA).
        let int8 = self.mmq_ty(ty) && cols.is_multiple_of(128);
        let f = !int8 || (!reuse && self.0.st().batch) || (self.0.coop_i8 == 0 && !self.0.dp4);
        let r2 = self.0.rdna2 && !self.0.mm && std::env::var_os("STRATA_VK_NO_R2_GEMM").is_none();
        // A dense GEMM of few workgroups runs as gemm_fs/gemmi_s (cooperative matrices only), 32 positions a
        // workgroup (as on CUDA).
        let sm = tiles == 0 && grid[0] * grid[1] < 112 && if f { self.0.coop } else { self.0.coop_i8 != 0 };
        let grid = if sm { [grid[0], nd.div_ceil(32), 1] } else { grid };
        let tail = [&(rows as u32) as &dyn Arg, &nk, &act, &w_scale];
        // gemmi loads q8 rows 16 bytes at a time: their stride (cols * 11 / 8) is aligned only for cols % 128 == 0.
        if f {
            if !same { q8.1 = None; }
            let args: [&dyn Arg; 12] = [&tiles, &wd, &x, &xrow, &y, &(nd as u32), &(x_stride as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
            if !self.0.coop && r2 {
                if tiles == 0 {
                    let xm = if nd <= 16 { 16u32 } else if nd <= 32 || grid[0] * nd.div_ceil(64) < 80 { 32u32 } else { 64u32 };
                    let r2_spec = [&spec[..], &[xm, 4 * xm, 0, 128]].concat();
                    return self.run("gemm_f_r2", &r2_spec, [grid[0], nd.div_ceil(xm as usize), 1], &args);
                }
                let in_batch = self.0.st().batch;
                let mut dispatch_tiles = || -> anyhow::Result<()> {
                    let s16 = [&spec[..], &[16u32, 64, 0, 16]].concat();
                    self.run("gemm_f_r2", &s16, grid, &args)?;
                    if n_x > 16 {
                        let s32 = [&spec[..], &[32u32, 128, 16, 32]].concat();
                        self.run("gemm_f_r2", &s32, grid, &args)?;
                    }
                    if n_x > 32 {
                        let s64 = [&spec[..], &[64u32, 256, 32, 128]].concat();
                        self.run("gemm_f_r2", &s64, grid, &args)?;
                    }
                    Ok(())
                };
                return if in_batch { dispatch_tiles() } else { self.batch(&mut dispatch_tiles) };
            }
            self.run(if !self.0.coop { if self.0.mm { "gemm_f_mm" } else { "gemm_f_dp" } } else if sm { "gemm_fs" } else { "gemm_f" }, &spec, grid, &args)?;
            // Tile lists: gemm_f skips the tiles of at most 32 positions, which gemm_fs takes (as gemms_* on CUDA).
            if self.0.coop && tiles != 0 { self.run("gemm_fs", &spec, grid, &args)?; }
            return Ok(());
        }
        // Only SAME_X promises that x still holds what was quantized (as on CUDA).
        if !same { q8.1 = None; }
        let xq = self.q8_x(&mut q8, ty, cols, n_x, x, x_stride)?.expect("int8 GEMM without a quantized x");
        // A step of a batch of requests (at most 64 rows of x): gemmi_s, K split over ks workgroups so that the few
        // weight-row tiles fill the device, each slice into the scratch, then gemm_red sums them (as gemmd on CUDA).
        if batched && tiles == 0 && xrow == 0 && nd <= 64 && self.0.coop_i8 != 0 && !self.0.st().batch {
            // More than 32 positions: gemmi_s2, one tile of 64, so each weight is decoded once.
            let s2 = nd > 32;
            let g = [rows.div_ceil(64), nd.div_ceil(if s2 { 64 } else { 32 }), 1];
            let ks = (SPLIT_WG / (g[0] * g[1])).clamp(1, 8).min(nk as usize / 4).max(1);
            let (sk, scr) = if ks > 1 { (ks, self.5.get_or_init(|| self.alloc(SPLIT_SCR).expect("split-K scratch")).addr()) } else { (1, y) };
            let (ys, a) = if ks > 1 { (rows, 0) } else { (y_stride, act) };
            let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &scr, &(nd as u32), &(ys as u32), tail[0], tail[1], &a, tail[3]];
            self.run(match (s2, self.0.coop_i8 == 32) { (false, true) => "gemmi_s", (false, false) => "gemmi_s_16", (true, true) => "gemmi_s2", (true, false) => "gemmi_s2_16" }, &spec, [g[0], g[1], sk], &args)?;
            if ks > 1 {
                self.run("gemm_red", &[], [(rows * nd).div_ceil(256), 1, 1],
                    &[&scr, &y, &(rows as u32), &(nd as u32), &(y_stride as u32), &(ks as u32), &act])?;
            }
            return Ok(());
        }
        let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &y, &(nd as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
        if self.0.coop_i8 == 0 && r2 {
            if tiles == 0 {
                let xm = if nd <= 16 { 16u32 } else if nd <= 32 || grid[0] * nd.div_ceil(64) < 80 { 32u32 } else { 64u32 };
                let r2_spec = [&spec[..], &[xm, 4 * xm, 0, 128]].concat();
                return self.run("gemmi_r2", &r2_spec, [grid[0], nd.div_ceil(xm as usize), 1], &args);
            }
            let in_batch = self.0.st().batch;
            let mut dispatch_tiles = || -> anyhow::Result<()> {
                let s16 = [&spec[..], &[16u32, 64, 0, 16]].concat();
                self.run("gemmi_r2", &s16, grid, &args)?;
                if n_x > 16 {
                    let s32 = [&spec[..], &[32u32, 128, 16, 32]].concat();
                    self.run("gemmi_r2", &s32, grid, &args)?;
                }
                if n_x > 32 {
                    let s64 = [&spec[..], &[64u32, 256, 32, 128]].concat();
                    self.run("gemmi_r2", &s64, grid, &args)?;
                }
                Ok(())
            };
            return if in_batch { dispatch_tiles() } else { self.batch(&mut dispatch_tiles) };
        }
        let (gk, gks) = match self.0.coop_i8 { 32 => ("gemmi", "gemmi_s"), 16 => ("gemmi_16", "gemmi_s_16"), _ => ("gemmi_dp", "gemmi_dp") };
        self.run(if self.0.coop_i8 == 0 { if self.0.mm { "gemmi_mm" } else { "gemmi_dp" } } else if sm { gks } else { gk }, &spec, grid, &args)?;
        if self.0.coop_i8 != 0 && tiles != 0 { self.run(gks, &spec, grid, &args)?; }
        Ok(())
    }
}

/// Specialization of the router top-k kernels (R, the elements per lane of 32 lanes, 16 by default, topk.glsl): 8 up to 256 experts.
fn topk_spec(n: usize) -> &'static [u32] { if n <= 256 { &[0, 8] } else { &[] } }

/// GEMV column count: a multiple of 32 and of the type's block (a partial last super-block is read by the lanes
/// inside it). llama numerics take one x scale per 256 values, so they need whole super-blocks.
fn gemv_cols(llama: u32, ty: GgmlType, cols: usize) -> anyhow::Result<u32> {
    let b = if llama != 0 { 256 } else { ty.block_elems().max(32) };
    ensure!(cols % b == 0, "{} tensor with {cols} columns: GEMV needs a multiple of {b}", ty.name());
    Ok(cols as u32)
}

#[allow(unused_variables)]
impl Backend for Vk {
    fn name(&self) -> &'static str { "vulkan" }
    // The int8 GEMM runs only with int8 cooperative matrices or dot products (`gemm_raw`); tests pick the reference by it.
    fn mmq(&self, ty: GgmlType) -> bool { (self.0.coop_i8 != 0 || self.0.dp4) && self.mmq_ty(ty) }
    fn device(&self) -> String {
        let p = unsafe { self.0.instance.get_physical_device_properties(self.0.pd) };
        p.device_name_as_c_str().map_or(String::new(), |s| s.to_string_lossy().into_owned())
    }
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        let v = Vk(
            self.0.clone(),
            self.1.clone(),
            self.2.clone(),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
        );
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        Ok(Box::new(v))
    }

    /// Refuses, past the `--vram-margin` floor, before the driver would hand out the VRAM the desktop needs, as the HIP
    /// backend does. `mem_info` counts what other processes hold when the driver has `VK_EXT_memory_budget`. Not on an
    /// iGPU, whose device-local allocations fall back to host memory, and not under 1 MiB (short-lived scratch).
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        let margin = self.0.margin.load(std::sync::atomic::Ordering::Relaxed);
        if margin > 0 && bytes >= 1 << 20 && !self.0.igpu {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        Ok(self.buf(bytes, DEVICE)?.0)
    }

    fn set_vram_margin(&self, bytes: usize) { self.0.margin.store(bytes, std::sync::atomic::Ordering::Relaxed) }

    /// `STRATA_KV_HOST` on Vulkan: the K/V cache in host-visible memory (GTT on a discrete AMD card), which the
    /// GPU kernels read over PCIe, so the VRAM it would take is free for experts. There is no CPU decode attention
    /// here (`attn_host` keeps the default): decode runs the usual GPU kernels on the host-backed buffers, which
    /// costs PCIe reads per attended row — little for sparse-attention layers, the whole cache for dense ones.
    /// Unlike `alloc` this takes no margin check: host memory is not VRAM.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(self.buf(bytes, HOST)?.0) }

    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        ensure!(off + src.len() <= dst.len(), "htod: {} bytes at {off} into {}", src.len(), dst.len());
        let mut st = self.0.st();
        if st.step_pos.is_some_and(|(a, _)| dst.addr() + off as u64 == a) { st.step_pos = None; }
        // A small copy goes inline into the open command buffer, with no staging round trip and no wait: the next
        // submit (a graph replay or a flush) carries it.
        if !src.is_empty() && src.len() <= 65536 && src.len() % 4 == 0 && st.rec.is_none() && !st.beside {
            let (b, o) = st.find(dst.addr() + off as u64, src.len())?;
            if o % 4 == 0 {
                let cb = self.0.open_cb(&mut st)?;
                self.0.barrier(cb, false);
                unsafe { self.0.dev.cmd_update_buffer(cb, b, o, src) };
                self.0.barrier(cb, false);
                return Ok(());
            }
        }
        // Larger copies fill `staging` front to back and wait only when it is full, so a run of uploads (experts
        // streamed in prefill) overlaps each copy on the GPU with the host filling the next.
        ensure!(st.rec.is_none(), "a host copy while recording a graph");
        if st.beside {
            for (i, c) in src.chunks(STAGING).enumerate() {
                if st.staged + c.len() > STAGING {
                    // Wrap to the start of the ring, past the copies of the open command buffer.
                    if st.cstaged { self.0.flush(&mut st)?; } else { self.0.tsubmit(&mut st)?; st.staged = 0; }
                }
                let at = st.staged;
                self.0.ring_wait(&mut st, at, c.len())?;
                let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
                let cb = self.0.topen(&mut st)?;
                let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
                unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
                st.staged = (at + c.len()).next_multiple_of(256);
                st.tbytes += c.len();
                if st.tbytes >= SUBMIT_BYTES { self.0.tsubmit(&mut st)?; }
            }
            return Ok(());
        }
        for (i, c) in src.chunks(STAGING).enumerate() {
            if st.staged + c.len() > STAGING { self.0.flush(&mut st)?; }
            // Submit the work recorded so far first, so the GPU runs it while the host fills staging.
            if st.cur.is_some() && st.ops != st.copied.0 { self.0.submit(&mut st, None, false)?; }
            let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
            let at = st.staged;
            self.0.ring_wait(&mut st, at, c.len())?;
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
            let cb = self.0.open_cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
            // Inside `batch` the copy may overlap the dispatches after it; the batch ends with a barrier.
            if !st.batch { self.0.barrier(cb, false); }
            st.staged = (at + c.len()).next_multiple_of(256);
            st.cstaged = true;
            st.copied = (st.ops, st.copied.1 + c.len());
            if st.copied.1 >= SUBMIT_BYTES { self.0.submit(&mut st, None, false)?; }
        }
        Ok(())
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        ensure!(off + dst.len() <= src.len(), "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        let mut st = self.0.st();
        for (i, c) in dst.chunks_mut(STAGING).enumerate() {
            let (b, o) = st.find(src.addr() + (off + i * STAGING) as u64, c.len())?;
            self.0.ring_wait(&mut st, 0, c.len())?;  // transfer-queue copies may still read staging
            let cb = self.0.cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, b, st.staging.0, &[r]) };
            self.0.barrier(cb, true);
            self.0.flush(&mut st)?;
            unsafe { std::ptr::copy_nonoverlapping(st.map as *const u8, c.as_mut_ptr(), c.len()) };
        }
        Ok(())
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
        if bytes == 0 { return Ok(()); }
        let mut st = self.0.st();
        let (s, so) = st.find(src.addr() + src_off as u64, bytes)?;
        let (d, d_o) = st.find(dst.addr() + dst_off as u64, bytes)?;
        let cb = self.0.cb(&mut st)?;
        unsafe { self.0.dev.cmd_copy_buffer(cb, s, d, &[vk::BufferCopy::default().src_offset(so).dst_offset(d_o).size(bytes as u64)]) };
        if !st.batch { self.0.barrier(cb, false); }
        Ok(())
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        // Only `dst`'s own bytes: it may be a slice of a larger buffer (the prefill slab at the top of the expert
        // arena under --chunk dynamic), and filling the whole buffer wiped the resident experts.
        let len = dst.len();
        if len == 0 { return Ok(()); }
        let tail = len % 4;
        {
            let mut st = self.0.st();
            let (b, o) = st.find(dst.addr(), len)?;
            ensure!(o % 4 == 0, "memset: offset {o} is not 4-byte aligned");
            if len >= 4 {
                let cb = self.0.cb(&mut st)?;
                unsafe { self.0.dev.cmd_fill_buffer(cb, b, o, (len - tail) as u64, 0) };
                self.0.barrier(cb, false);
            }
        }
        if tail > 0 { self.htod(&[0u8; 3][..tail], dst, len - tail)?; }
        Ok(())
    }

    /// Free from `VK_EXT_memory_budget` when the driver has it, else the heap size less this backend's buffers.
    /// On an iGPU (e.g. AMD Radeon 890M), `Inner::buffer` falls back from the small BIOS DEVICE_LOCAL carveout to the
    /// unified HOST (GTT) heap, so sum all unique DEVICE+HOST heaps and cap `free` by available host RAM to avoid OOM.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let m = &self.0.mem;
        let heaps = if self.0.igpu {
            igpu_heaps(m)
        } else {
            device_local_heaps(m)
        };
        anyhow::ensure!(!heaps.is_empty(), "no device-local heap");
        let total: usize = heaps.iter().map(|&h| m.memory_heaps[h].size as usize).fold(0usize, usize::saturating_add);
        let free = if !self.0.budget {
            total.saturating_sub(self.0.st().bufs.values().map(|b| b.1).sum())
        } else {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            unsafe { self.0.instance.get_physical_device_memory_properties2(self.0.pd, &mut p) };
            let _ = p;
            heaps.iter().map(|&h| b.heap_budget[h].saturating_sub(b.heap_usage[h]) as usize).fold(0usize, usize::saturating_add)
                .saturating_add(if crate::backend::margin_floor() { self.0.freed.sum_at(std::time::Instant::now()) } else { 0 })
        };
        let free = if self.0.igpu {
            let capped = crate::memory::available_ram().map_or(free, |avail| free.min(avail as usize));
            capped.min(total)
        } else {
            free.min(total)
        };
        Ok((free, total))
    }

    fn sync(&self) -> anyhow::Result<()> { self.0.flush(&mut self.0.st()) }
    fn dump_prof(&self) {
        let mut st = self.0.st();
        let _ = self.0.flush(&mut st);
        if let Some((_, _, tot)) = &mut st.prof {
            if tot.is_empty() { return; }
            let scale = self.0.ts_period as f64;
            let mut v: Vec<_> = tot.iter().map(|(k, &val)| (k.clone(), val)).collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
            let all: f64 = v.iter().filter(|(k, _)| k.as_str() != "_barrier_gap").map(|x| x.1.0 as f64 * scale).sum();
            eprintln!("vulkan prof (timestampPeriod = {:.2} ns, active kernel sum = {:.2} ms):", self.0.ts_period, all / 1e6);
            for (n, (ticks, c)) in v {
                let ns = ticks as f64 * scale;
                eprintln!("prof {n:24} {:9.2} ms {:5.1}% {c:7} calls {:8.2} us", ns / 1e6, ns * 100.0 / all.max(1.0), ns / 1e3 / c.max(1) as f64);
            }
            tot.clear();
        }
    }

    fn batch_overlaps(&self) -> bool { true }

    /// A reusable command buffer per key, submitted without waiting. `STRATA_NO_GRAPH` runs `f` every time instead.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.0.st().batch = true;
        let r = f();
        let mut st = self.0.st();
        st.batch = false;
        let cb = self.0.cb(&mut st)?;
        self.0.barrier(cb, false);
        r
    }
    fn beside_overlaps(&self) -> bool { self.0.tq.is_some() }
    fn stalled(&self) -> bool { std::mem::take(&mut self.0.st().stalled) }
    /// With a transfer queue: the work so far is submitted, the copies of `f` go to the transfer queue after it, and
    /// `f`'s dispatches are submitted without waiting for them; the compute submit after the next `beside` waits for them.
    fn beside_active(&self) -> bool { self.0.tq.is_some() && self.0.st().beside }

    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return f(); }
        let prev = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.bwait = st.cval;
            std::mem::replace(&mut st.beside, true)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        self.0.submit(&mut st, None, false)?;
        let tv = st.tval;
        st.twait = std::mem::replace(&mut st.tlag, tv);
        r
    }
    fn kick(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.rec.is_some() || st.batch || st.beside { return Ok(()); }
        self.0.submit(&mut st, None, false)
    }
    fn beside_join(&self) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        st.twait = st.twait.max(st.tval);
        st.tlag = 0;
        Ok(())
    }
    fn copy_beside_overlaps(&self) -> bool { self.0.tq.is_some() && std::env::var_os("STRATA_VK_NO_COPY_BESIDE").is_none() }
    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return f(); }
        let prev = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "copy_beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.bwait = st.cval;
            std::mem::replace(&mut st.beside, true)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        st.cwait = st.cwait.max(st.tval);
        r
    }
    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return f(); }
        let prev = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "copy_independent inside a graph or batch");
            st.bwait = 0;
            std::mem::replace(&mut st.beside, true)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        st.cwait = st.cwait.max(st.tval);
        r
    }
    fn copy_join(&self) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        if st.cwait > 0 {
            st.twait = st.twait.max(st.cwait);
            st.cwait = 0;
        }
        Ok(())
    }
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if let Some(&g) = st.graphs.get(&key) { return self.0.enqueue_cb(&mut st, Some(g)); }
        if std::env::var_os("STRATA_NO_GRAPH").is_some() { drop(st); return f(); }
        let c = unsafe { self.0.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(st.gpool)
            .command_buffer_count(1)) }?[0];
        unsafe { self.0.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)) }?;
        st.rec = Some(c);
        if st.need_cond { self.0.cond_on(&mut st, c); }
        drop(st);
        let r = f();
        let mut st = self.0.st();
        st.rec = None;
        self.0.end_cond(&mut st, c);
        unsafe { self.0.dev.end_command_buffer(c) }?;
        if let Err(e) = r { unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) }; return Err(e); }
        st.graphs.insert(key, c);
        self.0.enqueue_cb(&mut st, Some(c))
    }
    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        let mut st = self.0.st();
        let Some(c) = st.graphs.remove(&key) else { return Ok(()) };
        // The buffer may still be queued or running.
        self.0.flush(&mut st)?;
        unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) };
        Ok(())
    }
    fn graph_clear(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.graphs.is_empty() { return Ok(()) }
        self.0.flush(&mut st)?;
        let cs: Vec<_> = st.graphs.drain().map(|(_, c)| c).collect();
        unsafe { self.0.dev.free_command_buffers(st.gpool, &cs) };
        Ok(())
    }

    fn moe_mailbox_optional(&self) -> bool { true }
    fn verify_rows(&self) -> usize { crate::cpu_worker::TMAX }

    /// Device memory mapped through the BAR (`BAR`, or `BAR_AMD`).
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let (b, p) = self.buf(4 * words.max(1), if self.0.amd_coherent { BAR_AMD } else { BAR })?;
        Ok((b, p.cast()))
    }
    fn preflight(&self, types: &[GgmlType], verbose: bool) -> anyhow::Result<()> { Vk::preflight(self, types, verbose) }
    fn kv_words(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_k_mode, n, hd)
    }
    fn kv_words_v(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_v_mode, n, hd)
    }

    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32)
    }
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(w.ty, w.rows, w.cols, 0, n.div_ceil(128), w.ptr, n, x, x_stride, n, 0, y, y_stride, act, w.scale)
    }
    fn int8_gemm(&self, ty: GgmlType) -> bool { Vk::mmq(self, ty) }

    fn prequant_gemm_x(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize) -> anyhow::Result<()> {
        let mut q8 = self.q8_mutex(n, w.cols).lock().unwrap();
        self.q8_x(&mut q8, w.ty, w.cols, n, x, x_stride)?;
        Ok(())
    }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> { self.gemvq(w, x, 0, 0, y, 0, 1) }
    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
    }
    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvn: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        if w.ty.float_x() {
            // Split wide few-row float projections (e.g. router 128x2304 F32, rel 384x2304 BF16, sink 24x2304 BF16)
            // across 3 or 4 warps/row on discrete GPUs so they saturate all CUs and hide DRAM latency.
            if !self.0.igpu && w.rows <= 384 && w.cols >= 2048 {
                let split = if (w.cols / 256) % 3 == 0 { 3u32 } else { 4u32 };
                let spec = [&spec[..], &[32 * split, split]].concat();
                return self.run("gemv_f", &spec, [w.rows, 1, 1], &[&w.ptr, &x, &y, &(x_stride as u32), &(y_stride as u32), &nc, &(w.rows as u32), &w.scale]);
            }
            // Rows per workgroup as CUDA gemv_cfg: 8 for tall matrices, else 1 (hc_attn_up 10240 x 320).
            let wpb = if w.rows >= 4096 { 8 } else { 1 };
            let spec = [&spec[..], &[32 * wpb as u32]].concat();
            return self.run("gemv_f", &spec, [w.rows.div_ceil(wpb), 1, 1], &[&w.ptr, &x, &y, &(x_stride as u32), &(y_stride as u32), &nc, &(w.rows as u32), &w.scale]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv: {nt} x {} inputs do not fit the quantized-x buffer", w.cols);
            self.quant_xq(x, x_stride, w.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let split = self.gemv_split(w.rows, w.cols);
        let (rpw, xlds) = self.gemv_q_cfg(w.ty, w.rows, w.cols, nt, split);
        let spec = if xlds > 0 {
            [&spec[..], &[1u32, rpw, xlds]].concat()
        } else if rpw > 1 {
            [&spec[..], &[1u32, rpw]].concat()
        } else if split > 1 {
            [&spec[..], &[split]].concat()
        } else {
            spec
        };
        let rows_per_wg = (8 / split as usize) * rpw as usize;
        self.run("gemv_q", &spec, [w.rows.div_ceil(rows_per_wg), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &0u64, &(y_stride as u32), &(w.rows as u32), &0u32, &nc, &w.scale, &1.0f32, &0.0f32])
    }
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        if a.ty != b.ty || a.cols != b.cols || a.ty.float_x() {
            self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
            return self.gemvq(b, x, x_stride, xq, yb, b.rows, nt);
        }
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvq2: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, a.ty, a.cols)?, [&self.wspec(a.ty)[..], &[nt as u32]].concat());
        let xq = if xq != 0 { xq } else {
            ensure!(nt * a.cols * 9 / 8 <= XQ, "gemvq2: {nt} x {} inputs do not fit the quantized-x buffer", a.cols);
            self.quant_xq(x, x_stride, a.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let split = self.gemv_split(a.rows + b.rows, a.cols);
        let tot = a.rows + b.rows;
        let (rpw, xlds) = self.gemv_q_cfg(a.ty, tot, a.cols, nt, split);
        let spec = if xlds > 0 {
            [&spec[..], &[1u32, rpw, xlds]].concat()
        } else if rpw > 1 {
            [&spec[..], &[1u32, rpw]].concat()
        } else if split > 1 {
            [&spec[..], &[split]].concat()
        } else {
            spec
        };
        self.run("gemv_q", &spec, [tot.div_ceil((8 / split as usize) * rpw as usize), 1, 1],
            &[&a.ptr, &xq, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale, &0.0f32])
    }
    fn gemvq2_silu(&self, a: &GpuTensor, b: &GpuTensor, x: u64, xq: u64, ya: u64, yb: u64, sc: f32, nt: usize) -> anyhow::Result<bool> {
        if a.ty != b.ty || a.cols != b.cols || a.ty.float_x() || sc == 0.0 || !(1..=crate::cpu_worker::TMAX).contains(&nt) {
            return Ok(false);
        }
        let Ok(nc) = gemv_cols(self.0.llama, a.ty, a.cols) else { return Ok(false); };
        let spec = [&self.wspec(a.ty)[..], &[nt as u32]].concat();
        let xq = if xq != 0 { xq } else {
            if nt * a.cols * 9 / 8 > XQ { return Ok(false); }
            self.quant_xq(x, a.cols, a.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let split = self.gemv_split(a.rows + b.rows, a.cols);
        let tot = a.rows + b.rows;
        let (rpw, xlds) = self.gemv_q_cfg(a.ty, tot, a.cols, nt, split);
        let spec = if xlds > 0 {
            [&spec[..], &[1u32, rpw, xlds]].concat()
        } else if rpw > 1 {
            [&spec[..], &[1u32, rpw]].concat()
        } else if split > 1 {
            [&spec[..], &[split]].concat()
        } else {
            spec
        };
        self.run("gemv_q", &spec, [tot.div_ceil((8 / split as usize) * rpw as usize), 1, 1],
            &[&a.ptr, &xq, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale, &sc])?;
        Ok(true)
    }
    fn supports_gemv_rows(&self) -> bool { true }
    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        ensure!(!w.ty.float_x(), "gemv_rows: float weights unsupported");
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemv_rows_n: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        let xq = if xq != 0 { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv_rows: {nt} x {} do not fit quantized-x buffer", w.cols);
            self.quant_xq(x, x_stride, w.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let (rpw, xlds) = self.gemv_q_cfg(w.ty, n_rows, w.cols, nt, 1);
        let spec = if xlds > 0 {
            [&spec[..], &[1u32, rpw, xlds]].concat()
        } else if rpw > 1 {
            [&spec[..], &[1u32, rpw]].concat()
        } else {
            spec
        };
        self.run("gemv_q", &spec, [n_rows.div_ceil(8 * rpw as usize), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &ids, &(n_rows as u32), &(n_rows as u32), &0u32, &nc, &w.scale, &1.0f32, &0.0f32])
    }
    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, k / xg.max(1))
    }
    fn moe_gemv_dup(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, max_dup: usize) -> anyhow::Result<()> {
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, max_dup)
    }
    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
        self.run("dequant", &self.wspec(w.ty), [rows, 1, 1], &[&w.ptr, &out, &gemv_cols(0, w.ty, w.cols)?, &w.scale])
    }
    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        self.run("quant_xq", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&x, &out, &0u64, &(x_stride as u32), &(n as u32)])
    }
    // The SwiGLU computed while quantizing x for the GEMV: one dispatch fewer (on CUDA a separate quantization lost).
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        self.run("swiglu_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&g, &xq, &u, &(n as u32), &(n as u32)])?;
        Ok(xq)
    }
    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.rms_norm_q(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
    }
    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()> {
        self.run("rms_norm", &[self.0.llama, (res != 0) as u32, 0, 0], [rows, 1, 1], &[&x, &w, &out, &xq, &(x_stride as u32), &(out_stride as u32), &(n as u32), &eps, &0u64, &0f64, &0u32, &0u32, &res, &0u64, &0u64, &0u64, &0u64])
    }
    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        if hc == 0 || nt == 0 { return Ok(()); }
        let inline_xq = xq != 0 && n % 32 == 0 && (self.0.llama == 0 || n % 256 == 0);
        let q = if inline_xq { xq } else { 0u64 };
        self.run("hc_write_norm", &[self.0.llama], [hc, nt, 1],
            &[&x, &0u64, &0u64, &w, &out, &q, &0u64, &(n as u32), &(hc as u32), &0u32, &eps])?;
        if xq != 0 && !inline_xq { self.quant_xq(out, hc * n, hc * n, nt, xq)?; }
        Ok(())
    }
    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
    }
    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.rope_rows(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, v, kc, vc, 0)
    }
    fn kv_rows(&self) -> bool { self.0.llama == 0 }  // attn_decode_llama has no kvt
    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize, hd: usize, eps: f32, n_rot: usize,
                             step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        self.rope_rows(q, q_stride, qw, qo, hd, nt * nh, eps, nh, n_rot, step, base, 0, 0, 0, kvt)?;
        self.rope_rows(k, hd, kw, ko, hd, nt * nkv, eps, nkv, n_rot, step, base, v, 0, 0, kvt)
    }
    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        // One workgroup per row reads 1 MB (a 248320-token vocabulary) in ~25 us; 64 per row share it. The partials go
        // to the quantized-x scratch buffer, which no op reads before writing it.
        ensure!(rows * 64 * 8 <= XQ, "argmax_rows: {rows} rows");
        let part = self.1.addr();
        self.run("argmax_rows", &[0, 0], [64, rows, 1], &[&x, &part, &out, &(n as u32)])?;
        self.run("argmax_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32)])
    }
    fn topk_rows(&self, x: u64, n: usize, rows: usize, k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        const PARTS: usize = 32;
        const MAX_K: usize = 32;
        const MAX_ROWS: usize = 32;
        const PART_OFF: usize = 65536;
        if k == 0 || k > n || k > MAX_K || rows == 0 || rows > MAX_ROWS || n == 0 || n > i32::MAX as usize {
            return Ok(None);
        }
        let n_out = rows * k;
        if n_out * 8 > PART_OFF || PART_OFF + rows * PARTS * k * 8 > XQ {
            return Ok(None);
        }
        let out = self.1.addr();
        let part = out + PART_OFF as u64;
        self.run("topk_rows", &[0, 0], [PARTS, rows, 1], &[&x, &part, &out, &(n as u32), &(k as u32)])?;
        self.run("topk_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32), &(k as u32)])?;
        let mut raw = [[0i32; 2]; MAX_ROWS * MAX_K];
        let dst = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), n_out * 8) };
        self.dtoh(&self.1, 0, dst)?;
        let mut res = Vec::with_capacity(n_out);
        for &[vb, idx] in &raw[..n_out] {
            if idx < 0 || (idx as usize) >= n {
                return Ok(None);
            }
            let v = f32::from_bits(vb as u32);
            if !v.is_finite() {
                return Ok(None);
            }
            res.push((idx as u32, v));
        }
        Ok(Some(res))
    }
    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.run("l2_norm", &[], [rows, 1, 1], &[&x, &(n as u32), &(per as u32), &(stride as u32), &eps])
    }
    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rope_neox", &[], [heads / per, 1, 1], &[&x, &step, &Ts(ts, self.0.fp64), &(stride as u32), &(per as u32), &(n_rot as u32), &(lo as u32), &(hi as u32)])
    }
    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> { self.run("add", &[], [n.div_ceil(256), 1, 1], &[&x, &y, &(n as u32)]) }
    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> { self.run("swiglu", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32)]) }
    fn swiglu_clamp(&self, g: u64, u: u64, n: usize, lim: f32) -> anyhow::Result<()> { self.run("swiglu_clamp", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32), &lim]) }
    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        self.run("situ", &[], [(n * rows).div_ceil(256), 1, 1], &[&y, &scale, &(n as u32), &(rows as u32), &beta, &lb])
    }
    fn situ_q(&self, y: u64, n: usize, rows: usize, s: u64, beta: f32, lb: f32, xq: u64) -> anyhow::Result<()> {
        ensure!(n % 32 == 0, "situ_q: n ({n}) must be a multiple of 32");
        self.run("situ_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&y, &xq, &s, &(n as u32), &beta, &lb])
    }
    fn softcap(&self, x: u64, n: usize, cap: f32) -> anyhow::Result<()> {
        self.run("softcap", &[], [n.div_ceil(256), 1, 1], &[&x, &(n as u32), &cap])
    }
    fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        let nb_spec = if nb <= 4 { nb as u32 } else { 255u32 };
        self.run("ink_mix", &[0u32, nb_spec], [nq, nt, 1], &[&blocks, &cur, &q, &out, &(nb as u32), &(n as u32), &(nt as u32)])
    }
    fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
        let tb = nt.div_ceil(4);
        // Decode FFN (nt <= 4, count == 1, rank == 64): R_PER_WG=1 launches 64 WGs across 40+ CUs (1.54x faster than 16 WGs).
        // Q/K/V (count == 3 -> 48 WGs) and prefill (nt > 4) keep R_PER_WG=4 for 4x cur/msg reuse.
        let rpw: u32 = if nt <= 4 && count == 1 { 1 } else { 4 };
        let gate_spec: &[u32] = if rpw == 4 { &[] } else { &[0u32, rpw] };
        self.run("ink_ctrl_gate", gate_spec, [rank.div_ceil(rpw as usize), count, tb], &[&down, &cur, &msg, &gate, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])?;
        self.run("ink_ctrl_out", &[], [n.div_ceil(64), count, tb], &[&gain, &forget, &gate, &cur, &msg, &out, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])
    }
    fn ink_conv(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize) -> anyhow::Result<()> {
        self.run("ink_conv", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32)])
    }
    fn ink_conv_batch(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize, nt: usize) -> anyhow::Result<()> {
        ensure!(cur != out, "ink_conv_batch: out must not alias cur");
        ensure!(n_conv <= 8, "ink_conv_batch: n_conv={n_conv} > 8");
        self.run("ink_conv_batch", &[], [n.div_ceil(256), nt, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &0u32])?;
        self.run("ink_conv_batch", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &1u32])
    }
    fn ink_clip_n(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = |m: u32| m > 0;
        ensure!(!(quant(self.0.kv_k_mode) || quant(self.0.kv_v_mode)) || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_pos(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        ensure!(!(self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_n_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_clip_pos_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_conv_clip_kv(
        &self, cur: u64, w: u64, taps: u64, hist: u64, conv_log: u64, dst: u64, pos_ptr: u64,
        nkv: usize, hd: usize, nc: usize, nt: usize, thr: f32, eps: f32,
        dst_at0: usize, dst_ring: usize, which: u32,
    ) -> anyhow::Result<bool> {
        if hd != 128 || nc != 4 || nt == 0 || dst == 0 {
            return Ok(false);
        }
        let kw = nkv * hd;
        let ring = dst_ring.max(1);
        self.run("ink_conv_clip_kv", &[], [nkv, 1, 1], &[
            &cur, &w, &taps, &hist, &conv_log, &dst, &pos_ptr,
            &(kw as u32), &(nt as u32), &thr, &eps, &(dst_at0 as u32), &(ring as u32), &which,
        ])?;
        Ok(true)
    }
    fn ink_attn(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, rows: usize, at: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &0u64, &(rows as u32), &(at as u32), &1u32, &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_pos(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, max_rows: usize, ring: usize, pos_ptr: u64, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = max_rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &pos_ptr, &0u32, &0u32, &(ring.max(1) as u32), &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_prefill(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos: usize, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill: unsupported hd={hd}");
        // A full layer (no kc_new) costs nt * (pos + nt) query-key pairs and grows past amdgpu's job timeout at a deep
        // context (#338). Cut it into query slices, each its own submit, the way attn_prefill_m does; every query is
        // independent, so the output is the same. kc_new reads rows relative to pos, so SWA chunks stay whole (their
        // window bounds them anyway). STRATA_VK_ATTN_BUDGET overrides the pairs per slice, 0 turns slicing off.
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 25);
        let tile_ok = hd == 128 && nkv > 0 && nh % nkv == 0 && (1..=4).contains(&(nh / nkv))
            && self.0.kv_k_mode < 4 && self.0.kv_v_mode < 4;
        let per_slice = if budget == 0 || kc_new != 0 {
            nt
        } else {
            let s = (budget / pos.saturating_add(nt).max(1)).max(if tile_ok { 32 } else { 1 }).min(nt);
            if tile_ok && s < nt && s > 32 { (s / 32) * 32 } else { s }
        };
        let sliced = per_slice < nt;
        for t0 in (0..nt.max(1)).step_by(per_slice.max(1)) {
            let n = per_slice.min(nt - t0);
            let f = |base: u64, w: usize| base + (4 * t0 * w) as u64;
            if tile_ok && n >= 8 {
                let g = (nh / nkv) as u32;
                self.run("ink_attn_prefill_tile", &[0, g], [n.div_ceil(32), nkv, 1], &[
                    &f(q, nh * hd), &f(r, nh * nr), &f(sink, nh), &f(gate, nh * hd), &kc, &vc, &kc_new, &vc_new, &bias, &f(out, nh * hd), &0u64,
                    &((pos + t0) as u32), &(n as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
                ])?;
            } else {
                self.run("ink_attn_prefill", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[
                    &f(q, nh * hd), &f(r, nh * nr), &f(sink, nh), &f(gate, nh * hd), &kc, &vc, &kc_new, &vc_new, &bias, &f(out, nh * hd), &0u64,
                    &((pos + t0) as u32), &(n as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
                ])?;
            }
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    fn ink_attn_prefill_pos(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos_ptr: u64, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill_pos: unsupported hd={hd}");
        self.run("ink_attn_prefill", &[0, (hd / 32) as u32], [nt.div_ceil(4), nh, 1], &[
            &q, &r, &sink, &gate, &kc, &vc, &kc_new, &vc_new, &bias, &out, &pos_ptr,
            &0u32, &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
        ])
    }
    fn has_dspark_gpu(&self) -> bool { true }
    fn dspark_mix_norm(
        &self, feats: u64, fuse_sm: u64, norms: u64, out_layers: u64, xq_layers: u64, ctx_cache: u64,
        nt: usize, keep: usize, n: usize, n_layer: usize, pos0: usize, xq_layer_stride: usize, eps: f32,
    ) -> anyhow::Result<()> {
        self.run("dspark_mix_norm", &[self.0.llama], [keep, n_layer + 1, 1], &[
            &feats, &fuse_sm, &norms, &out_layers, &xq_layers, &ctx_cache,
            &(nt as u32), &(keep as u32), &(n as u32), &(n_layer as u32), &(pos0 as u32), &(xq_layer_stride as u32), &eps,
        ])
    }
    fn dspark_markov(
        &self, w1: u64, state: u64, hidden: u64, ctx_cache: u64, joint_in: u64, joint: u64, bias: u64,
        latent: u64, drafts: u64, pos_anchor: u64, r: usize, n: usize, step: usize, nv: usize, vrows: usize,
        mode: u32, w1_ty: u32,
    ) -> anyhow::Result<()> {
        let grid_x = match mode {
            0 => (2 * r + 2 * n).div_ceil(256),
            1 => r.div_ceil(256),
            _ => nv.div_ceil(256),
        };
        self.run("dspark_markov", &[], [grid_x, 1, 1], &[
            &w1, &state, &hidden, &ctx_cache, &joint_in, &joint, &bias, &latent, &drafts, &pos_anchor,
            &(r as u32), &(n as u32), &(step as u32), &(nv as u32), &(vrows as u32), &mode, &w1_ty,
        ])
    }
    fn ink_attn_verify(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64,
        bias: u64, sc: u64, out: u64, att_xq: u64, pos_ptr: u64, pos: usize, nt: usize,
        nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize, splits: usize,
    ) -> anyhow::Result<Option<u64>> {
        if hd != 128 || nkv == 0 || nh % nkv != 0 || self.0.kv_k_mode >= 4 || self.0.kv_v_mode >= 4 {
            return Ok(None);
        }
        let g = nh / nkv;
        if !(1..=4).contains(&g) || splits == 0 {
            return Ok(None);
        }
        let xq = if self.0.llama != 0 { 0 } else { att_xq };
        if splits == 1 {
            self.run("ink_attn_verify_1p", &[0, 1u32, g as u32], [nh, nt, 1], &[
                &q, &r, &sink, &gate, &kc, &vc, &kc_new, &vc_new, &bias, &out, &xq, &pos_ptr,
                &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
            ])?;
            return Ok(Some(xq));
        }
        let (nt_blk, gx) = if nt == 3 && g == 3 && splits >= 8 { (3u32, nkv) } else { (1u32, nkv * nt) };
        self.run("ink_attn_verify", &[0, g as u32, nt_blk], [gx, splits, 1], &[
            &q, &r, &sink, &kc, &vc, &kc_new, &vc_new, &bias, &sc, &pos_ptr,
            &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
        ])?;
        self.run("ink_attn_verify_merge", &[], [nh, nt, 1], &[
            &sc, &gate, &out, &xq, &(splits as u32), &(hd as u32), &(nh as u32), &(nt as u32),
        ])?;
        Ok(Some(xq))
    }
    fn ink_conv_fused(
        &self, cur: u64, wts: u64, w: u64, taps: u64, hist: u64, conv_log: u64, o: u64, add_res: u64,
        n: usize, nc: usize, per: usize, nt: usize, ne: usize,
    ) -> anyhow::Result<()> {
        ensure!(nc <= 8, "ink_conv_fused: nc={nc} > 8");
        self.run("ink_conv_fused", &[], [n.div_ceil(64), 1, 1], &[
            &cur, &wts, &w, &taps, &hist, &conv_log, &o, &add_res,
            &(n as u32), &(nc as u32), &(per as u32), &(nt as u32), &(ne as u32),
        ])
    }
    fn ink_commit_verify(
        &self, ptrs: u64, hist_bak: u64, conv_log: u64, swa_kc_log: u64, swa_vc_log: u64,
        n_slot: usize, kw: usize, n: usize, hm: usize, verify_max: usize,
        pos0: usize, keep: usize, nt: usize, n_swa: usize, rk: usize, rv: usize, mode: u32,
    ) -> anyhow::Result<bool> {
        if rk % 4 != 0 || rv % 4 != 0 { return Ok(false); }
        let gy = if mode == 0 { 4 } else { 6 };
        self.run("ink_commit_verify", &[], [n_slot, gy, 1], &[
            &ptrs, &hist_bak, &conv_log, &swa_kc_log, &swa_vc_log,
            &(kw as u32), &(n as u32), &(hm as u32), &(verify_max as u32),
            &(pos0 as u32), &(keep as u32), &(nt as u32), &(n_swa.max(1) as u32),
            &((rk / 4) as u32), &((rv / 4) as u32), &mode,
        ])?;
        Ok(true)
    }
    fn ink_mix_norm_q(
        &self, blocks: u64, nb: usize, cur: u64, q: u64, nw: u64, o: u64, xq: u64,
        n: usize, nt: usize, n_in: usize, n_w: usize, n_n: usize, xq_stride_bytes: usize, eps: f32,
    ) -> anyhow::Result<()> {
        let nb_spec = if nb <= 4 { nb as u32 } else { 255u32 };
        self.run("ink_mix_norm_q", &[self.0.llama, nb_spec], [n_n, nt, 1], &[
            &blocks, &cur, &q, &nw, &o, &xq,
            &(nb as u32), &(n as u32), &(nt as u32), &(n_in as u32), &(n_w as u32), &(xq_stride_bytes as u32), &eps,
        ])
    }
    fn dspark_attn_q(
        &self, q: u64, kc: u64, vc: u64, out: u64, scratch: u64, step_full: u64,
        n_head: usize, n_head_kv: usize, head_dim: usize, scale: f32, bs: usize, xq: u64, window: usize, splits: usize,
    ) -> anyhow::Result<u64> {
        let g = n_head / n_head_kv.max(1);
        if head_dim == 128 && bs <= 8 && n_head % n_head_kv == 0 && (1..=8).contains(&g) && self.0.kv_k_mode < 4 && self.0.kv_v_mode < 4 && self.0.llama == 0 {
            if splits == 1 {
                let z = 0u64;
                self.run("ink_attn_verify_1p", &[0u32, 0u32, g as u32], [n_head, bs, 1], &[
                    &q, &z, &z, &z, &kc, &vc, &z, &z, &z, &out, &xq, &step_full,
                    &scale.to_bits(), &(bs as u32), &(n_head as u32), &(n_head_kv as u32), &0u32, &0u32, &0u32, &(window as u32),
                ])?;
                return Ok(xq);
            }
            let sp = splits.max(1);
            let (nt_blk, gx) = if bs == 3 && g == 3 && sp >= 8 { (3u32, n_head_kv) } else { (1u32, n_head_kv * bs) };
            self.run("dspark_attn", &[0u32, g as u32, nt_blk], [gx, sp, 1], &[
                &q, &kc, &vc, &scratch, &step_full,
                &(bs as u32), &(n_head as u32), &(n_head_kv as u32), &(window as u32), &scale,
            ])?;
            self.run("ink_attn_verify_merge", &[], [n_head, bs, 1], &[
                &scratch, &0u64, &out, &xq,
                &(sp as u32), &(head_dim as u32), &(n_head as u32), &(bs as u32),
            ])?;
            return Ok(xq);
        }
        self.attn_decode_q(q, kc, vc, 0, out, scratch, step_full, n_head, n_head_kv, head_dim, scale, i32::MAX, bs, xq, 0, 0, 0, window)
    }
    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        let per = nh / nkv.max(1);
        ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && (1..=8).contains(&per), "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
        self.run("attn_sel", &[0, hd as u32, per as u32, (32 * per) as u32], [nt, nkv, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(nh as u32), &(nkv as u32), &(ns as u32), &scale])
    }
    fn vit_norm(&self, x: u64, out: u64, w: u64, b: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        self.run("vit_norm", &[], [rows, 1, 1], &[&x, &out, &w, &b, &(n as u32), &eps])
    }
    fn vit_bias(&self, y: u64, stride: usize, bias: u64, rows: usize, cols: usize, act: i32) -> anyhow::Result<()> {
        self.run("vit_bias", &[], [cols.div_ceil(256), rows, 1], &[&y, &bias, &(stride as u32), &(cols as u32), &act])
    }
    fn vit_rope(&self, x: u64, n: usize, nh: usize, hd: usize, m: usize, mx: usize, base: f32) -> anyhow::Result<()> {
        let ts = base.powf(-2.0 / (hd / 2) as f32);
        self.run("vit_rope", &[], [n, 1, 1], &[&x, &(nh as u32), &(hd as u32), &(m as u32), &(mx as u32), &ts])
    }
    fn vit_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128, "vit_attn: head dim {hd} not supported");
        // Cooperative matrices: the head padded to 80 (STRATA_VIT_SCALAR=1 keeps the scalar kernel).
        if self.0.coop && hd <= 80 && hd % 8 == 0 && std::env::var_os("STRATA_VIT_SCALAR").is_none() {
            return self.run("vit_attn_cm", &[], [n.div_ceil(64), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &(hd as u32), &scale]);
        }
        self.run("vit_attn", &[0, hd as u32], [n.div_ceil(32), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &scale])
    }
    fn ink_ffn_sum_n(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, nt: usize, cpu: u64) -> anyhow::Result<()> {
        self.run("ink_ffn_sum", &[], [n.div_ceil(256), nt, 1], &[&acc, &d, &wts, &cpu, &(ne as u32), &(n as u32)])
    }
    fn ink_route(&self, logits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64, n_expert: usize, k: usize, exp_scale: f32, rows: usize) -> anyhow::Result<()> {
        ensure!(n_expert <= 512 && k <= 32, "ink_route: n_expert={n_expert} k={k}");
        self.run("ink_route", &[], [rows, 1, 1], &[&logits, &bias, &ids, &wts, &gu_sc, &dn_sc, &gsc_out, &(n_expert as u32), &(k as u32), &exp_scale])
    }
    fn ink_moe_ffn(
        &self,
        rlogits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64,
        n_expert: usize, k: usize, exp_scale: f32, nt: usize,
        gu_ty: GgmlType, gu_rows: usize, gu_cols: usize, gu_w: u64, gu_stride: usize,
        dn_ty: GgmlType, dn_rows: usize, dn_cols: usize, dn_w: u64, dn_stride: usize,
        hn: u64, n: usize, xh: u64, y: u64, xq: u64, d: u64,
        nf: usize, beta: f32, lin_beta: f32,
    ) -> anyhow::Result<()> {
        let np = nt * k;
        if nt >= 2 && nt <= 4 && k <= 8 && n_expert <= 512 && !gu_ty.float_x() && !dn_ty.float_x() && nf % 32 == 0 && xh != 0 {
            let gu_nc = gemv_cols(self.0.llama, gu_ty, gu_cols)?;
            let dn_nc = gemv_cols(self.0.llama, dn_ty, dn_cols)?;
            let (gu_k, gu_spec, gu_rpw, gu_gx) = self.moe_gemv_plan(gu_ty, gu_rows, gu_cols, nt, true);
            let (dn_k, dn_spec, dn_rpw, dn_gx) = self.moe_gemv_plan(dn_ty, dn_rows, dn_cols, nt, true);
            let (ind_buf, ind_addr) = {
                let st = self.0.st();
                (st.moe_ind.0, st.moe_ind.2)
            };
            let uniq_ids = ind_addr;
            let uniq_masks = ind_addr + 128;
            let ind_args = ind_addr + 256;
            self.run(
                "ink_route_compact", &[], [1, 1, 1],
                &[
                    &rlogits, &bias, &ids, &wts, &gu_sc, &dn_sc, &gsc_out,
                    &uniq_ids, &uniq_masks, &ind_args,
                    &(n_expert as u32), &(k as u32), &exp_scale, &(nt as u32), &(gu_gx as u32), &(dn_gx as u32),
                ],
            )?;
            {
                let mut st = self.0.st();
                let cb = self.0.cb(&mut st)?;
                self.0.barrier_indirect(cb);
            }
            self.run_indirect(
                gu_k, &gu_spec, ind_buf, 256,
                &[&gu_w, &uniq_ids, &xh, &y, &(gu_stride as u64), &uniq_masks, &0u64, &(gu_rows as u32), &gu_nc, &(k as u32), &(nt as u32), &(gu_rpw as u32)],
            )?;
            self.situ_q(y, nf, np, gsc_out, beta, lin_beta, xq)?;
            self.run_indirect(
                dn_k, &dn_spec, ind_buf, 268,
                &[&dn_w, &uniq_ids, &xq, &d, &(dn_stride as u64), &uniq_masks, &0u64, &(dn_rows as u32), &dn_nc, &1u32, &(np as u32), &(dn_rpw as u32)],
            )?;
            return Ok(());
        }
        self.ink_route(rlogits, bias, ids, wts, gu_sc, dn_sc, gsc_out, n_expert, k, exp_scale, nt)?;
        self.moe_gemv(gu_ty, gu_rows, gu_cols, gu_w, gu_stride, ids, np, hn, n, k, y, None, xh)?;
        if dn_ty.float_x() || nf % 32 != 0 {
            self.situ(y, nf, np, gsc_out, beta, lin_beta)?;
            self.moe_gemv_dup(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, ids, np, y, 2 * nf, 1, d, None, 0, nt)
        } else {
            self.situ_q(y, nf, np, gsc_out, beta, lin_beta, xq)?;
            self.moe_gemv_dup(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, ids, np, y, 2 * nf, 1, d, None, xq, nt)
        }
    }
    fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
        // A block is one workgroup of at most 128 invocations (what every Vulkan device takes) and 16 KB of shared floats.
        ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on Vulkan");
        self.run("hadamard", &[self.0.llama, block as u32, block.min(128) as u32], [n / block, rows, 1], &[&x, &u, &s, &perm, &out, &(n as u32), &(1.0 / (block as f32).sqrt())])
    }
    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        self.run("ssm_gates", &[], [n.div_ceil(256), 1, 1], &[&beta, &g, &dt_bias, &a, &(n as u32), &(nv as u32)])
    }
    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(nn as u32), &eps, &0u64])
    }
    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), states.len(), 1], &[&qkv, &0u64, &w, &y, &(ch as u32), &(kw as u32), &0u32, &eps, &tab])
    }
    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let (nc, sgs, rows) = self.delta_cfg(dk, dv)?;
        self.run("deltanet", &self.delta_spec(1, nc, sgs, false), [nv, dv.div_ceil(8 * rows), states.len()], &[&y, &0u64, &beta, &g, &o, &0u64, &0u64, &0u64, &tab, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &1u32, &(ych as u32), &0u32])
    }
    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.deltanet_strided(y, s, beta, g, dt_bias, a, o, nk, nv, interleave, dk, dv, scale, t, ych, snap, nsnap, 1)
    }
    fn delta_snap_stride(&self) -> usize { crate::gpu_model::SNAP_STRIDE }
    fn deltanet_strided(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize, snap_stride: usize) -> anyhow::Result<()> {
        if t >= 16 && nsnap == 0 && dk == 128 && dv % 16 == 0 && self.0.delta_sg >= 16
            && std::env::var_os("STRATA_VK_NO_DELTA_CHUNK").is_none()
        {
            return self.run("deltanet_chunk", &[], [nv, dv / 16, 1], &[
                &y, &s, &beta, &g, &o, &dt_bias, &a,
                &(nk as u32), &(nv as u32), &(interleave as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32),
            ]);
        }
        let (nc, sgs, rows) = self.delta_cfg(dk, dv)?;  // rows: state rows per workgroup / 8, as before
        let spec = self.delta_spec(snap_stride, nc, sgs, true);
        self.run("deltanet", &spec, [nv, dv.div_ceil(8 * rows), 1], &[&y, &s, &beta, &g, &o, &snap, &dt_bias, &a, &0u64, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32), &(nsnap as u32)])
    }
    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.run("conv_seq", &[], [(t * ch).div_ceil(256), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(t as u32)])?;
        self.run("conv_state", &[], [ch.div_ceil(256), 1, 1], &[&qkv, &state, &snap, &(ch as u32), &(kw as u32), &(t as u32), &(nsnap as u32)])
    }
    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()> {
        self.run("dflash2_conv", &[], [h.div_ceil(256), t, 1], &[&x, &dyn_w, &base, &out, &(h as u32), &(gs as u32), &(k as u32), &(t as u32), &(part as u32)])
    }
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        let name = match hd { 64 => "attn_prefill_64", 128 => "attn_prefill_128", 256 => "attn_prefill_256",
            _ => anyhow::bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)") };
        if t == 0 { return Ok(()); }
        // A chunk's prefill attention is t * (pos + t) query-key pairs, which can grow past amdgpu's 10 s job timeout
        // at a long context. Cut it into query slices, each its own submit, so no one job runs that long. The budget
        // is query-key pairs per slice; STRATA_VK_ATTN_BUDGET overrides it (0 turns slicing off). 2^30 does not split
        // the reported chunk 4096 at position 131072, so the default is 2^28: about 0.45 s on the 3060, and about
        // 3.5 s at the 8x slower AMD pace the report implies. That is the cooperative-matrix kernel. Without
        // cooperative matrices (tiled, dp, llama numerics) a pair costs about 8x more: measured 13 ns on the 3060
        // (attn_prefill_tile, Flash-Next, q8 KV), so 2^28 did not split chunk 4096 below position 61440 while one
        // job there already ran 2.5 s on the 3060 and past 10 s on RDNA2 (#42). Their default is 2^25, 0.44 s on
        // the 3060.
        // ponytail: fixed budgets from one card; time the first slice and adapt if a slower device still resets.
        let pos = self.step_pos(step)?;
        let default = if self.0.coop && self.0.llama == 0 { 1 << 28 } else { 1 << 25 };
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default);
        let per_slice = if budget == 0 { t } else { (budget / pos.saturating_add(t).max(1)).max(1).min(t) };
        let sliced = per_slice < t;
        let coop_fits = self.0.coop
            && spv_smem::shared_bytes_split(name, &[], self.0.kv_k_mode, self.0.kv_v_mode)? <= self.0.smem_limit;
        let run = |q_off: usize, n: usize| -> anyhow::Result<()> {
            let q = q + (4 * nh * hd) as u64 * q_off as u64;
            let out = out + (4 * nh * hd) as u64 * q_off as u64;
            let qg = if qg != 0 { qg + (4 * nh * 2 * hd) as u64 * q_off as u64 } else { 0 };
            if self.0.llama != 0 {
                return self.run("attn_prefill_llama", &[0, hd as u32], [n, nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            if !coop_fits {
                if self.0.dp_tile {
                    // One workgroup: 32 (query, head) tasks of one KV head, sharing a 32 KB K/V tile. hper query heads
                    // per KV head, bq queries each; h groups when there are more than 32 heads per KV head.
                    let g = nh / nkv;
                    let hper = g.min(32);
                    let bq = 32 / hper;
                    let hgroups = g.div_ceil(hper);
                    return self.run("attn_prefill_tile", &[0, hd as u32], [n.div_ceil(bq), nkv * hgroups, 1],
                        &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32),
                          &(bq as u32), &(hper as u32), &(hgroups as u32), &(q_off as u32), &sink, &(win as i32)]);
                }
                return self.run("attn_prefill_dp", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            self.run(name, &[], [n.div_ceil(64), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)])
        };
        for q_off in (0..t).step_by(per_slice) {
            run(q_off, per_slice.min(t - q_off))?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        self.run("moe_combine_seq", &[], [(t * n).div_ceil(256), 1, 1], &[&x, &ye, &wts, &inv, &sh, &sg, &(k as u32), &(n as u32), &(t as u32)])
    }
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &0u64, &0u32])
    }
    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        // llama numerics take one scale per 256 values, more than a head.
        if self.0.llama != 0 || n % 32 != 0 { self.norm_gate(o, w, z, n, heads, eps)?; return Ok(0); }
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &0u32])?;
        Ok(xq)
    }
    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 || n % 32 != 0 { 0 } else { xq };
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &1u32])?;
        Ok(xq)
    }
    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> { self.run("hc_silu", &[], [n.div_ceil(256), 1, 1], &[&x, &sc, &(n as u32)]) }
    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("hc_mix", &[], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &(n as u32), &(hc as u32)])
    }
    fn hc_norm_xq(&self, n: usize) -> bool { n % 32 == 0 && (self.0.llama == 0 || n % 256 == 0) }
    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        if hc == 0 || nt == 0 { return Ok(()); }
        if hc >= 256 || (clear && cnt == 0) {
            self.hc_write(r, out, inj, n, hc, nt, clear)?;
            return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
        }
        let inline_xq = xq != 0 && n % 32 == 0 && (self.0.llama == 0 || n % 256 == 0);
        let q = if inline_xq { xq } else { 0u64 };
        self.run("hc_write_norm", &[self.0.llama], [hc, nt, 1],
            &[&r, &out, &inj, &w, &xn, &q, &cnt, &(n as u32), &(hc as u32), &(clear as u32), &eps])?;
        if xq != 0 && !inline_xq { self.quant_xq(xn, hc * n, hc * n, nt, xq)?; }
        Ok(())
    }
    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        if xq == 0 || hc >= 256 || n % 32 != 0 || (self.0.llama != 0 && n % 256 != 0) {
            self.hc_mix(xn, g, out, n, hc, nt)?;
            if xq != 0 { self.quant_xq(out, n, n, nt, xq)?; }
            return Ok(());
        }
        self.run("hc_mix_q", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &xq, &(n as u32), &(hc as u32)])
    }
    fn hc_up_mix_q(&self, up: &GpuTensor, lo: u64, xn: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<bool> {
        if self.0.llama != 0 || up.ty != GgmlType::Q8_0 || up.rows != hc * n
            || up.cols == 0 || up.cols > 1024 || up.cols % 256 != 0
            || n % 32 != 0 || hc == 0 || hc > 16 || nt == 0
        {
            return Ok(false);
        }
        let (nt_spec, gy) = if nt <= 4 { (nt as u32, 1usize) } else { (1u32, nt) };
        self.run("hc_up_mix_q", &[self.0.llama, nt_spec], [n / 32, gy, 1], &[
            &up.ptr, &lo, &xn, &out, &xq,
            &(up.cols as u32), &(n as u32), &(hc as u32), &up.scale, &(nt as u32),
        ])?;
        Ok(true)
    }
    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        self.run("hc_write", &[], [n.div_ceil(256), nt, 1], &[&r, &out, &inj, &(n as u32), &(hc as u32), &(clear as u32)])
    }
    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_gate", &[], [hc, nt, 1], &[&key, &query, &value, &gated, &(n as u32)])
    }
    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_conv", &[], [d.div_ceil(256), 1, 1], &[&r, &gated, &norm, &kw, &ring, &step, &(d as u32), &(nt as u32)])
    }
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        // q8/q4: each subgroup quantizes one 32-value block of one row.
        ensure!((self.0.kv_k_mode == 0 && self.0.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        let turbo = self.0.kv_k_mode >= 4 || self.0.kv_v_mode >= 4;
        ensure!(!turbo || hd % 128 == 0, "turbo KV cache: head_dim {hd} is not a multiple of 128");
        self.run("kv_store", &[], [(n * t).div_ceil(256), 1, 1], &[&k, &v, &kc, &vc, &step, &(n as u32), &((n * t) as u32), &(hd as u32)])
    }
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS)
    }
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 { 0 } else { xq };
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS)?;
        Ok(xq)
    }
    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        ensure!(off == 0, "vulkan: QSA under a sliding K/V window is not implemented");
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("qsa_pool", &[], [t / 4 + 1, 1, 1], &[&ik, &ring, &pool, &w, &step, &Ts(ts, self.0.fp64), &(t as u32), &(n_rot as u32), &eps])
    }
    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, _win: usize, _par: bool) -> anyhow::Result<()> {
        // `_win` (a sliding K/V window) is always 0 here: a QSA model on Vulkan opens none (`kv_reserve`).
        self.run("qsa_score", &[], [64, rows.div_ceil(8), 1], &[&q, &pool, &score, &step, &(r0 as i32), &(rows as u32), &(nbs as u32), &(top as u32)])?;
        self.run("qsa_select", &[], [rows, 1, 1], &[&score, &sel, &mask, &step, &(r0 as i32), &(nbs as u32), &(top as u32), &(sst as u32), &(mw as u32)])
    }
    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        self.run("router_topk", topk_spec(n), [t, 1, 1], &[&p, &ids, &wts, &(n as u32), &(k as u32), &extra_scale, &(sigmoid as u32)])
    }
    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()> {
        let _ = (hid, hmin);
        debug_assert_eq!(pid, 0, "the Vulkan backend has no next-layer prefetch");
        ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        self.run("moe_route", topk_spec(n), [1, 1, 1], &[&p, &table, &ids, &wts, &slots, &wh, &h, &mb, &step, &(n as u32), &(k as u32), &extra_scale, &(nh as u32), &(h_off as u32), &(t as u32), &(sigmoid as u32)])
    }
    fn moe_prefetch_supported(&self) -> bool { !self.0.gfx11 && !self.0.igpu }
    fn dense_prefetch_supported(&self) -> bool {
        self.0.rdna2 && std::env::var("STRATA_DENSE_PREFETCH").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0
    }
    fn dense_prefetch(&self, mb: u64, slots: u64, kt: usize, step: u64, ranges: u64, nr: usize) -> anyhow::Result<()> {
        if nr == 0 || !self.dense_prefetch_supported() { return Ok(()); }
        let sink = self.0.st().moe_ind.2 + 508;
        self.run("dense_prefetch", &[], [40, 1, 1], &[
            &mb, &slots, &step, &ranges, &sink, &(kt as u32), &(nr as u32),
        ])
    }
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let err = self.0.st().err.3;
        self.run("moe_combine", &[], [n.div_ceil(256), t, 1], &[&x, &ye, &w, &sh, &sg, &mb, &step, &slots, &err, &(k as u32), &(y_off as u32), &(n as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
    fn moe_down_combine(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, slots: u64, k: usize, h: u64, ye: u64, xq: u64,
                        x: u64, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, t: usize) -> anyhow::Result<()> {
        if t > 1 || xq == 0 || cols % 256 != 0 || k > 32 {  // t > 1 deduplicates shared experts across tokens in moe_gemv
            self.moe_gemv_nm(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq, t)?;
            return self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t);
        }
        // Rows per workgroup as moe_gemv's rows per subgroup: each subgroup takes a slot.
        let (rpw, err) = ((2048 / cols).clamp(1, 8), self.0.st().err.3);
        self.run("moe_down_combine", &self.wspec(ty), [rows.div_ceil(rpw), t, 1], &[&w, &slots, &xq, &(stride as u64), &x, &wh, &sh, &sg, &mb, &step,
            &err, &(rows as u32), &((cols / 256) as u32), &((t * k) as u32), &(k as u32), &(y_off as u32), &(rpw as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
}

impl Vk {
    /// Choose `(rpw, xlds)` for `gemv_q` when `split == 1`: caches quantized `x` (+ precomputed `MIN` sums) in LDS
    /// to eliminate repeated L1/global `xq` loads and `sx` dot products across multi-token dense, `gemvq2`, and LM-head calls.
    fn gemv_q_cfg(&self, ty: GgmlType, tot_rows: usize, cols: usize, nt: usize, split: u32) -> (u32, u32) {
        if split != 1 || cols % 32 != 0 { return (1, 0); }
        if nt == 1 && cols == 256 && tot_rows >= 16384 {
            return (4, 0); // register-only fast path in gemv_q
        }
        let has_tbl = matches!(ty, GgmlType::IQ1S | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S);
        // On RDNA2, Q6_K disables shfl32 and 2x unroll under XLDS, so non-XLDS (387 GB/s) beats XLDS (300 GB/s)
        // on dense projections (<= 16384 rows); keep XLDS RPW=4 only for huge LM heads (> 16384 rows).
        if has_tbl || (ty == GgmlType::Q6K && tot_rows <= 16384) || cols < 1024 || cols > 3072 || nt > 8 { return (1, 0); }
        let has_min = matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K);
        let xlds = if cols <= 2304
            && ((tot_rows >= 6144 && (nt <= 4 || (!has_min && nt <= 8 && self.0.smem_limit >= 24576)))
                || (nt >= 2 && nt <= 4 && (has_min || (cols <= 2048 && tot_rows >= 2048))))
        {
            1u32
        } else {
            0u32
        };
        if xlds == 0 { return (1, 0); }
        let rpw = if tot_rows >= 6144 { 4u32 } else if tot_rows >= 2048 { 2u32 } else { 1u32 };
        (rpw, xlds)
    }

    fn moe_gemv_plan(&self, ty: GgmlType, rows: usize, cols: usize, max_dup: usize, compact: bool) -> (&'static str, Vec<u32>, usize, usize) {
        self.moe_gemv_plan_ex(ty, rows, cols, max_dup, compact, false)
    }

    fn moe_gemv_plan_ex(&self, ty: GgmlType, rows: usize, cols: usize, max_dup: usize, compact: bool, pair: bool) -> (&'static str, Vec<u32>, usize, usize) {
        let lean_max_nm = match max_dup.min(17) {
            0 | 1 => 1u32,
            2..=3 => 3,
            4 => 4,
            5..=8 => 8,
            _ => 17,
        };
        let lean_rpw_num = if self.0.moe_rpw_custom { self.0.moe_rpw_num } else if self.0.rdna2 { 24576 } else { 8192 };
        let lean_rpw = if lean_max_nm > 1 {
            if lean_rpw_num == 0 { 1 } else { (lean_rpw_num / cols).clamp(1, 32) }
        } else {
            (4096 / cols).max(1)
        };
        if !pair && matches!(ty, GgmlType::IQ4NL | GgmlType::Q2_0) && cols == 1152 && lean_max_nm <= 4 {
            let need_lds = (lean_max_nm as usize) * 1296 + 1024;
            if need_lds <= (self.0.smem_limit as usize).min(16384) {
                // Pick the largest multiple-of-4 rpw <= target that evenly divides rows/8 (e.g. 16 or 12 for rows=2304)
                // so no trailing partial workgroup stalls the wave.
                let mut r = ((lean_rpw + 2) / 4).max(1) * 4;
                if rows % 32 == 0 {
                    let row_blocks = rows / 8;
                    while r > 4 && row_blocks % r != 0 { r -= 4; }
                }
                let gx = rows.div_ceil(8 * r);
                let tid = if ty == GgmlType::IQ4NL { 20u32 } else { 42u32 };
                return ("moe_gemv_q8", vec![0, tid, lean_max_nm, compact as u32], r, gx);
            }
        }
        if matches!(ty, GgmlType::IQ1S | GgmlType::IQ1M | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S)
            && cols >= 512 && cols <= 2304 && cols % 256 == 0
            && lean_max_nm <= 4
        {
            let tbl_bytes = match ty {
                GgmlType::IQ2S => 8192usize,
                GgmlType::IQ1S | GgmlType::IQ1M => 5120,
                GgmlType::IQ2XS => 4096,
                GgmlType::IQ3S | GgmlType::IQ2XXS => 2048,
                GgmlType::IQ3XXS => 1024,
                _ => 0,
            };
            let need_lds = (lean_max_nm as usize) * 2592 + tbl_bytes + 16;
            if need_lds <= (self.0.smem_limit as usize).min(20480) {
                let mut r = ((lean_rpw + 2) / 4).max(1) * 4;
                if rows % 32 == 0 {
                    let row_blocks = rows / 8;
                    while r > 4 && row_blocks % r != 0 { r -= 4; }
                }
                let gx = rows.div_ceil(8 * r);
                let ws = self.wspec(ty);
                return ("moe_gemv_iq8", [&ws[..], &[lean_max_nm, compact as u32]].concat(), r, gx);
            }
        }
        // Generic moe_gemv_q fallback: keep max_nm in {1, 4, 8, 17} to match preflight() and avoid mid-decode pipeline stalls.
        let max_nm = match max_dup.min(17) {
            0 | 1 => 1u32,
            2..=4 => 4,
            5..=8 => 8,
            _ => 17,
        };
        let rpw = if max_nm > 1 {
            if self.0.moe_rpw_num == 0 { 1 } else { (self.0.moe_rpw_num / cols).clamp(1, 32) }
        } else {
            (4096 / cols).max(1)
        };
        let ws = self.wspec(ty);
        let spec = if compact {
            [&ws[..], &[max_nm, 1u32]].concat()
        } else {
            [&ws[..], &[max_nm]].concat()
        };
        let gx = rows.div_ceil(8 * rpw);
        ("moe_gemv_q", spec, rpw, gx)
    }

    fn moe_gemv_nm(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, max_dup: usize) -> anyhow::Result<()> {
        ensure!(xg > 0 && k % xg == 0, "moe_gemv: {k} slots in groups of {xg}");
        let (nc, ntok) = (gemv_cols(self.0.llama, ty, cols)?, k / xg);
        let (w2, y2) = pair.unwrap_or((0, 0));
        if ty.float_x() {
            let z = if pair.is_some() { 2 } else { 1 };
            let ws = self.wspec(ty);
            return self.run("moe_gemv_f", &ws, [rows, k, z], &[&w, &ids, &x, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
                &(x_stride as u32), &(rows as u32), &nc, &(xg as u32)]);
        }
        let xq = if xq != 0 { xq } else {
            ensure!(ntok * cols * 9 / 8 <= XQ, "moe_gemv: {ntok} x {cols} inputs do not fit the quantized-x buffer");
            self.quant_xq(x, x_stride, cols, ntok, self.1.addr())?;
            self.1.addr()
        };
        let (kern, spec, rpw, gx) = if k <= 32 {
            self.moe_gemv_plan_ex(ty, rows, cols, max_dup, false, pair.is_some())
        } else {
            let ws = self.wspec(ty);
            let max_nm = match max_dup.min(17) {
                0 | 1 => 1u32,
                2..=4 => 4,
                5..=8 => 8,
                _ => 17,
            };
            let rpw = if max_nm > 1 {
                if self.0.moe_rpw_num == 0 { 1 } else { (self.0.moe_rpw_num / cols).clamp(1, 32) }
            } else {
                (4096 / cols).max(1)
            };
            ("moe_gemv_q", [&ws[..], &[max_nm]].concat(), rpw, rows.div_ceil(8 * rpw))
        };
        let z = if pair.is_some() { 2 } else { 1 };
        self.run(kern, &spec, [gx, k, z], &[&w, &ids, &xq, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
            &(rows as u32), &nc, &(xg as u32), &(ntok as u32), &(rpw as u32)])
    }
}

/// Unique Vulkan heap indices usable by `DEVICE` or `HOST` allocations on an integrated GPU (excluding AMD uncached
/// flags 0xc0). Matches `Inner::buffer`'s fallback from `DEVICE` to `HOST` on APUs with a small BIOS VRAM carveout.
fn igpu_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let ok = |f: vk::MemoryPropertyFlags, want| f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty();
    let mut heaps = Vec::new();
    for i in 0..m.memory_type_count as usize {
        let mt = m.memory_types[i];
        let h = mt.heap_index as usize;
        if h < m.memory_heap_count as usize
            && DEVICE.iter().chain(HOST.iter()).any(|&w| ok(mt.property_flags, w))
            && !heaps.contains(&h)
        {
            heaps.push(h);
        }
    }
    heaps
}

/// The device-local heaps of a discrete GPU. RADV splits VRAM around a resizable BAR smaller than the card (an MI50
/// with an 8 GiB BAR: 24 + 8 GiB), so every heap counts. The first always does; a later one only above 256 MiB: that
/// is the legacy BAR window, which NVIDIA reports beside a first heap already holding all of VRAM (where a split
/// driver has it, leaving it out undercounts by at most 256 MiB).
fn device_local_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for h in 0..m.memory_heap_count as usize {
        let mh = m.memory_heaps[h];
        if mh.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && (v.is_empty() || mh.size > 256 << 20) { v.push(h); }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn igpu_heaps_combines_vram_and_gtt_without_duplicates_or_uncached() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 512 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 256 << 20, flags: vk::MemoryHeapFlags::empty() };
        m.memory_type_count = 5;
        // Heap 0: DEVICE_LOCAL (512 MB BIOS carveout on Radeon 890M)
        m.memory_types[0] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 0 };
        // Heap 0 duplicate: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
        m.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        // Heap 1: GTT HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (16 GB unified LPDDR)
        m.memory_types[2] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 1,
        };
        // Heap 2: AMD device-coherent / uncached only (flags 0xc0) — must be excluded
        m.memory_types[3] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(0xc6),
            heap_index: 2,
        };
        // Heap 1 duplicate: HOST_VISIBLE | HOST_COHERENT
        m.memory_types[4] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        };
        assert_eq!(igpu_heaps(&m), vec![0, 1]);
    }

    #[test]
    fn device_local_heaps_sums_all_heaps_when_vram_is_split_around_the_bar_aperture() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        // Heap 0: main device-local VRAM
        m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        // Heap 1: host/GTT heap
        m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
        // Heap 2: second device-local heap — the BAR-visible window
        // (resizable BAR smaller than total VRAM splits VRAM around the aperture)
        m.memory_heaps[2] = vk::MemoryHeap { size: 8 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        assert_eq!(device_local_heaps(&m), vec![0, 2]);
    }

    #[test]
    fn device_local_heaps_single_heap_card_unchanged() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 2;
        m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
        assert_eq!(device_local_heaps(&m), vec![0]);
    }

    #[test]
    fn device_local_heaps_skips_the_small_bar_window() {
        // NVIDIA without resizable BAR: all of VRAM in heap 0, and a 246 MiB DEVICE_LOCAL window into it in heap 2.
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 12 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 246 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        assert_eq!(device_local_heaps(&m), vec![0]);
    }

    #[test]
    fn topk_rows_shared_memory_fits_16kb() {
        for final_pass in [0u32, 1] {
            let smem = spv_smem::shared_bytes("topk_rows", &[0, final_pass], 0).unwrap();
            assert!(smem <= 16384, "topk_rows pass {final_pass} needs {smem} bytes of shared memory");
        }
    }

    #[test]
    fn vulkan_topk_rows_matches_cpu() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let n = 248_320usize;
        let rows = 4usize;
        let k = 32usize;
        let mut data = vec![0f32; rows * n];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut data {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0;
        }
        // Row 1: deliberate ties
        data[n + 500] = 15.0; data[n + 100] = 15.0; data[n + 90000] = 15.0;
        // Row 2: adversarial — 14 top entries all mapped to thread 0 in workgroup 0 (i = 256 * 32 * m)
        for m in 0..14 { data[2 * n + m * 256 * 32] = 50.0 - m as f32 * 0.25; }
        let buf = vk.alloc(rows * n * 4).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        vk.htod(bytes, &buf, 0).unwrap();
        let got = vk.topk_rows(buf.addr(), n, rows, k).unwrap().expect("Some topk");
        assert_eq!(got.len(), rows * k);
        for r in 0..rows {
            let row = &data[r * n..(r + 1) * n];
            let mut idx: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let expect = &idx[..k];
            let actual = &got[r * k..(r + 1) * k];
            assert_eq!(actual, expect, "row {r} mismatch");
        }
    }

    #[test]
    fn hc_fusion_shared_memory_fits_16kb() {
        assert!(spv_smem::shared_bytes("hc_write_norm", &[0], 0).unwrap() <= 16384);
        assert!(spv_smem::shared_bytes("hc_mix_q", &[0], 0).unwrap() <= 16384);
        for nt in 1u32..=4 {
            assert!(spv_smem::shared_bytes("hc_up_mix_q", &[0, nt], 0).unwrap() <= 16384);
        }
        assert!(spv_smem::shared_bytes("dense_prefetch", &[], 0).unwrap() <= 16384);
    }

    #[test]
    fn vulkan_hc_fusions_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut s_q = 0x9e37_79b9_7f4a_7c15u64;
        let mut rng_f32 = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            }).collect()
        };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let read_u8 = |vk: &Vk, b: &Buf, n: usize| -> Vec<u8> {
            let mut out = vec![0u8; n];
            vk.dtoh(b, 0, &mut out).unwrap();
            out
        };

        let (n, hc, cols, eps) = (2048usize, 4usize, 256usize, 1e-6f32);
        let d = hc * n;
        for nt in [1usize, 4usize] {
            // 1. hc_write_norm + rms_norm_streams vs unfused hc_write + rms_norm + quant_xq
            let r_init = rng_f32(nt * d, 2.0);
            let out_init = rng_f32(nt * n, 1.5);
            let inj = rng_f32(nt * hc, 1.0);
            let w = rng_f32(d, 1.0);
            let xq_bytes = nt * d * 9 / 8;

            let r_ref = vk.alloc(nt * d * 4).unwrap();
            let o_ref = vk.alloc(nt * n * 4).unwrap();
            let inj_b = vk.alloc(nt * hc * 4).unwrap();
            let w_b = vk.alloc(d * 4).unwrap();
            let xn_ref = vk.alloc(nt * d * 4).unwrap();
            let xq_ref = vk.alloc(xq_bytes).unwrap();
            vk.htod(to_bytes(&r_init), &r_ref, 0).unwrap();
            vk.htod(to_bytes(&out_init), &o_ref, 0).unwrap();
            vk.htod(to_bytes(&inj), &inj_b, 0).unwrap();
            vk.htod(to_bytes(&w), &w_b, 0).unwrap();

            vk.hc_write(r_ref.addr(), o_ref.addr(), inj_b.addr(), n, hc, nt, true).unwrap();
            for c in 0..hc {
                let off = 4 * (c * n) as u64;
                vk.rms_norm(r_ref.addr() + off, d, w_b.addr() + off, xn_ref.addr() + off, d, n, nt, eps).unwrap();
            }
            vk.quant_xq(xn_ref.addr(), d, d, nt, xq_ref.addr()).unwrap();

            let r_f = vk.alloc(nt * d * 4).unwrap();
            let o_f = vk.alloc(nt * n * 4).unwrap();
            let xn_f = vk.alloc(nt * d * 4).unwrap();
            let xq_f = vk.alloc(xq_bytes).unwrap();
            let cnt_b = vk.alloc(nt * 4).unwrap();
            vk.memset(&cnt_b).unwrap();
            vk.htod(to_bytes(&r_init), &r_f, 0).unwrap();
            vk.htod(to_bytes(&out_init), &o_f, 0).unwrap();
            vk.hc_write_norm(r_f.addr(), o_f.addr(), inj_b.addr(), w_b.addr(), xn_f.addr(), n, hc, nt, true, eps, cnt_b.addr(), xq_f.addr()).unwrap();

            assert_eq!(read_f32(&vk, &r_f, nt * d), read_f32(&vk, &r_ref, nt * d), "hc_write_norm r mismatch nt={nt}");
            assert_eq!(read_f32(&vk, &o_f, nt * n), vec![0f32; nt * n], "hc_write_norm clear mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &cnt_b, nt * 4), vec![0u8; nt * 4], "hc_write_norm cnt reset mismatch nt={nt}");
            assert_eq!(read_f32(&vk, &xn_f, nt * d), read_f32(&vk, &xn_ref, nt * d), "hc_write_norm xn mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &xq_f, xq_bytes), read_u8(&vk, &xq_ref, xq_bytes), "hc_write_norm xq mismatch nt={nt}");

            // rms_norm_streams (no hc_write)
            let xn_s = vk.alloc(nt * d * 4).unwrap();
            let xq_s = vk.alloc(xq_bytes).unwrap();
            vk.rms_norm_streams(r_ref.addr(), w_b.addr(), xn_s.addr(), n, hc, nt, eps, xq_s.addr()).unwrap();
            assert_eq!(read_f32(&vk, &xn_s, nt * d), read_f32(&vk, &xn_ref, nt * d), "rms_norm_streams xn mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &xq_s, xq_bytes), read_u8(&vk, &xq_ref, xq_bytes), "rms_norm_streams xq mismatch nt={nt}");

            // 2. hc_mix_q vs hc_mix + quant_xq
            let g_vals = rng_f32(nt * d, 2.0);
            let g_b = vk.alloc(nt * d * 4).unwrap();
            vk.htod(to_bytes(&g_vals), &g_b, 0).unwrap();
            let hq_bytes = nt * n * 9 / 8;
            let h_ref = vk.alloc(nt * n * 4).unwrap();
            let hq_ref = vk.alloc(hq_bytes).unwrap();
            vk.hc_mix(xn_ref.addr(), g_b.addr(), h_ref.addr(), n, hc, nt).unwrap();
            vk.quant_xq(h_ref.addr(), n, n, nt, hq_ref.addr()).unwrap();
            let h_f = vk.alloc(nt * n * 4).unwrap();
            let hq_f = vk.alloc(hq_bytes).unwrap();
            vk.hc_mix_q(xn_ref.addr(), g_b.addr(), h_f.addr(), n, hc, nt, hq_f.addr()).unwrap();
            assert_eq!(read_f32(&vk, &h_f, nt * n), read_f32(&vk, &h_ref, nt * n), "hc_mix_q out mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &hq_f, hq_bytes), read_u8(&vk, &hq_ref, hq_bytes), "hc_mix_q xq mismatch nt={nt}");

            // 3. gemvq2_silu & hc_up_mix_q with real quantized Q8_0 weights
            let make_q8_0 = |rows: usize, cols: usize, rng: &mut u64| -> Vec<u8> {
                let nb = cols / 32;
                let mut raw = vec![0u8; rows * nb * 34];
                for blk in raw.chunks_exact_mut(34) {
                    *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
                    let d_f16 = half::f16::from_f32((((*rng >> 40) as f32 / (1u64 << 24) as f32) * 0.1) + 0.01);
                    blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
                    for b in &mut blk[2..] {
                        *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
                        *b = (*rng >> 56) as u8;
                    }
                }
                raw
            };
            // gemvq2_silu
            let wa_bytes = make_q8_0(cols, d, &mut s_q);
            let wb_bytes = make_q8_0(hc, d, &mut s_q);
            let wa_b = vk.alloc(wa_bytes.len()).unwrap();
            let wb_b = vk.alloc(wb_bytes.len()).unwrap();
            vk.htod(&wa_bytes, &wa_b, 0).unwrap();
            vk.htod(&wb_bytes, &wb_b, 0).unwrap();
            let ta = GpuTensor::new(GgmlType::Q8_0, cols, d, wa_b);
            let tb = GpuTensor::new(GgmlType::Q8_0, hc, d, wb_b);
            let ya_ref = vk.alloc(nt * cols * 4).unwrap();
            let yb_ref = vk.alloc(nt * hc * 4).unwrap();
            let ya_f = vk.alloc(nt * cols * 4).unwrap();
            let yb_f = vk.alloc(nt * hc * 4).unwrap();
            vk.gemvq2(&ta, &tb, xn_ref.addr(), d, xq_ref.addr(), ya_ref.addr(), yb_ref.addr(), nt).unwrap();
            vk.hc_silu(ya_ref.addr(), 1.0 / hc as f32, nt * cols).unwrap();
            assert!(vk.gemvq2_silu(&ta, &tb, xn_ref.addr(), xq_ref.addr(), ya_f.addr(), yb_f.addr(), 1.0 / hc as f32, nt).unwrap());
            assert_eq!(read_f32(&vk, &ya_f, nt * cols), read_f32(&vk, &ya_ref, nt * cols), "gemvq2_silu ya mismatch nt={nt}");
            assert_eq!(read_f32(&vk, &yb_f, nt * hc), read_f32(&vk, &yb_ref, nt * hc), "gemvq2_silu yb mismatch nt={nt}");

            // hc_up_mix_q vs unfused gemvq + hc_mix_q
            let wup_bytes = make_q8_0(d, cols, &mut s_q);
            let wup_b = vk.alloc(wup_bytes.len()).unwrap();
            vk.htod(&wup_bytes, &wup_b, 0).unwrap();
            let tup = GpuTensor::new(GgmlType::Q8_0, d, cols, wup_b);
            let hg_ref = vk.alloc(nt * d * 4).unwrap();
            let hout_ref = vk.alloc(nt * n * 4).unwrap();
            let hout_q_ref = vk.alloc(hq_bytes).unwrap();
            let hout_f = vk.alloc(nt * n * 4).unwrap();
            let hout_q_f = vk.alloc(hq_bytes).unwrap();
            vk.gemvq(&tup, ya_ref.addr(), cols, 0, hg_ref.addr(), d, nt).unwrap();
            vk.hc_mix_q(xn_ref.addr(), hg_ref.addr(), hout_ref.addr(), n, hc, nt, hout_q_ref.addr()).unwrap();
            assert!(vk.hc_up_mix_q(&tup, ya_ref.addr(), xn_ref.addr(), hout_f.addr(), n, hc, nt, hout_q_f.addr()).unwrap());
            let got_out = read_f32(&vk, &hout_f, nt * n);
            let ref_out = read_f32(&vk, &hout_ref, nt * n);
            let max_err = got_out.iter().zip(&ref_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err <= 1e-6, "hc_up_mix_q out max_err={max_err} nt={nt}");
            let got_q = read_u8(&vk, &hout_q_f, hq_bytes);
            let ref_q = read_u8(&vk, &hout_q_ref, hq_bytes);
            let q_len = nt * n;
            let max_qi = got_q[..q_len].iter().zip(&ref_q[..q_len])
                .map(|(&a, &b)| ((a as i8) as i32 - (b as i8) as i32).abs()).max().unwrap_or(0);
            assert!(max_qi <= 1, "hc_up_mix_q xq int8 max_diff={max_qi} nt={nt}");
            let got_sc: &[f32] = unsafe { std::slice::from_raw_parts(got_q[q_len..].as_ptr().cast(), (hq_bytes - q_len) / 4) };
            let ref_sc: &[f32] = unsafe { std::slice::from_raw_parts(ref_q[q_len..].as_ptr().cast(), (hq_bytes - q_len) / 4) };
            let max_sc = got_sc.iter().zip(ref_sc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_sc <= 1e-6, "hc_up_mix_q xq scale max_err={max_sc} nt={nt}");
        }
    }

    #[test]
    fn vulkan_moe_gemv_q_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0xfeed_face_cafe_babeu64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        // 32 slots across 4 tokens (8 experts/token) with deliberate duplicates (nm=1, 2, 3, 4) and -1 misses.
        let ids: [i32; 32] = [
            0, 1, 2, -1, 3, 4, 5, 6,
            0, 7, 2, 8, -1, 9, 10, 11,
            0, 1, 12, 13, 14, -1, 15, 3,
            0, 2, 7, 15, 16, 17, -1, 18,
        ];
        let ids_b = vk.alloc(ids.len() * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4) }, &ids_b, 0).unwrap();

        let n_exp = 20usize;
        for &(ty, rows, cols, xg, use_pair) in &[
            (GgmlType::IQ3XXS, 256usize, 512usize, 1usize, false),   // down (nsb == 2)
            (GgmlType::Q4K,    256usize, 512usize, 1usize, false),   // down (nsb == 2 + MIN == true)
            (GgmlType::IQ3XXS, 256usize, 2048usize, 8usize, true),   // gate+up pair (nsb == 8 + z=2)
            (GgmlType::IQ3S,   256usize, 2048usize, 8usize, true),
            (GgmlType::IQ2S,   256usize, 2048usize, 8usize, true),
            (GgmlType::IQ2XXS, 256usize, 512usize, 1usize, false),
            (GgmlType::IQ1M,   256usize, 2048usize, 8usize, true),
        ] {
            let ntok = ids.len() / xg;
            let row_bytes = (cols / ty.block_elems()) * ty.block_bytes();
            let stride = rows * row_bytes;
            let z = if use_pair { 2usize } else { 1usize };
            let mut w_raw = vec![0u8; z * n_exp * stride];
            for blk in w_raw.chunks_exact_mut(ty.block_bytes()) {
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.05) + 0.005);
                if ty != GgmlType::IQ1M {
                    blk[0..2].copy_from_slice(&d0.to_le_bytes());
                }
                if ty == GgmlType::Q4K {
                    let dm = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.02) + 0.001);
                    blk[2..4].copy_from_slice(&dm.to_le_bytes());
                }
                let start = if ty == GgmlType::Q4K { 4 } else if ty == GgmlType::IQ1M { 0 } else { 2 };
                for b in &mut blk[start..] { *b = (next() >> 56) as u8; }
                if ty == GgmlType::IQ1M {
                    // Keep scale top nibbles finite (avoid NaN/Inf f16 exponent 0x1f in d0).
                    blk[55] = (blk[55] & 0x0Fu8) | 0x30u8;
                }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let x_vals: Vec<f32> = (0..ntok * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(x_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let xq_b = vk.alloc(ntok * cols * 9 / 8).unwrap();
            vk.quant_xq(x_b.addr(), cols, cols, ntok, xq_b.addr()).unwrap();

            let y_elems = z * ids.len() * rows;
            let y_ref = vk.alloc(y_elems * 4).unwrap();
            let y_got = vk.alloc(y_elems * 4).unwrap();
            vk.memset(&y_ref).unwrap();
            vk.memset(&y_got).unwrap();
            let pair_off = if use_pair { Some(((n_exp * stride) as i64, (ids.len() * rows * 4) as i64)) } else { None };
            // Reference: max_dup = 1 (no dedup, single-slot path) vs max_dup = 4 (ballot dedup + rpw > 1)
            vk.moe_gemv_nm(ty, rows, cols, w_b.addr(), stride, ids_b.addr(), ids.len(), x_b.addr(), cols, xg, y_ref.addr(), pair_off, xq_b.addr(), 1).unwrap();
            vk.moe_gemv_nm(ty, rows, cols, w_b.addr(), stride, ids_b.addr(), ids.len(), x_b.addr(), cols, xg, y_got.addr(), pair_off, xq_b.addr(), 4).unwrap();
            let got = read_f32(&vk, &y_got, y_elems);
            let exp = read_f32(&vk, &y_ref, y_elems);
            let scale = exp.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            let max_rel = got.iter().zip(&exp)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0.0f32, f32::max);
            assert!(max_rel <= 1e-6, "moe_gemv_q mismatch ty={:?} {}x{} xg={} pair={} max_rel={}", ty, rows, cols, xg, use_pair, max_rel);
        }
    }

    #[test]
    fn vulkan_ink_moe_ffn_compact_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0xcafe_babe_1234_5678u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let (n, nf, n_exp, k) = (2304usize, 1152usize, 128usize, 8usize);
        let fill_q = |ty: GgmlType, rows: usize, cols: usize, next: &mut dyn FnMut() -> u64| -> (Vec<u8>, usize) {
            let rb = (cols / ty.block_elems()) * ty.block_bytes();
            let stride = rows * rb;
            let mut raw = vec![0u8; n_exp * stride];
            for blk in raw.chunks_exact_mut(ty.block_bytes()) {
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.04) + 0.005);
                blk[0..2].copy_from_slice(&d0.to_le_bytes());
                for b in &mut blk[2..] { *b = (next() >> 56) as u8; }
            }
            (raw, stride)
        };
        for &(gu_ty, dn_ty, nt) in &[
            (GgmlType::IQ3S, GgmlType::IQ4NL, 3usize),
            (GgmlType::IQ2S, GgmlType::Q2_0, 3usize),
            (GgmlType::IQ3XXS, GgmlType::IQ4NL, 4usize),
            (GgmlType::IQ2XS, GgmlType::IQ4NL, 2usize),
        ] {
            let np = nt * k;
            let (gu_raw, gu_stride) = fill_q(gu_ty, 2 * nf, n, &mut next);
            let (dn_raw, dn_stride) = fill_q(dn_ty, n, nf, &mut next);
            let gu_b = vk.alloc(gu_raw.len()).unwrap();
            let dn_b = vk.alloc(dn_raw.len()).unwrap();
            vk.htod(&gu_raw, &gu_b, 0).unwrap();
            vk.htod(&dn_raw, &dn_b, 0).unwrap();
            // Craft router logits with deliberate duplicate top-k experts across tokens
            let mut rlogits = vec![0f32; nt * n_exp];
            for t in 0..nt {
                for e in 0..n_exp {
                    let base = if e < 12 { 1.5 } else { -1.0 };
                    rlogits[t * n_exp + e] = base + ((next() >> 40) as f32 / (1u64 << 24) as f32);
                }
            }
            let bias: Vec<f32> = (0..n_exp).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.2 - 0.1).collect();
            let gu_sc: Vec<f32> = (0..n_exp).map(|_| 0.8 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.4).collect();
            let dn_sc: Vec<f32> = (0..n_exp).map(|_| 0.8 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.4).collect();
            let hn: Vec<f32> = (0..nt * n).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();

            let rl_b = vk.alloc(rlogits.len() * 4).unwrap();
            let bi_b = vk.alloc(bias.len() * 4).unwrap();
            let gsc_src = vk.alloc(gu_sc.len() * 4).unwrap();
            let dsc_src = vk.alloc(dn_sc.len() * 4).unwrap();
            let hn_b = vk.alloc(hn.len() * 4).unwrap();
            let xh_b = vk.alloc(nt * n * 9 / 8).unwrap();
            vk.htod(to_bytes(&rlogits), &rl_b, 0).unwrap();
            vk.htod(to_bytes(&bias), &bi_b, 0).unwrap();
            vk.htod(to_bytes(&gu_sc), &gsc_src, 0).unwrap();
            vk.htod(to_bytes(&dn_sc), &dsc_src, 0).unwrap();
            vk.htod(to_bytes(&hn), &hn_b, 0).unwrap();
            vk.quant_xq(hn_b.addr(), n, n, nt, xh_b.addr()).unwrap();

            let (ids_r, wts_r, gsc_r, y_r, xq_r, d_r) = (
                vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(),
                vk.alloc(np * 2 * nf * 4).unwrap(), vk.alloc(np * nf * 9 / 8).unwrap(), vk.alloc(np * n * 4).unwrap(),
            );
            let (ids_c, wts_c, gsc_c, y_c, xq_c, d_c) = (
                vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(),
                vk.alloc(np * 2 * nf * 4).unwrap(), vk.alloc(np * nf * 9 / 8).unwrap(), vk.alloc(np * n * 4).unwrap(),
            );
            // Reference unfused path
            vk.ink_route(rl_b.addr(), bi_b.addr(), ids_r.addr(), wts_r.addr(), gsc_src.addr(), dsc_src.addr(), gsc_r.addr(), n_exp, k, 8.0, nt).unwrap();
            vk.moe_gemv(gu_ty, 2 * nf, n, gu_b.addr(), gu_stride, ids_r.addr(), np, hn_b.addr(), n, k, y_r.addr(), None, xh_b.addr()).unwrap();
            vk.situ_q(y_r.addr(), nf, np, gsc_r.addr(), 4.0, 25.0, xq_r.addr()).unwrap();
            vk.moe_gemv_dup(dn_ty, n, nf, dn_b.addr(), dn_stride, ids_r.addr(), np, y_r.addr(), 2 * nf, 1, d_r.addr(), None, xq_r.addr(), nt).unwrap();

            // Compacted indirect ink_moe_ffn path
            vk.ink_moe_ffn(
                rl_b.addr(), bi_b.addr(), ids_c.addr(), wts_c.addr(), gsc_src.addr(), dsc_src.addr(), gsc_c.addr(),
                n_exp, k, 8.0, nt,
                gu_ty, 2 * nf, n, gu_b.addr(), gu_stride,
                dn_ty, n, nf, dn_b.addr(), dn_stride,
                hn_b.addr(), n, xh_b.addr(), y_c.addr(), xq_c.addr(), d_c.addr(),
                nf, 4.0, 25.0,
            ).unwrap();

            assert_eq!(read_f32(&vk, &wts_c, np), read_f32(&vk, &wts_r, np), "ink_moe_ffn wts mismatch nt={nt}");
            let dr = read_f32(&vk, &d_r, np * n);
            let dc = read_f32(&vk, &d_c, np * n);
            let max_diff = dr.iter().zip(&dc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff <= 1e-4, "ink_moe_ffn d mismatch gu={:?} dn={:?} nt={nt} max_diff={max_diff}", gu_ty, dn_ty);
        }
    }

    #[test]
    fn vulkan_dspark_attn_matches_attn_decode() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x9876_5432_10fe_dcba_u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let (bs, nh, nkv, hd) = (8usize, 24usize, 8usize, 128usize);
        let (qd, kw, pos) = (nh * hd, nkv * hd, 300usize);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..bs * qd).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
        let k_f16: Vec<half::f16> = (0..(pos + 1) * kw).map(|_| half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 1.5 - 0.75)).collect();
        let v_f16: Vec<half::f16> = (0..(pos + 1) * kw).map(|_| half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 1.5 - 0.75)).collect();
        let q_b = vk.alloc(q.len() * 4).unwrap();
        let kc_b = vk.alloc(k_f16.len() * 2).unwrap();
        let vc_b = vk.alloc(v_f16.len() * 2).unwrap();
        let step_b = vk.alloc(2 * bs * 4).unwrap();
        let sc_b = vk.alloc(bs * nh * ATT_SPLITS * (hd + 2) * 4).unwrap();
        let out_ref = vk.alloc(bs * qd * 4).unwrap();
        let out_got = vk.alloc(bs * qd * 4).unwrap();
        let xq_ref = vk.alloc(bs * qd * 9 / 8).unwrap();
        let xq_got = vk.alloc(bs * qd * 9 / 8).unwrap();
        let steps: Vec<i32> = (0..bs).flat_map(|_| [pos as i32, 0]).collect();
        vk.htod(to_bytes(&q), &q_b, 0).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2) }, &kc_b, 0).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2) }, &vc_b, 0).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();
        for &win in &[0usize, 128usize] {
            vk.attn_decode_q(q_b.addr(), kc_b.addr(), vc_b.addr(), 0, out_ref.addr(), sc_b.addr(), step_b.addr(), nh, nkv, hd, scale, i32::MAX, bs, xq_ref.addr(), 0, 0, 0, win).unwrap();
            let r = read_f32(&vk, &out_ref, bs * qd);
            for &sp in &[1usize, 4usize] {
                let used = vk.dspark_attn_q(q_b.addr(), kc_b.addr(), vc_b.addr(), out_got.addr(), sc_b.addr(), step_b.addr(), nh, nkv, hd, scale, bs, xq_got.addr(), win, sp).unwrap();
                assert_eq!(used, xq_got.addr());
                let g = read_f32(&vk, &out_got, bs * qd);
                let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff <= 1e-4, "dspark_attn win={win} splits={sp} mismatch max_diff={max_diff}");
            }
        }
    }

    #[test]
    fn vulkan_ink_attn_verify_1p_matches_split() {
        for &(kv_mode, row_b_per_head) in &[(0u32, 256usize), (2u32, 72usize)] {
            let Ok(vk) = Vk::new_kv(0, kv_mode, kv_mode) else { eprintln!("SKIP: no Vulkan device"); return; };
            let mut s = 0x55aa_1234_9876_fedc_u64;
            let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
            let rand_f32 = |n: usize, lo: f32, hi: f32, next: &mut dyn FnMut() -> u64| -> Vec<f32> {
                (0..n).map(|_| lo + ((next() >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)).collect()
            };
            let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
            let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
                let mut out = vec![0f32; n];
                let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
                vk.dtoh(b, 0, dst).unwrap();
                out
            };
            let (nt, nh, nkv, hd, nr, ext, pos0, ring) = (3usize, 24usize, 8usize, 128usize, 8usize, 256usize, 320usize, 128usize);
            let (qd, kw) = (nh * hd, nkv * hd);
            let q = rand_f32(nt * qd, -1.0, 1.0, &mut next);
            let r_in = rand_f32(nt * nh * nr, -0.5, 0.5, &mut next);
            let sink = rand_f32(nt * nh, -1.0, 1.0, &mut next);
            let gate = rand_f32(nt * qd, -2.0, 2.0, &mut next);
            let bias = rand_f32(ext * nr, -0.5, 0.5, &mut next);
            let k_raw = rand_f32((pos0 + nt) * kw, -0.75, 0.75, &mut next);
            let v_raw = rand_f32((pos0 + nt) * kw, -0.75, 0.75, &mut next);
            let q_b = vk.alloc(q.len() * 4).unwrap();
            let r_b = vk.alloc(r_in.len() * 4).unwrap();
            let sink_b = vk.alloc(sink.len() * 4).unwrap();
            let gate_b = vk.alloc(gate.len() * 4).unwrap();
            let bias_b = vk.alloc(bias.len() * 4).unwrap();
            let k_src = vk.alloc(k_raw.len() * 4).unwrap();
            let v_src = vk.alloc(v_raw.len() * 4).unwrap();
            vk.htod(to_bytes(&q), &q_b, 0).unwrap();
            vk.htod(to_bytes(&r_in), &r_b, 0).unwrap();
            vk.htod(to_bytes(&sink), &sink_b, 0).unwrap();
            vk.htod(to_bytes(&gate), &gate_b, 0).unwrap();
            vk.htod(to_bytes(&bias), &bias_b, 0).unwrap();
            vk.htod(to_bytes(&k_raw), &k_src, 0).unwrap();
            vk.htod(to_bytes(&v_raw), &v_src, 0).unwrap();
            let row_b = nkv * row_b_per_head;
            let kc_full = vk.alloc((pos0 + nt) * row_b).unwrap();
            let vc_full = vk.alloc((pos0 + nt) * row_b).unwrap();
            let steps: Vec<i32> = (0..(pos0 + nt)).flat_map(|i| [i as i32, 0]).collect();
            let step_b = vk.alloc(steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();
            vk.kv_store(k_src.addr(), v_src.addr(), kc_full.addr(), vc_full.addr(), kw, pos0 + nt, step_b.addr(), hd).unwrap();
            // SWA ring + kc_new test: place the last `ring` positions (pos0 - ring .. pos0) at `i % ring` in kc_ring,
            // and pos0 .. pos0 + nt in kc_new.
            let mut k_ring_raw = vec![0f32; ring * kw];
            let mut v_ring_raw = vec![0f32; ring * kw];
            for pos_i in (pos0 - ring)..pos0 {
                let dst = (pos_i % ring) * kw;
                let src = pos_i * kw;
                k_ring_raw[dst..dst + kw].copy_from_slice(&k_raw[src..src + kw]);
                v_ring_raw[dst..dst + kw].copy_from_slice(&v_raw[src..src + kw]);
            }
            let k_ring_src = vk.alloc(k_ring_raw.len() * 4).unwrap();
            let v_ring_src = vk.alloc(v_ring_raw.len() * 4).unwrap();
            vk.htod(to_bytes(&k_ring_raw), &k_ring_src, 0).unwrap();
            vk.htod(to_bytes(&v_ring_raw), &v_ring_src, 0).unwrap();
            let kc_ring = vk.alloc(ring * row_b).unwrap();
            let vc_ring = vk.alloc(ring * row_b).unwrap();
            let kc_new = vk.alloc(nt * row_b).unwrap();
            let vc_new = vk.alloc(nt * row_b).unwrap();
            let zero_step = [0i32, 0i32];
            let zero_step_b = vk.alloc(8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(zero_step.as_ptr().cast::<u8>(), 8) }, &zero_step_b, 0).unwrap();
            vk.kv_store(k_ring_src.addr(), v_ring_src.addr(), kc_ring.addr(), vc_ring.addr(), kw, ring, zero_step_b.addr(), hd).unwrap();
            vk.kv_store(k_src.addr() + (pos0 * kw * 4) as u64, v_src.addr() + (pos0 * kw * 4) as u64, kc_new.addr(), vc_new.addr(), kw, nt, zero_step_b.addr(), hd).unwrap();
            let sc_b = vk.alloc(nt * nh * 32 * (hd + 2) * 4).unwrap();
            let out_ref = vk.alloc(nt * qd * 4).unwrap();
            let out_got = vk.alloc(nt * qd * 4).unwrap();
            let xq_ref = vk.alloc(nt * qd * 9 / 8).unwrap();
            let xq_got = vk.alloc(nt * qd * 9 / 8).unwrap();
            for &(is_swa, kc_a, vc_a, kn_a, vn_a, rg, win) in &[
                (false, kc_full.addr(), vc_full.addr(), 0u64, 0u64, pos0 + nt, 0usize),
                (true, kc_ring.addr(), vc_ring.addr(), kc_new.addr(), vc_new.addr(), ring, ring),
            ] {
                for &sp in &[8usize, 32usize] {
                    vk.ink_attn_verify(
                        q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_a, vc_a, kn_a, vn_a,
                        bias_b.addr(), sc_b.addr(), out_ref.addr(), xq_ref.addr(), 0, pos0, nt, nh, nkv, hd, nr, ext, rg, win, sp,
                    ).unwrap().unwrap();
                    vk.ink_attn_verify(
                        q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_a, vc_a, kn_a, vn_a,
                        bias_b.addr(), sc_b.addr(), out_got.addr(), xq_got.addr(), 0, pos0, nt, nh, nkv, hd, nr, ext, rg, win, 1,
                    ).unwrap().unwrap();
                    let r = read_f32(&vk, &out_ref, nt * qd);
                    let g = read_f32(&vk, &out_got, nt * qd);
                    let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_diff <= 1e-5, "ink_attn_verify_1p kv={kv_mode} swa={is_swa} sp={sp} max_diff={max_diff}");
                    let mut xqr = vec![0u8; nt * qd * 9 / 8];
                    let mut xqg = vec![0u8; nt * qd * 9 / 8];
                    vk.dtoh(&xq_ref, 0, &mut xqr).unwrap();
                    vk.dtoh(&xq_got, 0, &mut xqg).unwrap();
                    let max_qdiff = xqr[..nt * qd].iter().zip(&xqg[..nt * qd])
                        .map(|(&a, &b)| ((a as i8) as i32 - (b as i8) as i32).abs()).max().unwrap_or(0);
                    assert!(max_qdiff <= 1, "ink_attn_verify_1p xq kv={kv_mode} swa={is_swa} sp={sp} max_qdiff={max_qdiff}");
                }
            }
            // Also verify DSpark non-causal splits=1 matches splits=4 (NT_BLK=1) and splits=32 (NT_BLK=3) on Q4 and F16 KV.
            let ds_steps: Vec<i32> = (0..nt).flat_map(|_| [(pos0 + nt - 1) as i32, 0]).collect();
            let ds_step_b = vk.alloc(ds_steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(ds_steps.as_ptr().cast::<u8>(), ds_steps.len() * 4) }, &ds_step_b, 0).unwrap();
            let scale = 1.0f32 / (hd as f32).sqrt();
            for &win in &[0usize, 128usize] {
                for &sp in &[4usize, 32usize] {
                    vk.dspark_attn_q(q_b.addr(), kc_full.addr(), vc_full.addr(), out_ref.addr(), sc_b.addr(), ds_step_b.addr(), nh, nkv, hd, scale, nt, xq_ref.addr(), win, sp).unwrap();
                    vk.dspark_attn_q(q_b.addr(), kc_full.addr(), vc_full.addr(), out_got.addr(), sc_b.addr(), ds_step_b.addr(), nh, nkv, hd, scale, nt, xq_got.addr(), win, 1).unwrap();
                    let r = read_f32(&vk, &out_ref, nt * qd);
                    let g = read_f32(&vk, &out_got, nt * qd);
                    let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_diff <= 1e-5, "dspark_attn_1p kv={kv_mode} win={win} sp={sp} max_diff={max_diff}");
                }
            }
        }
    }

    #[test]
    fn vulkan_ink_attn_prefill_tile_matches_ref() {
        let mut s = 0x51a7_c0de_1234_9876u64;
        let next = |s: &mut u64| -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s };
        let rand_f32 = |s: &mut u64, n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|_| ((next(s) % 10001) as f32 / 5000.0 - 1.0) * sc).collect()
        };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut raw = vec![0u8; n * 4];
            vk.dtoh(b, 0, &mut raw).unwrap();
            raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        // Test f16 (0), q4 (2), q2 (3) across both full context (pos > ext -> exercises no_rel + rel paths) and SWA with kc_new.
        for &(kv_mode, row_b_per_head) in &[(0u32, 256usize), (2u32, 72usize), (3u32, 48usize)] {
            let Ok(vk) = Vk::new_kv(0, kv_mode, kv_mode) else { eprintln!("SKIP: no Vulkan device"); return; };
            let (nh, nkv, hd, nr, ext, ring) = (24usize, 8usize, 128usize, 16usize, 128usize, 256usize);
            let (pos0, nt) = (320usize, 73usize); // non-multiple-of-32 nt, pos0 > ext
            let qd = nh * hd;
            let row_b = nkv * row_b_per_head;
            let q_v = rand_f32(&mut s, nt * qd, 0.5);
            let r_v = rand_f32(&mut s, nt * nh * nr, 0.4);
            let sink_v = rand_f32(&mut s, nt * nh, 0.3);
            let gate_v = rand_f32(&mut s, nt * qd, 1.0);
            let bias_v = rand_f32(&mut s, ext * nr, 0.2);
            let mut rand_kv = |rows: usize| -> Vec<u8> {
                let mut v = vec![0u8; rows * row_b];
                for r in 0..rows {
                    for kh in 0..nkv {
                        let base = r * row_b + kh * row_b_per_head;
                        if kv_mode == 0 {
                            for i in 0..hd {
                                let h = half::f16::from_f32(((next(&mut s) % 1001) as f32 / 500.0 - 1.0) * 0.5).to_le_bytes();
                                v[base + 2 * i] = h[0];
                                v[base + 2 * i + 1] = h[1];
                            }
                        } else if kv_mode == 2 {
                            for i in 0..64 { v[base + i] = (next(&mut s) & 0xff) as u8; }
                            for g in 0..4 {
                                let d = half::f16::from_f32(0.05 + (next(&mut s) % 10) as f32 * 0.01).to_le_bytes();
                                v[base + 64 + 2 * g] = d[0];
                                v[base + 64 + 2 * g + 1] = d[1];
                            }
                        } else {
                            // q2: 32 bytes packed 2-bit quants + 4 f16 scales + 4 f16 mins = 48 bytes
                            for i in 0..32 { v[base + i] = (next(&mut s) & 0xff) as u8; }
                            for g in 0..4 {
                                let d = half::f16::from_f32(0.05 + (next(&mut s) % 10) as f32 * 0.01).to_le_bytes();
                                let mn = half::f16::from_f32(-0.1 + (next(&mut s) % 10) as f32 * 0.02).to_le_bytes();
                                v[base + 32 + 2 * g] = d[0];
                                v[base + 32 + 2 * g + 1] = d[1];
                                v[base + 40 + 2 * g] = mn[0];
                                v[base + 40 + 2 * g + 1] = mn[1];
                            }
                        }
                    }
                }
                v
            };
            let up = |bytes: &[u8]| -> Buf { let b = vk.alloc(bytes.len()).unwrap(); vk.htod(bytes, &b, 0).unwrap(); b };
            let q_b = up(to_bytes(&q_v));
            let r_b = up(to_bytes(&r_v));
            let sink_b = up(to_bytes(&sink_v));
            let gate_b = up(to_bytes(&gate_v));
            let bias_b = up(to_bytes(&bias_v));
            let kc_full = up(&rand_kv(pos0 + nt));
            let vc_full = up(&rand_kv(pos0 + nt));
            let kc_ring = up(&rand_kv(ring));
            let vc_ring = up(&rand_kv(ring));
            let kc_new = up(&rand_kv(nt));
            let vc_new = up(&rand_kv(nt));
            let out_ref = vk.alloc(nt * qd * 4).unwrap();
            let out_got = vk.alloc(nt * qd * 4).unwrap();
            for &(is_swa, kc_a, vc_a, kn_a, vn_a, rg, win) in &[
                (false, kc_full.addr(), vc_full.addr(), 0u64, 0u64, pos0 + nt, 0usize),
                (true, kc_ring.addr(), vc_ring.addr(), kc_new.addr(), vc_new.addr(), ring, ring),
            ] {
                vk.run("ink_attn_prefill", &[0, (hd / 32) as u32], [nt.div_ceil(4), nh, 1], &[
                    &q_b.addr(), &r_b.addr(), &sink_b.addr(), &gate_b.addr(), &kc_a, &vc_a, &kn_a, &vn_a, &bias_b.addr(), &out_ref.addr(), &0u64,
                    &(pos0 as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(rg as u32), &(win as u32),
                ]).unwrap();
                vk.ink_attn_prefill(
                    q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_a, vc_a, kn_a, vn_a,
                    bias_b.addr(), out_got.addr(), pos0, nt, nh, nkv, hd, nr, ext, rg, win,
                ).unwrap();
                let r = read_f32(&vk, &out_ref, nt * qd);
                let g = read_f32(&vk, &out_got, nt * qd);
                let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff <= 1e-4, "ink_attn_prefill_tile kv={kv_mode} swa={is_swa} max_diff={max_diff}");
            }
        }
    }

    #[test]
    fn vulkan_qw_sb_all_types_match_dequant() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x1357_9bdf_2468_ace0u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        // Verify every warp-cooperative qw_sb quant path against scalar GPU dequant + exact f32 dot product
        // (including both 4-aligned and 2-aligned odd rows, IQ4_NL cols=1152 half-SB tail, and RPW=4 cols=256).
        for &(ty, rows, cols) in &[
            (GgmlType::Q4_0,   19usize, 288usize), // exercises both 4-aligned and 2-aligned Q4_0 super-blocks + partial tail
            (GgmlType::Q4_0,   19usize, 512usize),
            (GgmlType::Q8_0,   19usize, 256usize),
            (GgmlType::Q8_0,   19usize, 512usize),
            (GgmlType::Q8_0,   32800usize, 256usize), // exercises RPW=4 cols=256 path in gemv_q
            (GgmlType::Q3K,    19usize, 512usize),
            (GgmlType::Q4K,    19usize, 512usize),
            (GgmlType::Q5K,    19usize, 512usize),
            (GgmlType::Q5K,    16400usize, 2304usize), // exercises RPW=4 LDS-cached MIN path in gemv_q
            (GgmlType::Q6K,    19usize, 512usize),
            (GgmlType::IQ1S,   19usize, 512usize),
            (GgmlType::IQ1S,   64usize, 2304usize),
            (GgmlType::IQ1M,   19usize, 512usize),
            (GgmlType::IQ1M,   64usize, 2304usize),
            (GgmlType::IQ2XXS, 19usize, 512usize),
            (GgmlType::IQ2XXS, 64usize, 2304usize),
            (GgmlType::IQ2XS,  19usize, 512usize),
            (GgmlType::IQ2XS,  64usize, 2304usize),
            (GgmlType::IQ2S,   19usize, 512usize),
            (GgmlType::IQ2S,   64usize, 2304usize),
            (GgmlType::IQ3XXS, 19usize, 512usize),
            (GgmlType::IQ3XXS, 64usize, 2304usize),
            (GgmlType::IQ3S,   19usize, 512usize),
            (GgmlType::IQ3S,   64usize, 2304usize),
            (GgmlType::IQ4NL,  19usize, 512usize),
            (GgmlType::IQ4NL,  19usize, 1152usize), // exercises IQ4_NL cols=1152 + half-SB tail
            (GgmlType::IQ4XS,  19usize, 512usize),
            (GgmlType::Q2_0,   19usize, 512usize),
            (GgmlType::Q2_0,   19usize, 1152usize),
        ] {
            let row_bytes = (cols / ty.block_elems()) * ty.block_bytes();
            let mut w_raw = vec![0u8; rows * row_bytes];
            for blk in w_raw.chunks_exact_mut(ty.block_bytes()) {
                for b in blk.iter_mut() { *b = (next() >> 56) as u8; }
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.05) + 0.005);
                match ty {
                    GgmlType::Q3K => blk[108..110].copy_from_slice(&d0.to_le_bytes()),
                    GgmlType::Q6K => blk[208..210].copy_from_slice(&d0.to_le_bytes()),
                    GgmlType::Q4K | GgmlType::Q5K => {
                        let dm = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.02) + 0.001);
                        blk[0..2].copy_from_slice(&d0.to_le_bytes());
                        blk[2..4].copy_from_slice(&dm.to_le_bytes());
                    }
                    GgmlType::IQ1M => {
                        let bits = d0.to_bits();
                        blk[49] = (blk[49] & 0x0f) | (((bits & 0x000f) as u8) << 4);
                        blk[51] = (blk[51] & 0x0f) | ((bits & 0x00f0) as u8);
                        blk[53] = (blk[53] & 0x0f) | (((bits >> 4) & 0x00f0) as u8);
                        blk[55] = (blk[55] & 0x0f) | (((bits >> 8) & 0x00f0) as u8);
                    }
                    _ => blk[0..2].copy_from_slice(&d0.to_le_bytes()),
                }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let t = GpuTensor::new(ty, rows, cols, w_b);
            // Quantize x so GPU int8 dot matches CPU dot on the same quantized x!
            let x_vals: Vec<f32> = (0..cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(cols * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let xq_b = vk.alloc(cols * 9 / 8).unwrap();
            vk.quant_xq(x_b.addr(), cols, cols, 1, xq_b.addr()).unwrap();
            let mut xq_raw = vec![0u8; cols * 9 / 8];
            vk.dtoh(&xq_b, 0, &mut xq_raw).unwrap();
            let mut x_deq = vec![0f32; cols];
            for sb in 0..(cols / 32) {
                let sc = f32::from_le_bytes(xq_raw[cols + sb * 4..cols + sb * 4 + 4].try_into().unwrap());
                for j in 0..32 { x_deq[sb * 32 + j] = (xq_raw[sb * 32 + j] as i8) as f32 * sc; }
            }
            // Compare gemvq (which uses qw_sb) vs GPU dequant (which uses scalar qi8/deq8) on first & last rows
            let y_b = vk.alloc(rows * 4).unwrap();
            vk.gemvq(&t, x_b.addr(), cols, xq_b.addr(), y_b.addr(), rows, 1).unwrap();
            let y_got = read_f32(&vk, &y_b, rows);
            let check_rows: Vec<usize> = if rows <= 32 { (0..rows).collect() } else { (0..16).chain(rows - 16..rows).collect() };
            let mut deq_row = vec![0f32; cols];
            for r in check_rows {
                crate::quant::dequant_row(ty, &w_raw[r * row_bytes..(r + 1) * row_bytes], &mut deq_row);
                let expected: f32 = deq_row.iter().zip(&x_deq).map(|(&a, &b)| a * b).sum();
                let diff = (y_got[r] - expected).abs();
                let tol = expected.abs() * 1e-4 + 1e-3;
                assert!(diff <= tol, "gemvq qw_sb mismatch ty={ty:?} {rows}x{cols} row={r}: got={} exp={expected} diff={diff}", y_got[r]);
            }
            // For Q5_K 16400x2304, ALSO verify NT=4 LDS-cached RPW=4 gemvq and NT=3 gemv_rows_n!
            if ty == GgmlType::Q5K && rows >= 16384 && cols == 2304 {
                let nt4 = 4usize;
                let x4: Vec<f32> = (0..nt4 * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
                let x4_b = vk.alloc(x4.len() * 4).unwrap();
                vk.htod(to_bytes(&x4), &x4_b, 0).unwrap();
                let xq4_b = vk.alloc(nt4 * cols * 9 / 8).unwrap();
                vk.quant_xq(x4_b.addr(), cols, cols, nt4, xq4_b.addr()).unwrap();
                let mut xq4_raw = vec![0u8; nt4 * cols * 9 / 8];
                vk.dtoh(&xq4_b, 0, &mut xq4_raw).unwrap();
                let y4_b = vk.alloc(nt4 * rows * 4).unwrap();
                vk.gemvq(&t, x4_b.addr(), cols, xq4_b.addr(), y4_b.addr(), rows, nt4).unwrap();
                let y4_got = read_f32(&vk, &y4_b, nt4 * rows);
                let mut x4_deq = vec![0f32; nt4 * cols];
                for tt in 0..nt4 {
                    for sb in 0..(cols / 32) {
                        let sc_off = nt4 * cols + (tt * (cols / 32) + sb) * 4;
                        let sc = f32::from_le_bytes(xq4_raw[sc_off..sc_off + 4].try_into().unwrap());
                        for j in 0..32 { x4_deq[tt * cols + sb * 32 + j] = (xq4_raw[tt * cols + sb * 32 + j] as i8) as f32 * sc; }
                    }
                }
                for &r in &[0usize, 1, 7, 31, 32, rows - 2, rows - 1] {
                    crate::quant::dequant_row(ty, &w_raw[r * row_bytes..(r + 1) * row_bytes], &mut deq_row);
                    for tt in 0..nt4 {
                        let expected: f32 = deq_row.iter().zip(&x4_deq[tt * cols..(tt + 1) * cols]).map(|(&a, &b)| a * b).sum();
                        let got = y4_got[tt * rows + r];
                        let diff = (got - expected).abs();
                        assert!(diff <= expected.abs() * 1e-4 + 1e-3, "Q5_K RPW=4 LDS NT=4 mismatch r={r} t={tt}: got={got} exp={expected}");
                    }
                }
                // gemv_rows_n (NT=3, 16384 indexed rows in reversed order)
                let n_sub = 16384usize;
                let sub_ids: Vec<i32> = (0..n_sub).map(|i| (rows - 1 - i) as i32).collect();
                let ids_b = vk.alloc(n_sub * 4).unwrap();
                vk.htod(unsafe { std::slice::from_raw_parts(sub_ids.as_ptr().cast::<u8>(), n_sub * 4) }, &ids_b, 0).unwrap();
                let y3_b = vk.alloc(3 * n_sub * 4).unwrap();
                vk.gemv_rows_n(&t, x4_b.addr(), cols, 0, ids_b.addr(), n_sub, y3_b.addr(), 3).unwrap();
                let y3_got = read_f32(&vk, &y3_b, 3 * n_sub);
                for &i in &[0usize, 1, 31, 32, n_sub - 2, n_sub - 1] {
                    let r = sub_ids[i] as usize;
                    for tt in 0..3 {
                        let diff = (y3_got[tt * n_sub + i] - y4_got[tt * rows + r]).abs();
                        assert!(diff <= 1e-4, "Q5_K gemv_rows_n RPW=4 mismatch i={i} r={r} t={tt}: got={} exp={}", y3_got[tt * n_sub + i], y4_got[tt * rows + r]);
                    }
                }
            }
            // For IQ4_NL & Q2_0 cols=1152 and all 7 IQ* cols=2304, ALSO test moe_gemv_q8 / moe_gemv_iq8 (nm=1 and nm=4 vs gemvq!)
            if (matches!(ty, GgmlType::IQ4NL | GgmlType::Q2_0) && cols == 1152)
                || (matches!(ty, GgmlType::IQ1S | GgmlType::IQ1M | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S) && cols == 2304)
            {
                let ids: [i32; 4] = [0, 0, 0, 0];
                let ids_b = vk.alloc(16).unwrap();
                vk.htod(unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), 16) }, &ids_b, 0).unwrap();
                let y1 = vk.alloc(4 * rows * 4).unwrap();
                let y4 = vk.alloc(4 * rows * 4).unwrap();
                vk.moe_gemv_nm(ty, rows, cols, t.ptr, rows * row_bytes, ids_b.addr(), 4, x_b.addr(), cols, 4, y1.addr(), None, xq_b.addr(), 1).unwrap();
                vk.moe_gemv_nm(ty, rows, cols, t.ptr, rows * row_bytes, ids_b.addr(), 4, x_b.addr(), cols, 4, y4.addr(), None, xq_b.addr(), 4).unwrap();
                let g1 = read_f32(&vk, &y1, 4 * rows);
                let g4 = read_f32(&vk, &y4, 4 * rows);
                for i in 0..4 * rows {
                    let d14 = (g1[i] - g4[i]).abs();
                    assert!(d14 <= g1[i].abs() * 1e-5 + 1e-5, "{} cols={cols} moe_gemv_q8/iq8 nm=1 vs nm=4 mismatch i={i}: g1={} g4={}", ty.name(), g1[i], g4[i]);
                }
                for r in 0..rows {
                    let diff = (g1[r] - y_got[r]).abs();
                    assert!(diff <= y_got[r].abs() * 1e-4 + 1e-3, "{} cols={cols} moe_gemv_q8/iq8 vs gemvq mismatch row={r}: moe={} gemv={}", ty.name(), g1[r], y_got[r]);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn vulkan_moe_gemv_q_type_bench() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let ids: [i32; 32] = [
            0, 1, 2, 3, 4, 5, 6, 7,
            0, 8, 9, 10, 11, 12, 13, 14,
            1, 2, 15, 16, 17, 18, 19, 20,
            0, 3, 8, 15, 21, 22, 23, 24,
        ]; // 25 unique experts across 4 tokens (realistic Inkling routing)
        let ids_b = vk.alloc(ids.len() * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4) }, &ids_b, 0).unwrap();
        let n_exp = 128usize;
        let mut rng = 0xdead_beef_cafe_1234u64;
        // Burn GPU warmup so RDNA2 clocks ramp to full boost before timing
        {
            let w_b = vk.alloc(64 << 20).unwrap();
            let x_b = vk.alloc(4 * 2304 * 4).unwrap();
            let xq_b = vk.alloc(4 * 2304 * 9 / 8).unwrap();
            let y_b = vk.alloc(32 * 2304 * 4).unwrap();
            for _ in 0..80 {
                vk.moe_gemv_nm(GgmlType::IQ3XXS, 2304, 2304, w_b.addr(), 2304 * 882, ids_b.addr(), 32, x_b.addr(), 2304, 8, y_b.addr(), None, xq_b.addr(), 4).unwrap();
            }
            vk.sync().unwrap();
        }
        for &(ty, rows, cols, xg) in &[
            (GgmlType::IQ1S,   2304usize, 2304usize, 8usize),
            (GgmlType::IQ1M,   2304usize, 2304usize, 8usize),
            (GgmlType::IQ2XXS, 2304usize, 2304usize, 8usize),
            (GgmlType::IQ2XS,  2304usize, 2304usize, 8usize),
            (GgmlType::IQ2S,   2304usize, 2304usize, 8usize),
            (GgmlType::IQ3XXS, 2304usize, 2304usize, 8usize),
            (GgmlType::IQ3S,   2304usize, 2304usize, 8usize),
            (GgmlType::IQ4NL,  2304usize, 1152usize, 1usize),
            (GgmlType::Q2_0,   2304usize, 1152usize, 1usize),
        ] {
            let ntok = ids.len() / xg;
            let row_bytes = (cols / ty.block_elems()) * ty.block_bytes();
            let stride = rows * row_bytes;
            let mut w_raw = vec![0u8; n_exp * stride];
            // Realistic non-constant random bytes (avoid broadcast cache cheat on tables!)
            for chunk in w_raw.chunks_exact_mut(8) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                chunk.copy_from_slice(&rng.to_le_bytes());
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let x_b = vk.alloc(ntok * cols * 4).unwrap();
            let xq_b = vk.alloc(ntok * cols * 9 / 8).unwrap();
            let y_b = vk.alloc(ids.len() * rows * 4).unwrap();
            for _ in 0..15 {
                vk.moe_gemv_nm(ty, rows, cols, w_b.addr(), stride, ids_b.addr(), ids.len(), x_b.addr(), cols, xg, y_b.addr(), None, xq_b.addr(), 4).unwrap();
            }
            vk.sync().unwrap();
            let iters = 60;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                vk.moe_gemv_nm(ty, rows, cols, w_b.addr(), stride, ids_b.addr(), ids.len(), x_b.addr(), cols, xg, y_b.addr(), None, xq_b.addr(), 4).unwrap();
            }
            vk.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let mb = 25.0 * stride as f64 / 1e6;
            eprintln!("BOOST VRAM {:8} {}x{}: {:7.1} us ({:5.1} MB -> {:5.1} GB/s)", ty.name(), rows, cols, us, mb, mb / (us * 1e-3));
        }
        // Dense / LM-head gemv_q benchmarks (Inkling verify + DSpark shortlist)
        for &(label, ty, rows, cols, nt, indexed) in &[
            ("LM Q5_K 200k NT=4",      GgmlType::Q5K,  200058usize, 2304usize, 4usize, false),
            ("LM Q5_K 24k_ids NT=3",   GgmlType::Q5K,  24576usize,  2304usize, 3usize, true),
            ("DENSE Q6_K 3072 NT=4",   GgmlType::Q6K,  3072usize,   2304usize, 4usize, false),
            ("DENSE Q5_K 3072 NT=4",   GgmlType::Q5K,  3072usize,   2304usize, 4usize, false),
            ("DENSE Q6_K 2304x3k NT=4",GgmlType::Q6K,  2304usize,   3072usize, 4usize, false),
            ("DS Q8_0 18432 NT=8",     GgmlType::Q8_0, 18432usize,  2304usize, 8usize, false),
            ("DS Q8_0 18432 NT=4",     GgmlType::Q8_0, 18432usize,  2304usize, 4usize, false),
            ("MK w2 Q8_0 200k NT=1",   GgmlType::Q8_0, 200058usize, 256usize,  1usize, false),
            ("MK w2 Q8_0 24k NT=1",    GgmlType::Q8_0, 24576usize,  256usize,  1usize, false),
        ] {
            let full_rows = if indexed { 200058usize } else { rows };
            let row_bytes = (cols / ty.block_elems()) * ty.block_bytes();
            let mut w_raw = vec![0u8; full_rows * row_bytes];
            for chunk in w_raw.chunks_exact_mut(8) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                chunk.copy_from_slice(&rng.to_le_bytes());
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let t = GpuTensor::new(ty, full_rows, cols, w_b);
            let x_b = vk.alloc(nt * cols * 4).unwrap();
            let xq_b = vk.alloc(nt * cols * 9 / 8).unwrap();
            let y_b = vk.alloc(nt * rows * 4).unwrap();
            let ids_v: Vec<i32> = (0..rows).map(|i| ((i * 7) % full_rows) as i32).collect();
            let mut ids_s = ids_v; ids_s.sort_unstable();
            let ids_b = vk.alloc(rows * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(ids_s.as_ptr().cast::<u8>(), rows * 4) }, &ids_b, 0).unwrap();
            for _ in 0..10 {
                if indexed {
                    vk.gemv_rows_n(&t, x_b.addr(), cols, xq_b.addr(), ids_b.addr(), rows, y_b.addr(), nt).unwrap();
                } else {
                    vk.gemvq(&t, x_b.addr(), cols, xq_b.addr(), y_b.addr(), rows, nt).unwrap();
                }
            }
            vk.sync().unwrap();
            let iters = 40;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                if indexed {
                    vk.gemv_rows_n(&t, x_b.addr(), cols, xq_b.addr(), ids_b.addr(), rows, y_b.addr(), nt).unwrap();
                } else {
                    vk.gemvq(&t, x_b.addr(), cols, xq_b.addr(), y_b.addr(), rows, nt).unwrap();
                }
            }
            vk.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let mb = rows as f64 * row_bytes as f64 / 1e6;
            eprintln!("BOOST GEMV {:22}: {:7.1} us ({:5.1} MB -> {:5.1} GB/s)", label, us, mb, mb / (us * 1e-3));
        }
    }

    #[test]
    fn vulkan_attn_decode_gqa_matches_g1() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let (nh, nkv, hd, ctx) = (16usize, 2usize, 256usize, 4096usize);
        let scale = 1.0 / (hd as f32).sqrt();
        // Fill f16 K and V caches for 4096 positions in BOTH VRAM and host-visible GTT memory.
        let kv_elems = ctx * nkv * hd;
        let mut k_f16 = vec![0u16; kv_elems];
        let mut v_f16 = vec![0u16; kv_elems];
        for x in &mut k_f16 { *x = half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3).to_bits(); }
        for x in &mut v_f16 { *x = half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3).to_bits(); }
        let k_bytes = unsafe { std::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2) };
        let v_bytes = unsafe { std::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2) };
        let kc_dev = vk.alloc(k_bytes.len()).unwrap();
        let vc_dev = vk.alloc(v_bytes.len()).unwrap();
        let kc_host = vk.alloc_host(k_bytes.len()).unwrap();
        let vc_host = vk.alloc_host(v_bytes.len()).unwrap();
        vk.htod(k_bytes, &kc_dev, 0).unwrap();
        vk.htod(v_bytes, &vc_dev, 0).unwrap();
        vk.htod(k_bytes, &kc_host, 0).unwrap();
        vk.htod(v_bytes, &vc_host, 0).unwrap();

        // QSA sparse cell list: 4 rows x (1 + 2048) ints selecting 512 scattered 4-token blocks across 0..4096.
        let sst = 2056usize;
        let mut sel_data = vec![0i32; 4 * sst];
        for r in 0..4 {
            sel_data[r * sst] = 2048;
            for b in 0..512 {
                let blk = ((b * 7 + r * 13) % 1024) as i32;
                for m in 0..4 { sel_data[r * sst + 1 + 4 * b + m] = 4 * blk + m as i32; }
            }
        }
        let sel_b = vk.alloc(sel_data.len() * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(sel_data.as_ptr().cast::<u8>(), sel_data.len() * 4) }, &sel_b, 0).unwrap();

        let part = vk.alloc(4 * nh * ATT_SPLITS * (hd + 2) * 4).unwrap();
        let out_g1 = vk.alloc(4 * nh * hd * 4).unwrap();
        let out_g8 = vk.alloc(4 * nh * hd * 4).unwrap();

        for (label, kc, vc, sel_addr, nt) in [
            ("vram_dense_nt1", &kc_dev, &vc_dev, 0u64, 1usize),
            ("host_dense_nt1", &kc_host, &vc_host, 0u64, 1usize),
            ("host_qsa_nt4",   &kc_host, &vc_host, sel_b.addr(), 4usize),
            ("vram_qsa_nt4",   &kc_dev,  &vc_dev,  sel_b.addr(), 4usize),
        ] {
            let q_vals: Vec<f32> = (0..nt * nh * hd).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3).collect();
            let q_b = vk.alloc(q_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&q_vals), &q_b, 0).unwrap();
            let steps: Vec<i32> = (0..nt).flat_map(|t| [(ctx - nt + t) as i32, 0]).collect();
            let step_b = vk.alloc(steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();

            // G = 1 reference (gq_min = i32::MAX) vs G = 8 grouped (gq_min = 0)
            vk.attn(q_b.addr(), kc.addr(), vc.addr(), 0, out_g1.addr(), part.addr(), step_b.addr(), nh, nkv, hd, scale, i32::MAX, nt, 0, sel_addr, sst, 0, 0, 0, ATT_SPLITS).unwrap();
            vk.attn(q_b.addr(), kc.addr(), vc.addr(), 0, out_g8.addr(), part.addr(), step_b.addr(), nh, nkv, hd, scale, 0, nt, 0, sel_addr, sst, 0, 0, 0, ATT_SPLITS).unwrap();
            let r1 = read_f32(&vk, &out_g1, nt * nh * hd);
            let r8 = read_f32(&vk, &out_g8, nt * nh * hd);
            let mut max_diff = 0f32;
            for (i, (&a, &b)) in r1.iter().zip(&r8).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite at {i}: g1={a} g8={b}");
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(max_diff < 1e-4, "{label}: G=8 vs G=1 max_diff={max_diff}");
        }
    }

    #[test]
    #[ignore]
    fn vulkan_attn_decode_bench() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let (nh, nkv, hd, ctx) = (16usize, 2usize, 256usize, 50_000usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let per = (hd / 32) as u32;
        let kv_bytes = vk.kv_words(ctx * nkv * hd, hd) * 2;
        let kc_dev = vk.alloc(kv_bytes).unwrap();
        let vc_dev = vk.alloc(kv_bytes).unwrap();
        let kc_host = vk.alloc_host(kv_bytes).unwrap();
        let vc_host = vk.alloc_host(kv_bytes).unwrap();
        // Fill valid non-zero q4/f16 bytes so scales/values are realistic
        let mut raw = vec![0x34u8; kv_bytes];
        for i in (0..kv_bytes).step_by(2) { raw[i] = 0x00; raw[i + 1] = 0x38; } // ~0.5 in f16
        vk.htod(&raw, &kc_dev, 0).unwrap();
        vk.htod(&raw, &vc_dev, 0).unwrap();
        vk.htod(&raw, &kc_host, 0).unwrap();
        vk.htod(&raw, &vc_host, 0).unwrap();

        let sst = 2056usize;
        let mut sel_data = vec![0i32; 4 * sst];
        for r in 0..4 {
            sel_data[r * sst] = 2048;
            for b in 0..512 {
                let blk = ((b * 23 + r * 7) % (ctx / 4)) as i32;
                for m in 0..4 { sel_data[r * sst + 1 + 4 * b + m] = 4 * blk + m as i32; }
            }
        }
        let sel_b = vk.alloc(sel_data.len() * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(sel_data.as_ptr().cast::<u8>(), sel_data.len() * 4) }, &sel_b, 0).unwrap();

        let max_splits = 64usize;
        let part = vk.alloc(4 * nh * max_splits * (hd + 2) * 4).unwrap();
        let out = vk.alloc(4 * nh * hd * 4).unwrap();
        let q_b = vk.alloc(4 * nh * hd * 4).unwrap();
        let q_vals = vec![0.1f32; 4 * nh * hd];
        vk.htod(unsafe { std::slice::from_raw_parts(q_vals.as_ptr().cast::<u8>(), q_vals.len() * 4) }, &q_b, 0).unwrap();

        for (case_name, kc, vc, sel_addr, pos, nt) in [
            ("blk40_25k_HOST_nt1", &kc_host, &vc_host, 0u64, 25_000usize, 1usize),
            ("blk40_25k_VRAM_nt1", &kc_dev,  &vc_dev,  0u64, 25_000usize, 1usize),
            ("blk40_50k_HOST_nt1", &kc_host, &vc_host, 0u64, 49_999usize, 1usize),
            ("blk40_50k_VRAM_nt1", &kc_dev,  &vc_dev,  0u64, 49_999usize, 1usize),
            ("qsa_2k_HOST_nt4",    &kc_host, &vc_host, sel_b.addr(), 49_999usize, 4usize),
            ("qsa_2k_VRAM_nt4",    &kc_dev,  &vc_dev,  sel_b.addr(), 49_999usize, 4usize),
        ] {
            let steps: Vec<i32> = (0..nt).flat_map(|t| [(pos - nt + 1 + t) as i32, 0]).collect();
            let step_b = vk.alloc(steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();
            eprintln!("=== {case_name} (kv_mode={}) ===", vk.0.kv_k_mode);
            for &(g, splits) in &[(1usize, 16usize), (1, 32), (2, 16), (2, 32), (2, 64), (4, 16), (4, 32), (4, 64), (8, 32), (8, 64)] {
                let pz = (nh * splits * (hd + 2)) as u32;
                let gqa_flag = 1u32;
                let gq_min = 0i32;
                let wide = (nt >= 2) as u32;
                let args: [&dyn Arg; 15] = [&q_b.addr(), &kc.addr(), &vc.addr(), &part.addr(), &step_b.addr(), &sel_addr, &(sst as u32),
                    &(nh as u32), &(nkv as u32), &scale, &gq_min, &pz, &(nt as u32), &0i32, &0u64];
                let grid = [nh / g * nt, splits, 1];
                // Warmup
                for _ in 0..5 {
                    vk.run("attn_decode", &[0, per, g as u32, gqa_flag, wide], grid, &args).unwrap();
                    vk.run("attn_merge", &[], [nh, 1, nt], &[&part.addr(), &0u64, &out.addr(), &step_b.addr(), &(hd as u32), &(splits as u32), &(splits as u32), &gq_min, &0u64, &0u64]).unwrap();
                }
                vk.sync().unwrap();
                let iters = 40;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    vk.run("attn_decode", &[0, per, g as u32, gqa_flag, wide], grid, &args).unwrap();
                    vk.run("attn_merge", &[], [nh, 1, nt], &[&part.addr(), &0u64, &out.addr(), &step_b.addr(), &(hd as u32), &(splits as u32), &(splits as u32), &gq_min, &0u64, &0u64]).unwrap();
                }
                vk.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!("  G={g} splits={splits:2} (grid={:4}): {:7.1} us", grid[0] * grid[1], us);
            }
        }
    }

    #[test]
    fn vulkan_qsa_select_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let top = 512usize;
        let sst = 4 * top + 8;
        for &(pos, rows, tie_heavy) in &[(2048usize, 4usize, false), (25_000, 4, false), (50_000, 4, true)] {
            let nbs = (pos + rows + 4) / 4;
            let mut scores = vec![0f32; rows * nbs];
            for r in 0..rows {
                for b in 0..nbs {
                    let u = next();
                    scores[r * nbs + b] = if tie_heavy {
                        // Heavy ties + zeros + realistic positive score range [0, 32]
                        match u & 7 { 0 => 0.0, 1 | 2 => 3.5, 3 => 7.25, _ => ((u >> 40) as f32 / (1u64 << 24) as f32) * 32.0 }
                    } else {
                        ((u >> 40) as f32 / (1u64 << 24) as f32) * 20.0
                    };
                }
            }
            let score_b = vk.alloc(scores.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(scores.as_ptr().cast::<u8>(), scores.len() * 4) }, &score_b, 0).unwrap();
            let sel_b = vk.alloc(rows * sst * 4).unwrap();
            let step_v = [pos as i32, 0];
            let step_b = vk.alloc(8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(step_v.as_ptr().cast::<u8>(), 8) }, &step_b, 0).unwrap();

            // Warmup & time
            for _ in 0..5 {
                vk.run("qsa_select", &[], [rows, 1, 1], &[&score_b.addr(), &sel_b.addr(), &0u64, &step_b.addr(), &0i32, &(nbs as u32), &(top as u32), &(sst as u32), &0u32]).unwrap();
            }
            vk.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                vk.run("qsa_select", &[], [rows, 1, 1], &[&score_b.addr(), &sel_b.addr(), &0u64, &step_b.addr(), &0i32, &(nbs as u32), &(top as u32), &(sst as u32), &0u32]).unwrap();
            }
            vk.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            eprintln!("qsa_select pos={pos} rows={rows} tie={tie_heavy}: {us:.1} us");

            let mut got = vec![0i32; rows * sst];
            vk.dtoh(&sel_b, 0, unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), got.len() * 4) }).unwrap();
            for r in 0..rows {
                let rp = pos + r;
                let nb = (rp + 1) / 4;
                let row = &got[r * sst..(r + 1) * sst];
                if nb <= top {
                    assert_eq!(row[0], -1, "dense row must write -1");
                    continue;
                }
                // Exact CPU oracle: top `top` blocks by f32 bits descending, ties to lower block index, emitted in block order + tail positions.
                let mut idx: Vec<usize> = (0..nb).collect();
                idx.sort_by(|&a, &b| scores[r * nbs + b].to_bits().cmp(&scores[r * nbs + a].to_bits()).then(a.cmp(&b)));
                idx.truncate(top);
                idx.sort_unstable();
                let mut exp = Vec::with_capacity(1 + 4 * top + 4);
                exp.push((4 * top + rp + 1 - 4 * nb) as i32);
                for b in idx { for m in 0..4 { exp.push((4 * b + m) as i32); } }
                for q in 4 * nb..=rp { exp.push(q as i32); }
                assert_eq!(&row[..exp.len()], &exp[..], "qsa_select mismatch pos={pos} r={r} tie={tie_heavy}");
            }
        }
    }

    #[test]
    #[ignore]
    fn vulkan_ink_opt_bench() {
        let Ok(vk) = Vk::new_kv(0, 2, 2) else { eprintln!("SKIP: no Vulkan device"); return; };
        let (nt, nh, nkv, hd, nr, ext) = (3usize, 24usize, 8usize, 128usize, 16usize, 1024usize);
        let (qd, _kw, max_pos) = (nh * hd, nkv * hd, 65536usize);
        let row_b = nkv * 72; // q4
        let q_b = vk.alloc(nt * qd * 4).unwrap();
        let r_b = vk.alloc(nt * nh * nr * 4).unwrap();
        let sink_b = vk.alloc(nt * nh * 4).unwrap();
        let gate_b = vk.alloc(nt * qd * 4).unwrap();
        let bias_b = vk.alloc(ext * nr * 4).unwrap();
        let kc_b = vk.alloc((max_pos + nt) * row_b).unwrap();
        let vc_b = vk.alloc((max_pos + nt) * row_b).unwrap();
        let sc_b = vk.alloc(nt * nh * 128 * (hd + 2) * 4).unwrap();
        let out_b = vk.alloc(nt * qd * 4).unwrap();
        let xq_b = vk.alloc(nt * qd * 9 / 8).unwrap();
        let step_b = vk.alloc(2 * nt * 4).unwrap();
        // Warmup GPU boost clocks
        let w_big = vk.alloc(16 * 1024 * 1024).unwrap();
        let x_big = vk.alloc(nt * 9216 * 4).unwrap();
        let xq_big = vk.alloc(nt * 9216 * 9 / 8).unwrap();
        let y_big = vk.alloc(nt * 18432 * 4).unwrap();
        let t_warm = GpuTensor::new(GgmlType::Q4_0, 9216, 2304, w_big);
        for _ in 0..30 {
            vk.gemvq(&t_warm, x_big.addr(), 2304, xq_big.addr(), y_big.addr(), 9216, nt).unwrap();
        }
        vk.sync().unwrap();

        eprintln!("=== ink_attn_verify (q4 KV, nt=3, nh=24, nkv=8, nr=16, ext=1024) ===");
        for &pos in &[64usize, 256, 1024, 7723, 30000, 60000] {
            let mut line = format!("pos={pos:5}:");
            if pos <= 2048 {
                for &(lbl, gqa, gx) in &[("1p_h", 0u32, nh), ("1p_gqa", 1u32, nkv)] {
                    for _ in 0..10 {
                        vk.run("ink_attn_verify_1p", &[0, 1u32, 3u32, gqa], [gx, nt, 1], &[
                            &q_b.addr(), &r_b.addr(), &sink_b.addr(), &gate_b.addr(), &kc_b.addr(), &vc_b.addr(), &0u64, &0u64,
                            &bias_b.addr(), &out_b.addr(), &xq_b.addr(), &0u64,
                            &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &((max_pos + nt) as u32), &0u32,
                        ]).unwrap();
                    }
                    vk.sync().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..100 {
                        vk.run("ink_attn_verify_1p", &[0, 1u32, 3u32, gqa], [gx, nt, 1], &[
                            &q_b.addr(), &r_b.addr(), &sink_b.addr(), &gate_b.addr(), &kc_b.addr(), &vc_b.addr(), &0u64, &0u64,
                            &bias_b.addr(), &out_b.addr(), &xq_b.addr(), &0u64,
                            &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &((max_pos + nt) as u32), &0u32,
                        ]).unwrap();
                    }
                    vk.sync().unwrap();
                    line.push_str(&format!(" {lbl}={:5.1}us", t0.elapsed().as_secs_f64() * 1e6 / 100.0));
                }
            }
            for &sp in &[8usize, 16, 32, 64, 128] {
                for _ in 0..5 {
                    vk.ink_attn_verify(q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_b.addr(), vc_b.addr(), 0, 0, bias_b.addr(), sc_b.addr(), out_b.addr(), xq_b.addr(), 0, pos, nt, nh, nkv, hd, nr, ext, max_pos + nt, 0, sp).unwrap();
                }
                vk.sync().unwrap();
                let iters = if pos >= 30000 { 40usize } else { 100usize };
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    vk.ink_attn_verify(q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_b.addr(), vc_b.addr(), 0, 0, bias_b.addr(), sc_b.addr(), out_b.addr(), xq_b.addr(), 0, pos, nt, nh, nkv, hd, nr, ext, max_pos + nt, 0, sp).unwrap();
                }
                vk.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                line.push_str(&format!(" sp{sp}={us:6.1}us"));
            }
            eprintln!("{line}");
        }

        eprintln!("=== dspark_attn_q (q4 KV, bs=3, nh=24, nkv=8) ===");
        let scale = 1.0f32 / (hd as f32).sqrt();
        for &pos in &[64usize, 1024, 7723, 30000, 60000] {
            let steps: Vec<i32> = (0..nt).flat_map(|_| [(pos + nt - 1) as i32, 0]).collect();
            vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();
            let mut line = format!("pos={pos:5}:");
            for &(lbl, gqa, gx) in &[("1p_h", 0u32, nh), ("1p_gqa", 1u32, nkv)] {
                if pos > 2048 { continue; }
                let z = 0u64;
                for _ in 0..10 {
                    vk.run("ink_attn_verify_1p", &[0u32, 0u32, 3u32, gqa], [gx, nt, 1], &[
                        &q_b.addr(), &z, &z, &z, &kc_b.addr(), &vc_b.addr(), &z, &z, &z, &out_b.addr(), &xq_b.addr(), &step_b.addr(),
                        &scale.to_bits(), &(nt as u32), &(nh as u32), &(nkv as u32), &0u32, &0u32, &0u32, &0u32,
                    ]).unwrap();
                }
                vk.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    vk.run("ink_attn_verify_1p", &[0u32, 0u32, 3u32, gqa], [gx, nt, 1], &[
                        &q_b.addr(), &z, &z, &z, &kc_b.addr(), &vc_b.addr(), &z, &z, &z, &out_b.addr(), &xq_b.addr(), &step_b.addr(),
                        &scale.to_bits(), &(nt as u32), &(nh as u32), &(nkv as u32), &0u32, &0u32, &0u32, &0u32,
                    ]).unwrap();
                }
                vk.sync().unwrap();
                line.push_str(&format!(" {lbl}={:5.1}us", t0.elapsed().as_secs_f64() * 1e6 / 100.0));
            }
            for &sp in &[8usize, 16, 32, 64, 128] {
                for _ in 0..5 {
                    vk.dspark_attn_q(q_b.addr(), kc_b.addr(), vc_b.addr(), out_b.addr(), sc_b.addr(), step_b.addr(), nh, nkv, hd, scale, nt, xq_b.addr(), 0, sp).unwrap();
                }
                vk.sync().unwrap();
                let iters = if pos >= 30000 { 40usize } else { 100usize };
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    vk.dspark_attn_q(q_b.addr(), kc_b.addr(), vc_b.addr(), out_b.addr(), sc_b.addr(), step_b.addr(), nh, nkv, hd, scale, nt, xq_b.addr(), 0, sp).unwrap();
                }
                vk.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                line.push_str(&format!(" sp{sp}={us:6.1}us"));
            }
            eprintln!("{line}");
        }

        eprintln!("=== gemv_q XLDS/RPW config sweep (nt=3, cold-ish DRAM stride) ===");
        for &(ty, rows, cols, dual) in &[
            (GgmlType::Q6K, 3072usize, 2304usize, false),
            (GgmlType::Q6K, 3072, 2304, true),
            (GgmlType::Q6K, 2304, 3072, false),
            (GgmlType::Q5K, 3072, 2304, false),
            (GgmlType::Q4K, 3072, 2304, false),
            (GgmlType::Q4_0, 9216, 2304, true),
            (GgmlType::Q4_0, 2304, 9216, false),
            (GgmlType::Q5K, 16896, 2304, false),
        ] {
            let bytes = rows * ty.row_bytes(cols as u64);
            let b1 = vk.alloc(bytes).unwrap();
            let b2 = if dual { Some(vk.alloc(bytes).unwrap()) } else { None };
            let tot = if dual { rows * 2 } else { rows };
            let tot_b = if dual { bytes * 2 } else { bytes };
            let w2_a = b2.as_ref().map_or(0u64, |b| b.addr());
            let y2_a = if dual { y_big.addr() + (nt * rows * 4) as u64 } else { 0u64 };
            let r2 = if dual { rows as u32 } else { 0u32 };
            let nc = gemv_cols(0, ty, cols).unwrap();
            let mut line = format!("  {:5} {:5}x{:<4} d={}:", ty.name(), rows, cols, dual as u8);
            for &(rpw, xlds) in &[(1u32, 0u32), (2, 0), (1, 1), (2, 1), (4, 1)] {
                if xlds > 0 && cols > 2304 { continue; }
                let ws = vk.wspec(ty);
                let spec = [&ws[..], &[nt as u32, 1u32, rpw, xlds]].concat();
                let gx = tot.div_ceil(8 * rpw as usize);
                for _ in 0..10 {
                    vk.run("gemv_q", &spec, [gx, 1, 1], &[&b1.addr(), &xq_big.addr(), &y_big.addr(), &w2_a, &y2_a, &0u64, &(rows as u32), &(rows as u32), &r2, &nc, &1.0f32, &1.0f32, &0.0f32]).unwrap();
                }
                vk.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    vk.run("gemv_q", &spec, [gx, 1, 1], &[&b1.addr(), &xq_big.addr(), &y_big.addr(), &w2_a, &y2_a, &0u64, &(rows as u32), &(rows as u32), &r2, &nc, &1.0f32, &1.0f32, &0.0f32]).unwrap();
                }
                vk.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
                let gbs = (tot_b as f64 / 1e9) / (us * 1e-6);
                line.push_str(&format!(" r{rpw}x{xlds}={us:5.1}us({gbs:3.0})"));
            }
            eprintln!("{line}");
        }

        eprintln!("=== misc small kernels (boost-clock) ===");
        let blocks_b = vk.alloc(5 * nt * 2304 * 4).unwrap();
        let cur_b = vk.alloc(nt * 2304 * 4).unwrap();
        let qm_b = vk.alloc(3 * 2304 * 4).unwrap();
        let nw_b = vk.alloc(3 * 2304 * 4).unwrap();
        let o_b = vk.alloc(3 * nt * 2304 * 4).unwrap();
        let xqm_b = vk.alloc(3 * nt * 2304 * 2).unwrap();
        for _ in 0..20 {
            vk.ink_mix_norm_q(blocks_b.addr(), 4, cur_b.addr(), qm_b.addr(), nw_b.addr(), o_b.addr(), xqm_b.addr(), 2304, nt, 1, 1, 1, 0, 1e-6).unwrap();
        }
        vk.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            vk.ink_mix_norm_q(blocks_b.addr(), 4, cur_b.addr(), qm_b.addr(), nw_b.addr(), o_b.addr(), xqm_b.addr(), 2304, nt, 1, 1, 1, 0, 1e-6).unwrap();
        }
        vk.sync().unwrap();
        eprintln!("  ink_mix_norm_q nb=4 g3: {:.2} us", t0.elapsed().as_secs_f64() * 1e6 / 200.0);

        let rl_b = vk.alloc(nt * 128 * 4).unwrap();
        let rb_b = vk.alloc(128 * 4).unwrap();
        let ids_b = vk.alloc(nt * 8 * 4).unwrap();
        let wts_b = vk.alloc(nt * 8 * 4).unwrap();
        let uids_b = vk.alloc(32 * 4).unwrap();
        let umask_b = vk.alloc(32 * 4).unwrap();
        let ind_b = vk.alloc(24).unwrap();
        for _ in 0..20 {
            vk.run("ink_route_compact", &[], [1, 1, 1], &[&rl_b.addr(), &rb_b.addr(), &ids_b.addr(), &wts_b.addr(), &0u64, &0u64, &0u64, &uids_b.addr(), &umask_b.addr(), &ind_b.addr(), &128u32, &8u32, &1.0f32, &(nt as u32), &72u32, &72u32]).unwrap();
        }
        vk.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            vk.run("ink_route_compact", &[], [1, 1, 1], &[&rl_b.addr(), &rb_b.addr(), &ids_b.addr(), &wts_b.addr(), &0u64, &0u64, &0u64, &uids_b.addr(), &umask_b.addr(), &ind_b.addr(), &128u32, &8u32, &1.0f32, &(nt as u32), &72u32, &72u32]).unwrap();
        }
        vk.sync().unwrap();
        eprintln!("  ink_route_compact g1:   {:.2} us", t0.elapsed().as_secs_f64() * 1e6 / 200.0);

        let down_b = vk.alloc(3 * 64 * 2 * 2304 * 2).unwrap();
        let msg_b = vk.alloc(3 * nt * 2304 * 4).unwrap();
        let gate_b2 = vk.alloc(nt * 3 * 64 * 4).unwrap();
        for &cnt in &[1usize, 3usize] {
            let mut line = format!("  ink_ctrl_gate c={cnt} nt={nt}:");
            for &rpw in &[1u32, 2, 4] {
                let spec: &[u32] = if rpw == 4 { &[] } else { &[0u32, rpw] };
                let gx = 64usize.div_ceil(rpw as usize);
                for _ in 0..20 {
                    vk.run("ink_ctrl_gate", spec, [gx, cnt, 1], &[&down_b.addr(), &cur_b.addr(), &msg_b.addr(), &gate_b2.addr(), &1u32, &2304u32, &64u32, &(nt as u32)]).unwrap();
                }
                vk.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..200 {
                    vk.run("ink_ctrl_gate", spec, [gx, cnt, 1], &[&down_b.addr(), &cur_b.addr(), &msg_b.addr(), &gate_b2.addr(), &1u32, &2304u32, &64u32, &(nt as u32)]).unwrap();
                }
                vk.sync().unwrap();
                line.push_str(&format!(" r{rpw}={:.2}us", t0.elapsed().as_secs_f64() * 1e6 / 200.0));
            }
            eprintln!("{line}");
        }
    }

    #[test]
    fn vulkan_gemmi_r2_and_gemm_f_r2_match_ref() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x4242_cafe_9988_7766u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        // 1. Check LDS fits <= 16 KB for gemmi_r2 and <= 20 KB for gemm_f_r2 across key types & XM values.
        for ty in [GgmlType::IQ3XXS, GgmlType::IQ2S, GgmlType::IQ2XS, GgmlType::IQ4NL, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q2_0] {
            let sbb = (ty.block_bytes() * 256 / ty.block_elems()) as u32;
            for xm in [16u32, 32, 64] {
                let sm = spv_smem::shared_bytes("gemmi_r2", &[0, ty as u32, sbb, 0, 0, xm, 4 * xm, 0, 128], 0).unwrap();
                assert!(sm <= 16384, "gemmi_r2 {ty:?} XM={xm} needs {sm} B > 16 KB");
            }
        }
        // 2. Compare gemmi_r2 directly against gemmi_dp (bit-exact!) across dense (nd=13, 27, 73) and MoE tile lists (cnt=5, 16, 23, 32, 51, 95).
        for &(ty, rows, cols) in &[
            (GgmlType::IQ3XXS, 192usize, 256usize),
            (GgmlType::IQ2S,   192usize, 256usize),
            (GgmlType::IQ2XS,  130usize, 256usize),
            (GgmlType::IQ4NL,  192usize, 256usize),
            (GgmlType::Q2_0,   192usize, 256usize),
            (GgmlType::IQ1M,   130usize, 256usize),
            (GgmlType::Q5K,    130usize, 256usize),
            (GgmlType::Q6K,    192usize, 256usize),
        ] {
            let rb = (cols / ty.block_elems()) * ty.block_bytes();
            let n_exp = 6usize;
            let stride = rows * rb;
            let mut w_raw = vec![0u8; n_exp * stride];
            for blk in w_raw.chunks_exact_mut(ty.block_bytes()) {
                for b in blk.iter_mut() { *b = (next() >> 56) as u8; }
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.04) + 0.005);
                match ty {
                    GgmlType::Q6K => blk[208..210].copy_from_slice(&d0.to_le_bytes()),
                    GgmlType::Q5K => {
                        let dm = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.02) + 0.001);
                        blk[0..2].copy_from_slice(&d0.to_le_bytes());
                        blk[2..4].copy_from_slice(&dm.to_le_bytes());
                    }
                    GgmlType::IQ1M => {
                        let bits = d0.to_bits();
                        blk[49] = (blk[49] & 0x0f) | (((bits & 0x000f) as u8) << 4);
                        blk[51] = (blk[51] & 0x0f) | ((bits & 0x00f0) as u8);
                        blk[53] = (blk[53] & 0x0f) | (((bits >> 4) & 0x00f0) as u8);
                        blk[55] = (blk[55] & 0x0f) | (((bits >> 8) & 0x00f0) as u8);
                    }
                    _ => blk[0..2].copy_from_slice(&d0.to_le_bytes()),
                }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let nd = 222usize; // 5 + 16 + 23 + 32 + 51 + 95 = 222
            let x_vals: Vec<f32> = (0..nd * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(x_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let xq_b = vk.alloc(nd * (cols + cols / 8 + cols / 4)).unwrap();
            vk.run("quant_q8", &[vk.0.llama], [nd, 1, 1], &[&x_b.addr(), &xq_b.addr(), &(cols as u32), &(cols as u32)]).unwrap();
            let ws = vk.wspec(ty);
            let nk = (cols / 64) as u32;
            // Dense test for nd_sub in [13, 27, 73]
            for &nd_sub in &[13usize, 27, 73] {
                let y_ref = vk.alloc(nd_sub * rows * 4).unwrap();
                let y_got = vk.alloc(nd_sub * rows * 4).unwrap();
                let gx = rows.div_ceil(64);
                vk.run("gemmi_dp", &ws, [gx, nd_sub.div_ceil(128), 1],
                    &[&0u64, &w_b.addr(), &xq_b.addr(), &0u64, &y_ref.addr(), &(nd_sub as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
                let xm = if nd_sub <= 16 { 16u32 } else if nd_sub <= 32 { 32u32 } else { 64u32 };
                let s_r2 = [&ws[..], &[xm, 4 * xm, 0, 128]].concat();
                vk.run("gemmi_r2", &s_r2, [gx, nd_sub.div_ceil(xm as usize), 1],
                    &[&0u64, &w_b.addr(), &xq_b.addr(), &0u64, &y_got.addr(), &(nd_sub as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
                let r = read_f32(&vk, &y_ref, nd_sub * rows);
                let g = read_f32(&vk, &y_got, nd_sub * rows);
                assert_eq!(r, g, "gemmi_r2 dense mismatch ty={ty:?} nd={nd_sub}");
            }
            // MoE tile-list test exercising cnt=5, 16, 23, 32, 51, 95 (all 3 XM buckets + m_off loop!)
            let counts = [5u64, 16, 23, 32, 51, 95];
            let mut tiles_h = Vec::with_capacity(counts.len() * 2);
            let mut m0 = 0u64;
            for (ei, &cnt) in counts.iter().enumerate() {
                tiles_h.push(w_b.addr() + (ei * stride) as u64);
                tiles_h.push(m0 | (cnt << 32));
                m0 += cnt;
            }
            let tiles_b = vk.alloc(tiles_h.len() * 8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(tiles_h.as_ptr().cast::<u8>(), tiles_h.len() * 8) }, &tiles_b, 0).unwrap();
            let xrow_h: Vec<i32> = (0..nd).map(|i| ((i * 17) % nd) as i32).collect();
            let xrow_b = vk.alloc(nd * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(xrow_h.as_ptr().cast::<u8>(), nd * 4) }, &xrow_b, 0).unwrap();
            let y_ref = vk.alloc(nd * rows * 4).unwrap();
            let y_got = vk.alloc(nd * rows * 4).unwrap();
            let gx = rows.div_ceil(64);
            vk.run("gemmi_dp", &ws, [gx, counts.len(), 1],
                &[&tiles_b.addr(), &0u64, &xq_b.addr(), &xrow_b.addr(), &y_ref.addr(), &(nd as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
            for &(xm, lo, hi) in &[(16u32, 0u32, 16u32), (32, 16, 32), (64, 32, 128)] {
                let s_r2 = [&ws[..], &[xm, 4 * xm, lo, hi]].concat();
                vk.run("gemmi_r2", &s_r2, [gx, counts.len(), 1],
                    &[&tiles_b.addr(), &0u64, &xq_b.addr(), &xrow_b.addr(), &y_got.addr(), &(nd as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
            }
            let r = read_f32(&vk, &y_ref, nd * rows);
            let g = read_f32(&vk, &y_got, nd * rows);
            assert_eq!(r, g, "gemmi_r2 tiles mismatch ty={ty:?}");
        }
        // 3. Compare gemm_f_r2 vs gemm_f_dp on F32 and BF16 (dense + tile list)
        for &ty in &[GgmlType::F32, GgmlType::BF16] {
            let (rows, cols, nd) = (130usize, 256usize, 73usize);
            let rb = (cols / ty.block_elems()) * ty.block_bytes();
            let mut w_raw = vec![0u8; rows * rb];
            if ty == GgmlType::F32 {
                for c in w_raw.chunks_exact_mut(4) {
                    let v = ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                    c.copy_from_slice(&v.to_le_bytes());
                }
            } else {
                for c in w_raw.chunks_exact_mut(2) {
                    let v = ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                    c.copy_from_slice(&(v.to_bits() >> 16).to_le_bytes()[0..2]);
                }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let x_vals: Vec<f32> = (0..nd * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(x_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let y_ref = vk.alloc(nd * rows * 4).unwrap();
            let y_got = vk.alloc(nd * rows * 4).unwrap();
            let ws = vk.wspec(ty);
            let gx = rows.div_ceil(64);
            let nk = (cols / 64) as u32;
            vk.run("gemm_f_dp", &ws, [gx, nd.div_ceil(128), 1],
                &[&0u64, &w_b.addr(), &x_b.addr(), &0u64, &y_ref.addr(), &(nd as u32), &(cols as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
            let s_r2 = [&ws[..], &[64u32, 256, 0, 128]].concat();
            vk.run("gemm_f_r2", &s_r2, [gx, nd.div_ceil(64), 1],
                &[&0u64, &w_b.addr(), &x_b.addr(), &0u64, &y_got.addr(), &(nd as u32), &(cols as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
            let r = read_f32(&vk, &y_ref, nd * rows);
            let g = read_f32(&vk, &y_got, nd * rows);
            let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff <= 1e-4, "gemm_f_r2 mismatch ty={ty:?} max_diff={max_diff}");
        }
    }

    #[test]
    fn vulkan_attn_prefill_tile_matches_dp() {
        let mut s = 0x9182_7364_55aa_cc11u64;
        let next = |st: &mut u64| -> u64 { *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *st };
        let rf = |st: &mut u64, scale: f32| (((next(st) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale;
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        for &kv_mode in &[0u32, 2u32] {
            let vk = match Vk::new_kv(0, kv_mode, kv_mode) { Ok(v) => v, Err(_) => return };
            for &(hd, nh, nkv) in &[(64usize, 4usize, 2usize), (128, 8, 2), (256, 16, 2)] {
                let (pos0, t) = (96usize, 40usize);
                let total = pos0 + t;
                let kvd = nkv * hd;
                let q_vals: Vec<f32> = (0..t * nh * hd).map(|_| rf(&mut s, 0.5)).collect();
                let k_vals: Vec<f32> = (0..total * kvd).map(|_| rf(&mut s, 0.5)).collect();
                let v_vals: Vec<f32> = (0..total * kvd).map(|_| rf(&mut s, 0.5)).collect();
                let qg_vals: Vec<f32> = (0..t * nh * 2 * hd).map(|_| rf(&mut s, 1.0)).collect();
                let sink_vals: Vec<f32> = (0..nh).map(|_| rf(&mut s, 0.5)).collect();
                let q_b = vk.alloc(q_vals.len() * 4).unwrap();
                let k_f32 = vk.alloc(k_vals.len() * 4).unwrap();
                let v_f32 = vk.alloc(v_vals.len() * 4).unwrap();
                let qg_b = vk.alloc(qg_vals.len() * 4).unwrap();
                let sink_b = vk.alloc(sink_vals.len() * 4).unwrap();
                let step0 = vk.alloc(8).unwrap();
                let step_t = vk.alloc(8).unwrap();
                vk.htod(to_bytes(&q_vals), &q_b, 0).unwrap();
                vk.htod(to_bytes(&k_vals), &k_f32, 0).unwrap();
                vk.htod(to_bytes(&v_vals), &v_f32, 0).unwrap();
                vk.htod(to_bytes(&qg_vals), &qg_b, 0).unwrap();
                vk.htod(to_bytes(&sink_vals), &sink_b, 0).unwrap();
                let s0 = [0i32, 0];
                let st = [pos0 as i32, 0];
                vk.htod(unsafe { std::slice::from_raw_parts(s0.as_ptr().cast::<u8>(), 8) }, &step0, 0).unwrap();
                vk.htod(unsafe { std::slice::from_raw_parts(st.as_ptr().cast::<u8>(), 8) }, &step_t, 0).unwrap();
                let kv_bytes = vk.kv_words(total * kvd, hd) * 2;
                let kc_b = vk.alloc(kv_bytes).unwrap();
                let vc_b = vk.alloc(kv_bytes).unwrap();
                vk.kv_store(k_f32.addr(), v_f32.addr(), kc_b.addr(), vc_b.addr(), kvd, total, step0.addr(), hd).unwrap();
                // QSA mask: 1 bit per 4 keys, mw words per query row.
                let mw = (total / 4 + 1).div_ceil(32);
                let mut qm_vals = vec![0u32; t * mw];
                for qi in 0..t {
                    for w in 0..mw {
                        // Sparse bit pattern with some all-zero tiles (e.g. byte 0 or 1 zeroed) + final block set
                        let mut bits = (next(&mut s) as u32) & 0x50A5_00FFu32;
                        if qi % 3 == 0 { bits &= 0xFFFF_00FFu32; }
                        qm_vals[qi * mw + w] = bits;
                    }
                    let last_blk = (pos0 + qi) >> 2;
                    qm_vals[qi * mw + (last_blk >> 5)] |= 1u32 << (last_blk & 31);
                }
                let qm_b = vk.alloc(qm_vals.len() * 4).unwrap();
                vk.htod(unsafe { std::slice::from_raw_parts(qm_vals.as_ptr().cast::<u8>(), qm_vals.len() * 4) }, &qm_b, 0).unwrap();
                let scale = 1.0f32 / (hd as f32).sqrt();
                let g = nh / nkv;
                let hper = g.min(32);
                let bq = 32 / hper;
                let hgroups = g.div_ceil(hper);
                for &(use_qm, win, use_sink, use_qg) in &[
                    (false, 0i32, false, false),
                    (false, 48i32, true, true),
                    (true, 0i32, false, true),
                ] {
                    let qm_a = if use_qm { qm_b.addr() } else { 0u64 };
                    let mw_a = if use_qm { mw as u32 } else { 0u32 };
                    let sink_a = if use_sink { sink_b.addr() } else { 0u64 };
                    let qg_a = if use_qg { qg_b.addr() } else { 0u64 };
                    let o_ref = vk.alloc(t * nh * hd * 4).unwrap();
                    let o_got = vk.alloc(t * nh * hd * 4).unwrap();
                    vk.run("attn_prefill_dp", &[0, (hd / 32) as u32], [t.div_ceil(4), nh, 1],
                        &[&q_b.addr(), &kc_b.addr(), &vc_b.addr(), &qg_a, &o_ref.addr(), &step_t.addr(), &(t as u32), &(nh as u32), &(nkv as u32), &scale, &qm_a, &mw_a, &0u32, &sink_a, &win]).unwrap();
                    vk.run("attn_prefill_tile", &[0, hd as u32], [t.div_ceil(bq), nkv * hgroups, 1],
                        &[&q_b.addr(), &kc_b.addr(), &vc_b.addr(), &qg_a, &o_got.addr(), &step_t.addr(), &(t as u32), &(nh as u32), &(nkv as u32), &scale, &qm_a, &mw_a,
                          &(bq as u32), &(hper as u32), &(hgroups as u32), &0u32, &sink_a, &win]).unwrap();
                    let r = read_f32(&vk, &o_ref, t * nh * hd);
                    let got = read_f32(&vk, &o_got, t * nh * hd);
                    let max_diff = r.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_diff <= 1e-4, "attn_prefill_tile kv={kv_mode} hd={hd} qm={use_qm} win={win} max_diff={max_diff}");
                }
            }
        }
    }

    #[test]
    fn vulkan_deltanet_chunk_matches_seq() {
        let vk = match Vk::new(0) { Ok(v) => v, Err(_) => return };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let mut s = 0x55aa_1234_9988_7766u64;
        let next = |st: &mut u64| -> u64 { *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *st };
        let rf = |st: &mut u64, scale: f32| (((next(st) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale;
        let (nk, nv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
        let ych = 2 * nk * dk + nv * dv;
        let scale = 1.0f32 / (dk as f32).sqrt();
        for &(t, ilv, with_dtb, with_o) in &[
            (16usize, false, false, true),
            (37usize, true, true, true),
            (64usize, false, false, false),
        ] {
            let mut y_vals = vec![0.0f32; t * ych];
            for tok in 0..t {
                for h in 0..nk {
                    let mut nq = 0.0f32;
                    let mut nk_sq = 0.0f32;
                    for d in 0..dk {
                        let qv = rf(&mut s, 1.0);
                        let kv = rf(&mut s, 1.0);
                        y_vals[tok * ych + h * dk + d] = qv;
                        y_vals[tok * ych + nk * dk + h * dk + d] = kv;
                        nq += qv * qv;
                        nk_sq += kv * kv;
                    }
                    let iq = 1.0 / nq.sqrt().max(1e-6);
                    let ik = 1.0 / nk_sq.sqrt().max(1e-6);
                    for d in 0..dk {
                        y_vals[tok * ych + h * dk + d] *= iq;
                        y_vals[tok * ych + nk * dk + h * dk + d] *= ik;
                    }
                }
                for i in 0..nv * dv { y_vals[tok * ych + 2 * nk * dk + i] = rf(&mut s, 0.5); }
            }
            let beta_vals: Vec<f32> = (0..t * nv).map(|_| if with_dtb { rf(&mut s, 2.0) } else { (next(&mut s) & 0xff) as f32 / 255.0 }).collect();
            let g_vals: Vec<f32> = (0..t * nv).map(|_| if with_dtb { rf(&mut s, 1.0) } else { -((next(&mut s) & 0xff) as f32 / 128.0) }).collect();
            let dtb_vals: Vec<f32> = (0..nv).map(|_| rf(&mut s, 0.5)).collect();
            let ga_vals: Vec<f32> = (0..nv).map(|_| -0.1 - ((next(&mut s) & 0xff) as f32 / 512.0)).collect();
            let s_init: Vec<f32> = (0..nv * dv * dk).map(|_| rf(&mut s, 0.1)).collect();
            let y_b = vk.alloc(y_vals.len() * 4).unwrap();
            let beta_b = vk.alloc(beta_vals.len() * 4).unwrap();
            let g_b = vk.alloc(g_vals.len() * 4).unwrap();
            let dtb_b = vk.alloc(dtb_vals.len() * 4).unwrap();
            let ga_b = vk.alloc(ga_vals.len() * 4).unwrap();
            let s_ref = vk.alloc(s_init.len() * 4).unwrap();
            let s_got = vk.alloc(s_init.len() * 4).unwrap();
            let o_ref = vk.alloc(t * nv * dv * 4).unwrap();
            let o_got = vk.alloc(t * nv * dv * 4).unwrap();
            vk.htod(to_bytes(&y_vals), &y_b, 0).unwrap();
            vk.htod(to_bytes(&beta_vals), &beta_b, 0).unwrap();
            vk.htod(to_bytes(&g_vals), &g_b, 0).unwrap();
            vk.htod(to_bytes(&dtb_vals), &dtb_b, 0).unwrap();
            vk.htod(to_bytes(&ga_vals), &ga_b, 0).unwrap();
            vk.htod(to_bytes(&s_init), &s_ref, 0).unwrap();
            vk.htod(to_bytes(&s_init), &s_got, 0).unwrap();
            let dtb_a = if with_dtb { dtb_b.addr() } else { 0u64 };
            let ga_a = if with_dtb { ga_b.addr() } else { 0u64 };
            let or_a = if with_o { o_ref.addr() } else { 0u64 };
            let og_a = if with_o { o_got.addr() } else { 0u64 };
            let (nc, sgs, rows) = vk.delta_cfg(dk, dv).unwrap();
            let spec = vk.delta_spec(1, nc, sgs, true);
            vk.run("deltanet", &spec, [nv, dv.div_ceil(8 * rows), 1], &[
                &y_b.addr(), &s_ref.addr(), &beta_b.addr(), &g_b.addr(), &or_a, &0u64, &dtb_a, &ga_a, &0u64,
                &(nk as u32), &(nv as u32), &(ilv as u32), &(dk as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32), &0u32,
            ]).unwrap();
            vk.run("deltanet_chunk", &[], [nv, dv / 16, 1], &[
                &y_b.addr(), &s_got.addr(), &beta_b.addr(), &g_b.addr(), &og_a, &dtb_a, &ga_a,
                &(nk as u32), &(nv as u32), &(ilv as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32),
            ]).unwrap();
            let sr = read_f32(&vk, &s_ref, s_init.len());
            let sg = read_f32(&vk, &s_got, s_init.len());
            let s_diff = sr.iter().zip(&sg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(s_diff <= 1e-4, "deltanet_chunk state mismatch t={t} ilv={ilv} dtb={with_dtb} max_diff={s_diff}");
            if with_o {
                let or = read_f32(&vk, &o_ref, t * nv * dv);
                let og = read_f32(&vk, &o_got, t * nv * dv);
                let o_diff = or.iter().zip(&og).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(o_diff <= 1e-4, "deltanet_chunk out mismatch t={t} ilv={ilv} dtb={with_dtb} max_diff={o_diff}");
            }
        }
    }

    #[test]
    fn vulkan_ink_conv_clip_kv_matches_ref() {
        let Ok(vk) = Vk::new_kv(0, 2, 2) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x5151_2345_6789_abcdu64;
        let mut rf = |scale: f32| -> f32 {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_u8 = |b: &Buf, n: usize| -> Vec<u8> { let mut o = vec![0u8; n]; vk.dtoh(b, 0, &mut o).unwrap(); o };
        let (nkv, hd, nc, nt) = (8usize, 128usize, 4usize, 3usize);
        let kw = nkv * hd;
        let kv_row_bytes = 2 * vk.kv_words(kw, hd);
        for &(which, has_taps, use_pos_ptr) in &[(0u32, true, false), (1u32, true, false), (0u32, false, true), (1u32, false, true)] {
            let cur_v: Vec<f32> = (0..nt * kw).map(|_| rf(2.0)).collect();
            let w_v: Vec<f32> = (0..kw * nc).map(|_| rf(0.5)).collect();
            let taps_v: Vec<f32> = (0..nt * nkv * nc).map(|_| rf(0.5)).collect();
            let hist_v: Vec<f32> = (0..(nc - 1) * kw).map(|_| rf(1.5)).collect();
            let cur_b = vk.alloc(cur_v.len() * 4).unwrap();
            let w_b = vk.alloc(w_v.len() * 4).unwrap();
            let taps_b = vk.alloc(taps_v.len() * 4).unwrap();
            let h_ref = vk.alloc(hist_v.len() * 4).unwrap();
            let h_got = vk.alloc(hist_v.len() * 4).unwrap();
            let log_ref = vk.alloc(nt * kw * 4).unwrap();
            let log_got = vk.alloc(nt * kw * 4).unwrap();
            let tmp_b = vk.alloc(nt * kw * 4).unwrap();
            let ring = if use_pos_ptr { 16usize } else { nt };
            let pos0 = if use_pos_ptr { 14usize } else { 0usize };
            let pos_b = vk.alloc(4).unwrap();
            vk.htod(&(pos0 as i32).to_le_bytes(), &pos_b, 0).unwrap();
            let dst_ref = vk.alloc(ring * kv_row_bytes).unwrap();
            let dst_got = vk.alloc(ring * kv_row_bytes).unwrap();
            vk.memset(&dst_ref).unwrap();
            vk.memset(&dst_got).unwrap();
            vk.htod(to_bytes(&cur_v), &cur_b, 0).unwrap();
            vk.htod(to_bytes(&w_v), &w_b, 0).unwrap();
            vk.htod(to_bytes(&taps_v), &taps_b, 0).unwrap();
            vk.htod(to_bytes(&hist_v), &h_ref, 0).unwrap();
            vk.htod(to_bytes(&hist_v), &h_got, 0).unwrap();

            let taps_a = if has_taps { taps_b.addr() } else { 0 };
            let (thr, eps) = if which == 0 { (5.0f32, 0.0f32) } else { (0.0f32, 1e-6f32) };
            vk.ink_conv_fused(cur_b.addr(), 0, w_b.addr(), taps_a, h_ref.addr(), log_ref.addr(), tmp_b.addr(), 0, kw, nc, hd, nt, 0).unwrap();
            if which == 0 {
                if use_pos_ptr {
                    vk.ink_clip_pos(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), ring, pos_b.addr(), 0.0, 1.0).unwrap();
                } else {
                    vk.ink_clip_n(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
                }
            } else if use_pos_ptr {
                vk.ink_clip_pos_v(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), ring, pos_b.addr(), 0.0, 1.0).unwrap();
            } else {
                vk.ink_clip_n_v(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
            }
            assert!(vk.ink_conv_clip_kv(
                cur_b.addr(), w_b.addr(), taps_a, h_got.addr(), log_got.addr(), dst_got.addr(),
                if use_pos_ptr { pos_b.addr() } else { 0 }, nkv, hd, nc, nt, thr, eps,
                if use_pos_ptr { 0 } else { pos0 }, ring, which,
            ).unwrap());
            assert_eq!(read_u8(&h_got, hist_v.len() * 4), read_u8(&h_ref, hist_v.len() * 4), "hist mismatch");
            assert_eq!(read_u8(&log_got, nt * kw * 4), read_u8(&log_ref, nt * kw * 4), "log mismatch");
            assert_eq!(read_u8(&dst_got, ring * kv_row_bytes), read_u8(&dst_ref, ring * kv_row_bytes),
                "kv dst mismatch which={which} taps={has_taps} pos_ptr={use_pos_ptr}");
        }
    }
}

