//! Cross-Vendor Native CUDA (NVIDIA) / HIP (AMD) / MACA (MetaX) Protocol, Pointer Overflow,
//! Divergent Barrier, and 256-State Wave64 MMA Bitvector Verifier.
//!
//! Emits:
//! - `KP44`: 32-bit `int` index * stride/dimension pointer offset overflow risk inside `__global__`/`__device__`.
//! - `KP45`: Proven divergent warp/CTA barrier (`__syncwarp` / `__builtin_amdgcn_wave_barrier` under
//!   `lane < K < wave_size`, or `__syncthreads` / `s_barrier` inside single-lane / sub-warp `if`).
//! - `KP46`: MetaX Wave64 `__builtin_mxc_mma_16x16x16*` 256-state `(lane, v)` fragment coordinate
//!   transpose proof (`Severity::Error`), and Wave64 half-wave shuffle reduction loop starting
//!   at `16` without `32` on AMD CDNA / MetaX MACA (`Severity::Warning` / `strict_portability`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;

use crate::lint::{excerpt_of, LintDiagnostic, PreflightPolicy, Severity};

macro_rules! static_re {
    ($pat:literal $(,)?) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("valid static regex"))
    }};
}

pub fn verify_native_cpp_kernel(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    policy: &PreflightPolicy,
) -> Vec<LintDiagnostic> {
    let mut diags = Vec::new();
    let wave_size = infer_wave_size(code_lines, policy);

    check_divergent_barriers(code_lines, raw_lines, wave_size, &mut diags);
    check_wave64_mma_and_reductions(code_lines, raw_lines, wave_size, policy, &mut diags);
    check_cpp_int32_pointer_overflow(code_lines, raw_lines, &mut diags);
    super::abstract_domains::verify_cpp_abstract_domains(code_lines, raw_lines, &mut diags);
    super::recurring_defects::check_cpp(code_lines, raw_lines, &mut diags);

    diags
}

fn infer_wave_size(code_lines: &[(usize, String)], policy: &PreflightPolicy) -> u32 {
    if let Some(ws) = policy.target_warp_size {
        return (ws as u32).clamp(32, 64);
    }
    let lang = policy.language.to_ascii_lowercase();
    let backend = policy
        .target_backend
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_rdna_wave32 = backend.contains("gfx10")
        || backend.contains("gfx11")
        || backend.contains("gfx12")
        || backend.contains("rdna");
    if lang == "maca"
        || backend.contains("maca")
        || backend.contains("metax")
        || backend.contains("xcore")
        || backend.contains("c500")
        || backend.contains("c550")
        || backend.contains("c600")
        || backend.contains("n260")
        || backend.contains("gfx908")
        || backend.contains("gfx90a")
        || backend.contains("gfx94")
        || backend.contains("gfx95")
        || (!is_rdna_wave32 && (backend.contains("rocm") || backend == "hip" || lang == "hip"))
    {
        return 64;
    }
    if code_lines
        .iter()
        .any(|(_, c)| c.contains("__builtin_mxc_") || c.contains("WARP_SIZE == 64"))
    {
        return 64;
    }
    32
}

/// KP45: Proven divergent warp/CTA barrier synchronization.
fn check_divergent_barriers(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    wave_size: u32,
    diags: &mut Vec<LintDiagnostic>,
) {
    let re_lane_lt = static_re!(
        r"\bif\s*\(\s*(?:lane|lane_id|laneid|\(\s*threadIdx\.x\s*(?:&\s*(?:31|63)|%\s*(?:32|64))\s*\))\s*<\s*(\d+)\s*\)"
    );
    let re_single_thread_if =
        static_re!(r"\bif\s*\(\s*(?:threadIdx\.x|tid|lane|lane_id|laneid)\s*==\s*(\d+)\s*\)");
    let re_syncwarp = static_re!(r"\b(?:__syncwarp|__builtin_amdgcn_wave_barrier)\s*\(");
    let re_syncthreads = static_re!(r"\b(?:__syncthreads|__builtin_amdgcn_s_barrier)\s*\(");

    let mut brace_depth: i32 = 0;
    let mut lane_guard: Option<(i32, u32)> = None;
    let mut single_lane_guard: Option<(i32, u32)> = None;

    for (lineno, code) in code_lines {
        let orig = raw_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or(code);

        let mut inline_lane_lt: Option<u32> = None;
        if let Some(caps) = re_lane_lt.captures(code) {
            if let Ok(k) = caps[1].parse::<u32>() {
                if k > 0 && k < wave_size {
                    inline_lane_lt = Some(k);
                    if code.contains('{') && lane_guard.is_none() {
                        lane_guard = Some((brace_depth, k));
                    }
                }
            }
        }

        let mut inline_single_eq: Option<u32> = None;
        if let Some(caps) = re_single_thread_if.captures(code) {
            if let Ok(cval) = caps[1].parse::<u32>() {
                inline_single_eq = Some(cval);
                if code.contains('{') && single_lane_guard.is_none() {
                    single_lane_guard = Some((brace_depth, cval));
                }
            }
        }

        let active_lane_lt = inline_lane_lt.or_else(|| lane_guard.map(|(_, k)| k));
        if let Some(limit) = active_lane_lt {
            if re_syncwarp.is_match(code) {
                // Bitvector proof over `lane in 0..wave_size`: exists `lane >= limit && lane < wave_size`!
                let excluded_lane = limit;
                diags.push(LintDiagnostic {
                    rule_id: "KP45".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: format!(
                        "divergent-warp-barrier: `__syncwarp()` called under divergent `lane < {limit}` on {wave_size}-lane wavefront (witness excluded_lane={excluded_lane})"
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        let active_single = inline_single_eq.or_else(|| single_lane_guard.map(|(_, c)| c));
        if let Some(cval) = active_single {
            if re_syncthreads.is_match(code) {
                diags.push(LintDiagnostic {
                    rule_id: "KP45".into(),
                    severity: Severity::Error,
                    line: *lineno,
                    message: format!(
                        "divergent-cta-barrier: CTA barrier called inside single-thread guard (`tid/lane == {cval}`), deadlocking multi-thread blocks"
                    ),
                    excerpt: excerpt_of(orig),
                });
            }
        }

        let opens = code.bytes().filter(|&b| b == b'{').count() as i32;
        let closes = code.bytes().filter(|&b| b == b'}').count() as i32;
        brace_depth += opens - closes;
        if let Some((d, _)) = lane_guard {
            if brace_depth <= d {
                lane_guard = None;
            }
        }
        if let Some((d, _)) = single_lane_guard {
            if brace_depth <= d {
                single_lane_guard = None;
            }
        }
    }
}

/// KP46:
/// 1) Finite 256-state (`lane in 0..64, v in 0..4`) bitvector equivalence check for MetaX XCORE
///    `__builtin_mxc_mma_16x16x16{f16,bf16,i8}(arg0, arg1, acc)` fragment coordinate binding.
/// 2) Wave64 half-wave shuffle reduction loop (`for (int offset = 16; offset > 0; offset >>= 1)`)
///    omitting lanes 32..63 on AMD CDNA / MetaX MACA.
fn check_wave64_mma_and_reductions(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    wave_size: u32,
    policy: &PreflightPolicy,
    diags: &mut Vec<LintDiagnostic>,
) {
    let re_mma = static_re!(
        r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*__builtin_mxc_mma_16x16x16(?:f16|bf16|i8)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
    );

    for (idx, raw) in raw_lines.iter().enumerate() {
        let no_cmt = raw.split("//").next().unwrap_or(raw);
        let Some(caps) = re_mma.captures(no_cmt) else {
            continue;
        };
        let acc_lhs = &caps[1];
        let arg0 = &caps[2];
        let arg1 = &caps[3];
        let acc_rhs = &caps[4];
        if acc_lhs != acc_rhs {
            continue;
        }

        let win_lo = idx.saturating_sub(35);
        let win_hi = (idx + 41).min(raw_lines.len());
        let before = raw_lines[win_lo..idx].join("\n");
        let after = raw_lines[idx + 1..win_hi].join("\n");

        let (Some(t0), Some(t1), Some((st_grp4v_tag, st_idx16_tag))) = (
            extract_frag_tile_tag(arg0, &before),
            extract_frag_tile_tag(arg1, &before),
            extract_acc_store_coords(acc_lhs, &after),
        ) else {
            continue;
        };

        // Exact 256-state finite bitvector verification over `lane in 0..64, v in 0..4`:
        // Assign distinct canonical tile IDs (1, 2, 3, 4) to unique symbolic tile tags.
        let mut tag_ids: BTreeMap<&str, u16> = BTreeMap::new();
        for tg in [
            t0.as_str(),
            t1.as_str(),
            st_grp4v_tag.as_str(),
            st_idx16_tag.as_str(),
        ] {
            let next_id = (tag_ids.len() as u16) + 1;
            tag_ids.entry(tg).or_insert(next_id);
        }
        let tile0 = tag_ids[t0.as_str()];
        let tile1 = tag_ids[t1.as_str()];
        let st_t0 = tag_ids[st_grp4v_tag.as_str()];
        let st_t1 = tag_ids[st_idx16_tag.as_str()];

        type MmaWitness = (u16, u16, (u16, u16), (u16, u16));
        let mut mismatch_witness: Option<MmaWitness> = None;
        'outer: for lane in 0u16..64 {
            let idx16 = lane & 15;
            let grp = lane >> 4;
            for v in 0u16..4 {
                let grp4v = (grp << 2) + v;
                let mma_c0 = tile0 * 16 + grp4v;
                let mma_c1 = tile1 * 16 + idx16;
                let st_c0 = st_t0 * 16 + grp4v;
                let st_c1 = st_t1 * 16 + idx16;
                if mma_c0 != st_c0 || mma_c1 != st_c1 {
                    mismatch_witness = Some((lane, v, (mma_c0, mma_c1), (st_c0, st_c1)));
                    break 'outer;
                }
            }
        }

        if let Some((lv, vv, (mc0, mc1), (sc0, sc1))) = mismatch_witness {
            diags.push(LintDiagnostic {
                rule_id: "KP46".into(),
                severity: Severity::Error,
                line: idx + 1,
                message: format!(
                    "wave64-mma-fragment-transpose: MMA({arg0}[{t0}], {arg1}[{t1}]) binds (grp*4+v -> {t0}, idx16 -> {t1}), but `{acc_lhs}` store expects (grp*4+v -> {st_grp4v_tag}, idx16 -> {st_idx16_tag}) [witness lane={lv}, v={vv}: mma=({mc0},{mc1}) != store=({sc0},{sc1})]"
                ),
                excerpt: excerpt_of(raw),
            });
        }
    }

    // Wave64 half-wave shuffle reduction loop check (`for (int offset = 16; offset > 0; offset >>= 1)`)
    if wave_size == 64 {
        let re_loop16 = static_re!(
            r"\bfor\s*\(\s*(?:int|uint32_t|unsigned)?\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*16\s*;\s*[A-Za-z_][A-Za-z0-9_]*\s*>\s*0\s*;\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:>>=\s*1|/=\s*2)"
        );
        let re_has_32 = static_re!(
            r"\b__shfl_(?:down|xor)(?:_sync)?\s*\([^;]*,\s*32\b|\bwarpSize\s*(?:/\s*2|>>\s*1)"
        );
        let has_32 = code_lines.iter().any(|(_, c)| re_has_32.is_match(c));
        let sev = if policy.strict_portability {
            Severity::Error
        } else {
            Severity::Warning
        };
        if !has_32 {
            for (lineno, code) in code_lines {
                if re_loop16.is_match(code) {
                    let orig = raw_lines
                        .get(lineno.saturating_sub(1))
                        .copied()
                        .unwrap_or(code);
                    diags.push(LintDiagnostic {
                        rule_id: "KP46".into(),
                        severity: sev,
                        line: *lineno,
                        message: "wave64-half-wave-reduction-loop: shuffle reduction loop starts at 16 instead of 32 (`warpSize / 2`) on a 64-lane wavefront, silently dropping lanes 32..63".into(),
                        excerpt: excerpt_of(orig),
                    });
                }
            }
        }
    }
}

fn extract_frag_tile_tag(var_name: &str, before_text: &str) -> Option<String> {
    let re_sm_k = static_re!(r"sm_k(?:_[A-Za-z0-9]+)?\[\s*([A-Za-z0-9_]+)\s*\*\s*16");
    let re_sm_k_nested =
        static_re!(r"sm_k\[[^\]]+\]\[\s*([A-Za-z0-9_]+)\s*\*\s*16\s*\+\s*idx16\s*\]");

    for line in before_text.lines().rev() {
        let no_cmt = line.split("//").next().unwrap_or(line);
        if contains_word(no_cmt, var_name)
            && (no_cmt.contains('=') || no_cmt.contains("split_") || no_cmt.contains("unpack_q8_0"))
        {
            if no_cmt.contains("sm_q") || no_cmt.contains("Q_norm_") {
                return Some("Q".into());
            }
            if let Some(caps) = re_sm_k.captures(no_cmt) {
                return Some(format!("K_{}", &caps[1]));
            }
            if no_cmt.contains("sm_yq[") {
                return Some("Y_COL".into());
            }
            if no_cmt.contains("sm_x[") || no_cmt.contains("sr[") || no_cmt.contains("unpack_q8_0")
            {
                return Some("W_ROW".into());
            }
        }
    }

    // Multi-line helper call fallback `var_name = load_frag(...);`
    if let Some(pos) = before_text.rfind(var_name) {
        let tail = &before_text[pos..];
        if let Some(semi) = tail.find(';') {
            let stmt = &tail[..semi];
            if stmt.contains('=') {
                if stmt.contains("sm_q[") {
                    return Some("Q".into());
                }
                if let Some(caps) = re_sm_k_nested.captures(stmt) {
                    return Some(format!("K_{}", &caps[1]));
                }
                if let Some(caps) = re_sm_k.captures(stmt) {
                    return Some(format!("K_{}", &caps[1]));
                }
            }
        }
    }
    None
}

fn extract_acc_store_coords(acc_var: &str, after_text: &str) -> Option<(String, String)> {
    let re_suffix = static_re!(r"_(?:hi|lo|hh|hl|lh|ll)$");
    let re_row_m = static_re!(r"row_m\s*=\s*([A-Za-z0-9_]+)\s*\*\s*16");
    let re_col_j = static_re!(r"col_j\s*=\s*([A-Za-z0-9_]+)\s*\*\s*16\s*\+\s*idx16");
    let re_buf_w = static_re!(
        r"buf->W(?:_hi)?\[\(\s*([A-Za-z0-9_]+)\s*\*\s*16\s*\+\s*grp\s*\*\s*4\s*\+\s*v[i]?\s*\)\s*\*\s*128\s*\+\s*([A-Za-z0-9_]+)\s*\*\s*16\s*\+\s*idx16\s*\]"
    );

    let base_acc = re_suffix.replace(acc_var, "");
    let mentions_acc = after_text.contains(&format!("{acc_var}["))
        || after_text.contains(&format!("{base_acc}["))
        || contains_word(after_text, base_acc.as_ref());

    if after_text.contains("sm_L[row_m][col_j]") && mentions_acc {
        let r_tag = re_row_m
            .captures(after_text)
            .map_or_else(|| "Q".into(), |c| format!("K_{}", &c[1]));
        let c_tag = re_col_j
            .captures(after_text)
            .map_or_else(|| "K_bj".into(), |c| format!("K_{}", &c[1]));
        return Some((r_tag, c_tag));
    }
    if after_text.contains("sm_aqk_w") && mentions_acc {
        let c_tag = re_col_j
            .captures(after_text)
            .map_or_else(|| "K_bj".into(), |c| format!("K_{}", &c[1]));
        return Some(("Q".into(), c_tag));
    }
    if let Some(wm) = re_buf_w.captures(after_text) {
        if mentions_acc {
            return Some((format!("K_{}", &wm[1]), format!("K_{}", &wm[2])));
        }
    }
    let needle_acc0 = format!("{acc_var}[0]");
    for ln in after_text.lines() {
        if ln.contains("acc[ct][0]") && ln.contains(&needle_acc0) {
            return Some(("Y_COL".into(), "W_ROW".into()));
        }
    }
    None
}

/// KP44: 32-bit `int` index * stride pointer offset overflow risk inside `__global__` / `__device__` C++ kernels.
fn check_cpp_int32_pointer_overflow(
    code_lines: &[(usize, String)],
    raw_lines: &[&str],
    diags: &mut Vec<LintDiagnostic>,
) {
    let re_kernel_hdr = static_re!(r"\b__(?:global|device)__\b");
    let re_i32_stride_param = static_re!(
        r"\b(?:const\s+)?(?:int|int32_t|uint32_t|unsigned)\s+([A-Za-z_][A-Za-z0-9_]*stride[A-Za-z0-9_]*)\b"
    );
    let re_i32_local_decl = static_re!(
        r"\b(?:const\s+)?(?:int|int32_t|uint32_t|unsigned)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);"
    );
    let re_i32_idx_src = static_re!(r"\b(?:blockIdx|gridDim)\.[xyz]\b");
    let re_i64_cast = static_re!(
        r"\b(?:int64_t|uint64_t|size_t|ptrdiff_t|index_t|long|intptr_t)\b|\b\d+(?:LL|ULL|ll|ull)\b"
    );
    let re_ident = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\b");
    let re_mul_pair = static_re!(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\b");
    let re_params_3way_mul = static_re!(
        r"\b(?:params\.|[A-Za-z_][A-Za-z0-9_]*)(?:seqlen|num_tokens|batch|bid|bidx|blockIdx\.[xyz])[A-Za-z0-9_.]*\s*\*\s*[A-Za-z0-9_.]*(?:h|heads|stride|hidden|dim|cols)[A-Za-z0-9_.]*(?:\s*\*\s*[A-Za-z0-9_.]*(?:d|dim|stride)[A-Za-z0-9_.]*)?"
    );
    let re_const_mul_bid = static_re!(r"\b\d+\s*\*\s*(?:bid[A-Za-z0-9_]*|blockIdx\.[xyz])\b");

    let mut in_kernel = false;
    let mut brace_depth: i32 = 0;
    let mut kernel_start_depth: i32 = 0;
    let mut i32_strides: BTreeSet<String> = BTreeSet::new();
    let mut i32_block_idxs: BTreeSet<String> = BTreeSet::new();
    let mut warned_pairs: BTreeSet<String> = BTreeSet::new();

    for (lineno, code) in code_lines {
        if !in_kernel && re_kernel_hdr.is_match(code) {
            in_kernel = true;
            kernel_start_depth = brace_depth;
            i32_strides.clear();
            i32_block_idxs.clear();
            warned_pairs.clear();
        }
        if in_kernel {
            for caps in re_i32_stride_param.captures_iter(code) {
                i32_strides.insert(caps[1].to_string());
            }
            for caps in re_i32_local_decl.captures_iter(code) {
                let lhs = &caps[1];
                let rhs = &caps[2];
                if !re_i64_cast.is_match(rhs)
                    && (re_i32_idx_src.is_match(rhs)
                        || re_ident
                            .find_iter(rhs)
                            .any(|m| i32_block_idxs.contains(m.as_str())))
                {
                    i32_block_idxs.insert(lhs.to_string());
                }
            }
            // Strip any LHS type declaration (`const index_t foo = ...`) before checking for 64-bit casts on RHS.
            let rhs_part = code.split_once('=').map_or(code.as_str(), |(_, r)| r);
            if warned_pairs.len() < 8 {
                if let Some(m3) = re_params_3way_mul
                    .find(rhs_part)
                    .or_else(|| re_const_mul_bid.find(rhs_part))
                {
                    let expr_str = m3.as_str();
                    // Check a small local window around the match for an explicit 64-bit cast/literal.
                    let w_lo = m3.start().saturating_sub(24);
                    let w_hi = (m3.end() + 16).min(rhs_part.len());
                    let local_win = &rhs_part
                        [rhs_part.floor_char_boundary(w_lo)..rhs_part.ceil_char_boundary(w_hi)];
                    if !re_i64_cast.is_match(local_win) && warned_pairs.insert(expr_str.to_string())
                    {
                        let orig = raw_lines
                            .get(lineno.saturating_sub(1))
                            .copied()
                            .unwrap_or(code);
                        diags.push(LintDiagnostic {
                            rule_id: "KP44".into(),
                            severity: Severity::Warning,
                            line: *lineno,
                            message: format!(
                                "cpp-int32-pointer-offset-overflow: 32-bit product `{expr_str}` risks int32 overflow past 2^31 elements; promote leading factor to `int64_t` / `size_t` / `1LL`"
                            ),
                            excerpt: excerpt_of(orig),
                        });
                    }
                }
            }
            if warned_pairs.len() < 8 && !i32_strides.is_empty() && rhs_part.contains('*') {
                for mc in re_mul_pair.captures_iter(rhs_part) {
                    let a = &mc[1];
                    let b = &mc[2];
                    let hit = ((a == "x" || i32_block_idxs.contains(a)) && i32_strides.contains(b))
                        || ((b == "x" || i32_block_idxs.contains(b)) && i32_strides.contains(a));
                    if hit {
                        let w_lo = mc
                            .get(0)
                            .expect("group 0 is the whole match")
                            .start()
                            .saturating_sub(24);
                        let w_hi = (mc.get(0).expect("group 0 is the whole match").end() + 16)
                            .min(rhs_part.len());
                        let local_win = &rhs_part
                            [rhs_part.floor_char_boundary(w_lo)..rhs_part.ceil_char_boundary(w_hi)];
                        let key = format!("{a}*{b}");
                        if !re_i64_cast.is_match(local_win) && warned_pairs.insert(key) {
                            let orig = raw_lines
                                .get(lineno.saturating_sub(1))
                                .copied()
                                .unwrap_or(code);
                            diags.push(LintDiagnostic {
                                rule_id: "KP44".into(),
                                severity: Severity::Warning,
                                line: *lineno,
                                message: format!(
                                    "cpp-int32-pointer-offset-overflow: 32-bit index `{a} * {b}` with 32-bit stride overflows past 2^31 elements; promote stride or index to `int64_t` / `size_t`"
                                ),
                                excerpt: excerpt_of(orig),
                            });
                        }
                    }
                }
            }
        }
        let opens = code.bytes().filter(|&b| b == b'{').count() as i32;
        let closes = code.bytes().filter(|&b| b == b'}').count() as i32;
        brace_depth += opens - closes;
        if in_kernel && opens + closes > 0 && brace_depth <= kernel_start_depth {
            in_kernel = false;
        }
    }
}

pub(super) fn contains_word(haystack: &str, word: &str) -> bool {
    if word.is_empty() || haystack.len() < word.len() {
        return false;
    }
    let hb = haystack.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(word) {
        let s = pos + rel;
        let e = s + word.len();
        let p_ok = s == 0 || !(hb[s - 1].is_ascii_alphanumeric() || hb[s - 1] == b'_');
        let n_ok = e == hb.len() || !(hb[e].is_ascii_alphanumeric() || hb[e] == b'_');
        if p_ok && n_ok {
            return true;
        }
        pos = s + 1;
        while pos < hb.len() && !haystack.is_char_boundary(pos) {
            pos += 1;
        }
    }
    false
}
