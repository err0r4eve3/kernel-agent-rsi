use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtxasKernelInfo {
    pub name: String,
    pub registers_per_thread: Option<u64>,
    pub smem_bytes: u64,
    pub lmem_bytes: u64,
    pub spill_stores_bytes: u64,
    pub spill_loads_bytes: u64,
    pub cmem_bytes: u64,
    pub has_spills: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtxasReport {
    pub kernels: Vec<PtxasKernelInfo>,
    pub has_spills: bool,
    pub total_spill_bytes: u64,
    pub max_registers_per_thread: Option<u64>,
    pub warnings: Vec<String>,
}

/// Parses `nvcc --ptxas-options=-v` output into structured per-kernel resource usage.
pub fn parse_ptxas_output(stderr: &str) -> PtxasReport {
    let re_compile = static_re!(r"Compiling entry function '([^']+)'");
    let re_fn_props =
        static_re!(r"(?i)Function\s+properties\s+for\s+['`]?([A-Za-z0-9_:$<>]+)['`]?");
    let re_regs = static_re!(r"\bUsed\s+(\d+)\s+registers\b");
    let re_smem = static_re!(r"(\d+)\s+bytes\s+smem");
    let re_lmem = static_re!(r"(\d+)\s+bytes\s+lmem");
    let re_stack_frame = static_re!(r"(?i)(\d+)\s+bytes?\s+stack\s+frame");
    let re_spill_store = static_re!(r"(?i)(\d+)\s+bytes?\s+spill\s+stores?");
    let re_spill_load = static_re!(r"(?i)(\d+)\s+bytes?\s+spill\s+loads?");
    let re_cmem = static_re!(r"(\d+)\s+bytes\s+cmem\[0\]");

    let mut kernels: Vec<PtxasKernelInfo> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut pending_stack = 0u64;
    let mut pending_spill_s = 0u64;
    let mut pending_spill_l = 0u64;

    for line in stderr.lines() {
        if let Some(caps) = re_compile.captures(line) {
            current_name = Some(caps[1].to_string());
            pending_stack = 0;
            pending_spill_s = 0;
            pending_spill_l = 0;
            continue;
        }
        if let Some(caps) = re_fn_props.captures(line) {
            if current_name.is_none() {
                current_name = Some(caps[1].to_string());
            }
            continue;
        }
        if !re_regs.is_match(line) {
            if let Some(sf) = re_stack_frame
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
            {
                pending_stack = pending_stack.max(sf);
            }
            if let Some(ss) = re_spill_store
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
            {
                pending_spill_s = pending_spill_s.max(ss);
            }
            if let Some(sl) = re_spill_load
                .captures(line)
                .and_then(|c| c[1].parse::<u64>().ok())
            {
                pending_spill_l = pending_spill_l.max(sl);
            }
            continue;
        }
        let regs = re_regs
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok());
        let smem = re_smem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let stack = re_stack_frame
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(pending_stack);
        let lmem = re_lmem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(stack);
        let spill_s = re_spill_store
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(pending_spill_s);
        let spill_l = re_spill_load
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0)
            .max(pending_spill_l);
        let cmem = re_cmem
            .captures(line)
            .and_then(|c| c[1].parse::<u64>().ok())
            .unwrap_or(0);
        let has_spills = spill_s > 0 || spill_l > 0 || lmem > 0 || stack > 0;
        let name = current_name
            .take()
            .unwrap_or_else(|| format!("kernel_{}", kernels.len()));
        pending_stack = 0;
        pending_spill_s = 0;
        pending_spill_l = 0;
        kernels.push(PtxasKernelInfo {
            name,
            registers_per_thread: regs,
            smem_bytes: smem,
            lmem_bytes: lmem,
            spill_stores_bytes: spill_s,
            spill_loads_bytes: spill_l,
            cmem_bytes: cmem,
            has_spills,
        });
    }

    let mut total_spill_bytes = 0u64;
    let mut max_regs: Option<u64> = None;
    let mut warnings = Vec::new();
    for k in &kernels {
        total_spill_bytes += k.spill_stores_bytes + k.spill_loads_bytes;
        if let Some(r) = k.registers_per_thread {
            max_regs = Some(max_regs.map_or(r, |m| m.max(r)));
            if r >= 128 {
                warnings.push(format!(
                    "kernel '{}' uses {r} registers/thread (>=128 may sharply limit occupancy)",
                    k.name
                ));
            }
        }
        if k.has_spills {
            warnings.push(format!(
                "kernel '{}' spilled registers (lmem={}B, spill_stores={}B, spill_loads={}B)",
                k.name, k.lmem_bytes, k.spill_stores_bytes, k.spill_loads_bytes
            ));
        }
    }

    let has_spills = kernels.iter().any(|k| k.has_spills);
    PtxasReport {
        kernels,
        has_spills,
        total_spill_bytes,
        max_registers_per_thread: max_regs,
        warnings,
    }
}
