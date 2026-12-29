//! MAGOS-inspired megakernel task-graph (`G`) & worker-FIFO (`S`) static deadlock checker,
//! SM idle-time estimator, byte-ratio cost rebasing, and deduplicated two-heap HEFT cost-grid planner.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MAX_GRID_COMBINATIONS: usize = 4096;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskNode {
    pub id: usize,
    #[serde(default)]
    pub opcode: u32,
    #[serde(default)]
    pub layer: Option<u32>,
    #[serde(default)]
    pub nominal_bytes: f64,
    #[serde(default)]
    pub parents: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskGraphSpec {
    pub tasks: Vec<TaskNode>,
    pub workers: usize,
    /// Fixed L2/inter-SM ready-notification latency (microseconds) added to cross-worker DAG
    /// edges (`worker[parent] != worker[child]`), e.g. ~0.73 us on H100 and ~1.05 us on B200
    /// (arXiv:2612.37482). Defaults to 0.0 for intra-worker edges and backward compatibility.
    #[serde(default)]
    pub inter_worker_handoff_us: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdleBlocker {
    pub producer_id: usize,
    pub opcode: u32,
    pub layer: Option<u32>,
    pub cumulative_wait_us: f64,
    pub waiter_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleValidationReport {
    pub valid: bool,
    pub task_count: usize,
    pub workers: usize,
    pub queue_hash: String,
    #[serde(default)]
    pub linear_order: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cycle_witness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_makespan_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_bound_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dag_critical_path_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_idle_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_blocking_producers: Vec<IdleBlocker>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CostTableSpec {
    #[serde(default = "default_cost_base")]
    pub base: String, // "bytes" | "unit"
    #[serde(default)]
    pub global: BTreeMap<u32, Vec<f64>>,
    #[serde(default)]
    pub layers: BTreeMap<u32, BTreeMap<u32, Vec<f64>>>,
}

fn default_cost_base() -> String {
    "bytes".into()
}

impl Default for CostTableSpec {
    fn default() -> Self {
        Self {
            base: default_cost_base(),
            global: BTreeMap::new(),
            layers: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScalarCostTable {
    #[serde(default = "default_cost_base")]
    pub base: String,
    #[serde(default)]
    pub global: BTreeMap<u32, f64>,
    #[serde(default)]
    pub layers: BTreeMap<u32, BTreeMap<u32, f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedScheduleCandidate {
    pub trial_index: usize,
    pub queue_hash: String,
    pub is_duplicate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_of_trial: Option<usize>,
    pub cost_table: ScalarCostTable,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queues: Vec<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_makespan_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_idle_fraction: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleGridReport {
    pub total_trials: usize,
    pub unique_plans: usize,
    pub duplicates_skipped: usize,
    pub best_queue_hash: String,
    pub best_queues: Vec<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_estimated_makespan_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_estimated_idle_fraction: Option<f64>,
    pub candidates: Vec<PlannedScheduleCandidate>,
}

pub fn hash_queues(queues: &[Vec<usize>]) -> String {
    let mut hasher = Sha256::new();
    for (w, q) in queues.iter().enumerate() {
        if w > 0 {
            hasher.update(b"|");
        }
        hasher.update(w.to_string().as_bytes());
        hasher.update(b":");
        for (i, &t) in q.iter().enumerate() {
            if i > 0 {
                hasher.update(b",");
            }
            hasher.update(t.to_string().as_bytes());
        }
    }
    hex::encode(&hasher.finalize()[..16])
}

mod hex {
    pub fn encode(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

fn validate_graph_nodes(graph: &TaskGraphSpec) -> Result<(), String> {
    if graph.workers == 0 {
        return Err("workers must be > 0".into());
    }
    if !graph.inter_worker_handoff_us.is_finite() || graph.inter_worker_handoff_us < 0.0 {
        return Err(format!(
            "invalid inter_worker_handoff_us={} (must be finite and >= 0)",
            graph.inter_worker_handoff_us
        ));
    }
    let n = graph.tasks.len();
    if n == 0 {
        return Err("task graph must contain at least 1 task".into());
    }
    for (i, t) in graph.tasks.iter().enumerate() {
        if t.id != i {
            return Err(format!(
                "task index mismatch at position {i}: got task.id={}",
                t.id
            ));
        }
        if !t.nominal_bytes.is_finite() || t.nominal_bytes < 0.0 {
            return Err(format!(
                "task {i} has invalid nominal_bytes={}",
                t.nominal_bytes
            ));
        }
        for &p in &t.parents {
            if p >= n {
                return Err(format!(
                    "task {i} references out-of-range parent {p} (n={n})"
                ));
            }
            if p == i {
                return Err(format!("task {i} has a self-dependency"));
            }
        }
    }
    Ok(())
}

/// Generate a canonical round-robin worker FIFO assignment across `0..n`.
pub fn round_robin_queues(n_tasks: usize, workers: usize) -> Result<Vec<Vec<usize>>, String> {
    if workers == 0 {
        return Err("workers must be > 0".into());
    }
    let mut queues = vec![Vec::new(); workers];
    for t in 0..n_tasks {
        queues[t % workers].push(t);
    }
    Ok(queues)
}

/// Validate complete 1-to-1 task coverage and check the union of DAG dependency edges and
/// intra-worker FIFO adjacency edges for deadlock cycles. When `bandwidth_gbps > 0`, also
/// computes MAGOS §4.2 SM idle-time estimates and attributes waits to blocking producers.
pub fn validate_task_schedule(
    graph: &TaskGraphSpec,
    queues: &[Vec<usize>],
    bandwidth_gbps: Option<f64>,
) -> ScheduleValidationReport {
    let q_hash = hash_queues(queues);
    if let Err(e) = validate_graph_nodes(graph) {
        return ScheduleValidationReport {
            valid: false,
            task_count: graph.tasks.len(),
            workers: graph.workers,
            queue_hash: q_hash,
            linear_order: Vec::new(),
            cycle_witness: None,
            error: Some(e),
            estimated_makespan_us: None,
            work_bound_us: None,
            dag_critical_path_us: None,
            estimated_idle_fraction: None,
            top_blocking_producers: Vec::new(),
        };
    }
    let n = graph.tasks.len();
    if queues.len() != graph.workers {
        return ScheduleValidationReport {
            valid: false,
            task_count: n,
            workers: graph.workers,
            queue_hash: q_hash,
            linear_order: Vec::new(),
            cycle_witness: None,
            error: Some(format!(
                "queue count {} does not match workers {}",
                queues.len(),
                graph.workers
            )),
            estimated_makespan_us: None,
            work_bound_us: None,
            dag_critical_path_us: None,
            estimated_idle_fraction: None,
            top_blocking_producers: Vec::new(),
        };
    }

    let mut seen = vec![false; n];
    let mut worker_of = vec![0usize; n];
    let mut fifo_pred: Vec<Option<(usize, usize, usize)>> = vec![None; n]; // (pred_task, worker, pred_pos)
    let mut fifo_succ: Vec<Option<usize>> = vec![None; n];
    let mut total_assigned = 0usize;

    for (w, q) in queues.iter().enumerate() {
        for (pos, &t) in q.iter().enumerate() {
            if t >= n {
                return ScheduleValidationReport {
                    valid: false,
                    task_count: n,
                    workers: graph.workers,
                    queue_hash: q_hash,
                    linear_order: Vec::new(),
                    cycle_witness: None,
                    error: Some(format!(
                        "worker {w} pos {pos} references out-of-range task {t} (n={n})"
                    )),
                    estimated_makespan_us: None,
                    work_bound_us: None,
                    dag_critical_path_us: None,
                    estimated_idle_fraction: None,
                    top_blocking_producers: Vec::new(),
                };
            }
            if seen[t] {
                return ScheduleValidationReport {
                    valid: false,
                    task_count: n,
                    workers: graph.workers,
                    queue_hash: q_hash,
                    linear_order: Vec::new(),
                    cycle_witness: None,
                    error: Some(format!("duplicate task {t} in worker {w} pos {pos}")),
                    estimated_makespan_us: None,
                    work_bound_us: None,
                    dag_critical_path_us: None,
                    estimated_idle_fraction: None,
                    top_blocking_producers: Vec::new(),
                };
            }
            seen[t] = true;
            worker_of[t] = w;
            total_assigned += 1;
            if pos > 0 {
                let prev = q[pos - 1];
                fifo_pred[t] = Some((prev, w, pos - 1));
                fifo_succ[prev] = Some(t);
            }
        }
    }

    if total_assigned != n {
        let missing = seen.iter().position(|&s| !s).unwrap_or(0);
        return ScheduleValidationReport {
            valid: false,
            task_count: n,
            workers: graph.workers,
            queue_hash: q_hash,
            linear_order: Vec::new(),
            cycle_witness: None,
            error: Some(format!(
                "incomplete schedule: assigned {total_assigned} of {n} tasks (first missing task {missing})"
            )),
            estimated_makespan_us: None,
            work_bound_us: None,
            dag_critical_path_us: None,
            estimated_idle_fraction: None,
            top_blocking_producers: Vec::new(),
        };
    }

    // Build deduplicated DAG adjacency and combined (DAG + FIFO) indegrees.
    let mut dag_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut uniq_parents: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];

    for t in &graph.tasks {
        let mut ps = t.parents.clone();
        ps.sort_unstable();
        ps.dedup();
        indeg[t.id] += ps.len();
        for &p in &ps {
            dag_children[p].push(t.id);
        }
        uniq_parents[t.id] = ps;
    }
    for t in 0..n {
        if let Some((prev, _, _)) = fifo_pred[t] {
            // Avoid double-counting if FIFO predecessor is already a direct DAG parent.
            if uniq_parents[t].binary_search(&prev).is_err() {
                indeg[t] += 1;
            }
        }
    }

    // Min-heap Kahn topological sort (ties broken by smallest task ID).
    let mut ready: BinaryHeap<std::cmp::Reverse<usize>> = BinaryHeap::new();
    for (t, &d) in indeg.iter().enumerate() {
        if d == 0 {
            ready.push(std::cmp::Reverse(t));
        }
    }

    let mut done = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while let Some(std::cmp::Reverse(u)) = ready.pop() {
        done[u] = true;
        order.push(u);
        for &ch in &dag_children[u] {
            indeg[ch] -= 1;
            if indeg[ch] == 0 {
                ready.push(std::cmp::Reverse(ch));
            }
        }
        if let Some(nxt) = fifo_succ[u] {
            if uniq_parents[nxt].binary_search(&u).is_err() {
                indeg[nxt] -= 1;
                if indeg[nxt] == 0 {
                    ready.push(std::cmp::Reverse(nxt));
                }
            }
        }
    }

    if order.len() != n {
        let witness = build_cycle_witness(n, &done, &fifo_pred, &uniq_parents);
        return ScheduleValidationReport {
            valid: false,
            task_count: n,
            workers: graph.workers,
            queue_hash: q_hash,
            linear_order: Vec::new(),
            cycle_witness: Some(witness.clone()),
            error: Some(witness),
            estimated_makespan_us: None,
            work_bound_us: None,
            dag_critical_path_us: None,
            estimated_idle_fraction: None,
            top_blocking_producers: Vec::new(),
        };
    }

    let mut est_makespan = None;
    let mut work_bound = None;
    let mut dag_cp = None;
    let mut est_idle = None;
    let mut top_blockers = Vec::new();

    if let Some(bw) = bandwidth_gbps.filter(|&b| b.is_finite() && b > 0.0) {
        // Equal share of device bandwidth per resident worker (MAGOS §4.2 Eq. 2-3):
        // bytes_per_us_device = bw * 1000.0; per_worker = bytes_per_us_device / W.
        let bytes_per_us = bw * 1000.0;
        let w_f = graph.workers as f64;
        let durations: Vec<f64> = graph
            .tasks
            .iter()
            .map(|t| (t.nominal_bytes * w_f) / bytes_per_us)
            .collect();
        let total_bytes: f64 = graph.tasks.iter().map(|t| t.nominal_bytes).sum();
        work_bound = Some(total_bytes / bytes_per_us);

        // Pure DAG critical path without FIFO constraints.
        let mut dag_finish = vec![0.0_f64; n];
        let mut max_dag = 0.0_f64;
        for &u in &order {
            let r_u = uniq_parents[u]
                .iter()
                .map(|&p| dag_finish[p])
                .fold(0.0_f64, f64::max);
            dag_finish[u] = r_u + durations[u];
            if dag_finish[u] > max_dag {
                max_dag = dag_finish[u];
            }
        }
        dag_cp = Some(max_dag);

        // Combined DAG + FIFO modeled finish times and producer-attributed wait d_v = max(0, r_v - q_v),
        // adding inter_worker_handoff_us on cross-SM edges (worker_of[p] != worker_of[v]).
        let mut finish = vec![0.0_f64; n];
        let mut task_wait = vec![0.0_f64; n];
        let mut wait_by_prod: BTreeMap<usize, (f64, usize)> = BTreeMap::new();

        for &v in &order {
            let q_v = fifo_pred[v].map(|(prev, _, _)| finish[prev]).unwrap_or(0.0);
            let mut r_v = 0.0_f64;
            let mut latest_prod: Option<usize> = None;
            for &p in &uniq_parents[v] {
                let edge_handoff = if worker_of[p] != worker_of[v] {
                    graph.inter_worker_handoff_us
                } else {
                    0.0
                };
                let ready_p = finish[p] + edge_handoff;
                if latest_prod.is_none() || ready_p > r_v {
                    r_v = ready_p;
                    latest_prod = Some(p);
                }
            }
            let start_v = q_v.max(r_v);
            let d_v = (r_v - q_v).max(0.0);
            task_wait[v] = d_v;
            finish[v] = start_v + durations[v];
            if d_v > 0.0 {
                if let Some(prod) = latest_prod {
                    let entry = wait_by_prod.entry(prod).or_insert((0.0, 0));
                    entry.0 += d_v;
                    entry.1 += 1;
                }
            }
        }

        let makespan = finish.iter().copied().fold(0.0_f64, f64::max);
        est_makespan = Some(makespan);
        if makespan > 0.0 {
            let mut sum_idle = 0.0_f64;
            for q in queues {
                let d_w: f64 = q.iter().map(|&v| task_wait[v]).sum();
                let last_fin = q.last().map(|&v| finish[v]).unwrap_or(0.0);
                let f_w = (makespan - last_fin).max(0.0);
                sum_idle += d_w + f_w;
            }
            est_idle = Some((sum_idle / (w_f * makespan)).clamp(0.0, 1.0));
        } else {
            est_idle = Some(0.0);
        }

        let mut blockers: Vec<IdleBlocker> = wait_by_prod
            .into_iter()
            .map(|(pid, (w_us, cnt))| IdleBlocker {
                producer_id: pid,
                opcode: graph.tasks[pid].opcode,
                layer: graph.tasks[pid].layer,
                cumulative_wait_us: w_us,
                waiter_count: cnt,
            })
            .collect();
        blockers.sort_by(|a, b| {
            b.cumulative_wait_us
                .partial_cmp(&a.cumulative_wait_us)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.producer_id.cmp(&b.producer_id))
        });
        blockers.truncate(8);
        top_blockers = blockers;
    }

    ScheduleValidationReport {
        valid: true,
        task_count: n,
        workers: graph.workers,
        queue_hash: q_hash,
        linear_order: order,
        cycle_witness: None,
        error: None,
        estimated_makespan_us: est_makespan,
        work_bound_us: work_bound,
        dag_critical_path_us: dag_cp,
        estimated_idle_fraction: est_idle,
        top_blocking_producers: top_blockers,
    }
}

fn build_cycle_witness(
    n: usize,
    done: &[bool],
    fifo_pred: &[Option<(usize, usize, usize)>],
    uniq_parents: &[Vec<usize>],
) -> String {
    let start = (0..n).find(|&i| !done[i]).unwrap_or(0);
    let mut visited_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes: Vec<usize> = Vec::new();
    let mut edges_into: Vec<String> = Vec::new();

    let mut cur = start;
    loop {
        if let Some(&pos) = visited_idx.get(&cur) {
            // Reconstruct forward cycle from pos..nodes.len() -> cur.
            // Note: walked backward along incoming edges: nodes[k] depends on nodes[k+1].
            // Reverse slice so arrows point predecessor -> successor!
            let cyc_nodes = &nodes[pos..];
            let cyc_edges = &edges_into[pos..]; // cyc_edges[m] describes incoming edge into cyc_nodes[m] from next backward hop
            let mut out = String::from("DAG + FIFO cycle: ");
            out.push_str(&cur.to_string());
            for idx in (0..cyc_nodes.len()).rev() {
                out.push_str(&cyc_edges[idx]);
                out.push_str(&cyc_nodes[idx].to_string());
            }
            return out;
        }
        visited_idx.insert(cur, nodes.len());
        nodes.push(cur);

        // Prefer unresolved FIFO predecessor, otherwise unresolved DAG parent (MAGOS _cycle_witness).
        if let Some((prev, w, prev_pos)) = fifo_pred[cur] {
            if !done[prev] {
                edges_into.push(format!(
                    " --FIFO worker {w}[{}->{}]--> ",
                    prev_pos,
                    prev_pos + 1
                ));
                cur = prev;
                continue;
            }
        }
        if let Some(&p) = uniq_parents[cur].iter().find(|&&p| !done[p]) {
            edges_into.push(" --DAG--> ".into());
            cur = p;
            continue;
        }
        return format!("DAG + FIFO cycle involving unresolved task {cur}");
    }
}

fn task_costs_for_table(
    graph: &TaskGraphSpec,
    table: &ScalarCostTable,
) -> Result<Vec<f64>, String> {
    let use_bytes = match table.base.as_str() {
        "bytes" | "" => true,
        "unit" => false,
        other => {
            return Err(format!(
                "unsupported cost base '{other}' (expected 'bytes' or 'unit')"
            ))
        }
    };
    let mut out = Vec::with_capacity(graph.tasks.len());
    for t in &graph.tasks {
        let mult = t
            .layer
            .and_then(|l| table.layers.get(&l))
            .and_then(|m| m.get(&t.opcode))
            .copied()
            .or_else(|| table.global.get(&t.opcode).copied())
            .unwrap_or(1.0);
        if !mult.is_finite() || mult <= 0.0 {
            return Err(format!(
                "cost multiplier for task {} must be finite and > 0, got {mult}",
                t.id
            ));
        }
        let c = if use_bytes {
            mult * t.nominal_bytes
        } else {
            mult
        };
        out.push(c);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct ReadyItem {
    rank_bits: f64,
    task_id: usize,
}

impl PartialEq for ReadyItem {
    fn eq(&self, other: &Self) -> bool {
        self.rank_bits.to_bits() == other.rank_bits.to_bits() && self.task_id == other.task_id
    }
}
impl Eq for ReadyItem {}

impl PartialOrd for ReadyItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ReadyItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max rank first; tie-break by SMALLEST task_id!
        self.rank_bits
            .partial_cmp(&other.rank_bits)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.task_id.cmp(&self.task_id))
    }
}

#[derive(Debug, Clone)]
struct WorkerLoad {
    load: f64,
    worker_id: usize,
}

impl PartialEq for WorkerLoad {
    fn eq(&self, other: &Self) -> bool {
        self.load.to_bits() == other.load.to_bits() && self.worker_id == other.worker_id
    }
}
impl Eq for WorkerLoad {}

impl PartialOrd for WorkerLoad {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for WorkerLoad {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min load first; tie-break by SMALLEST worker_id!
        other
            .load
            .partial_cmp(&self.load)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.worker_id.cmp(&self.worker_id))
    }
}

/// Generate worker queues using MAGOS two-heap HEFT upward critical-path rank (Eq. 4-5).
pub fn rank_plan(graph: &TaskGraphSpec, costs: &[f64]) -> Result<Vec<Vec<usize>>, String> {
    validate_graph_nodes(graph)?;
    let n = graph.tasks.len();
    if costs.len() != n {
        return Err(format!("costs length {} != task count {n}", costs.len()));
    }

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for t in &graph.tasks {
        let mut ps = t.parents.clone();
        ps.sort_unstable();
        ps.dedup();
        indeg[t.id] = ps.len();
        for &p in &ps {
            children[p].push(t.id);
        }
    }

    // Topological order for reverse critical-path DP.
    let mut q: BinaryHeap<std::cmp::Reverse<usize>> = BinaryHeap::new();
    let mut deg_tmp = indeg.clone();
    for (i, &d) in deg_tmp.iter().enumerate() {
        if d == 0 {
            q.push(std::cmp::Reverse(i));
        }
    }
    let mut topo = Vec::with_capacity(n);
    while let Some(std::cmp::Reverse(u)) = q.pop() {
        topo.push(u);
        for &ch in &children[u] {
            deg_tmp[ch] -= 1;
            if deg_tmp[ch] == 0 {
                q.push(std::cmp::Reverse(ch));
            }
        }
    }
    if topo.len() != n {
        return Err("task graph itself contains a DAG cycle".into());
    }

    // BL(v) = c(v) + max_{u in children(v)} BL(u).
    let mut bl = vec![0.0_f64; n];
    for &v in topo.iter().rev() {
        let max_child = children[v].iter().map(|&u| bl[u]).fold(0.0_f64, f64::max);
        bl[v] = costs[v] + max_child;
    }

    let mut ready: BinaryHeap<ReadyItem> = BinaryHeap::new();
    for (i, &d) in indeg.iter().enumerate() {
        if d == 0 {
            ready.push(ReadyItem {
                rank_bits: bl[i],
                task_id: i,
            });
        }
    }
    let mut load_heap: BinaryHeap<WorkerLoad> = (0..graph.workers)
        .map(|w| WorkerLoad {
            load: 0.0,
            worker_id: w,
        })
        .collect();
    let mut queues = vec![Vec::new(); graph.workers];

    while let Some(item) = ready.pop() {
        let wl = load_heap
            .pop()
            .ok_or_else(|| "empty worker heap".to_string())?;
        queues[wl.worker_id].push(item.task_id);
        load_heap.push(WorkerLoad {
            load: wl.load + costs[item.task_id],
            worker_id: wl.worker_id,
        });
        for &ch in &children[item.task_id] {
            indeg[ch] -= 1;
            if indeg[ch] == 0 {
                ready.push(ReadyItem {
                    rank_bits: bl[ch],
                    task_id: ch,
                });
            }
        }
    }
    Ok(queues)
}

/// Rebase an absolute ("unit") or byte-relative cost table across a task-graph split/fusion edit
/// by scaling per-opcode and per-(layer, opcode) costs by nominal mean GMEM byte ratios (MAGOS §4.4).
pub fn rebase_task_costs(
    old_graph: &TaskGraphSpec,
    old_table: &ScalarCostTable,
    new_graph: &TaskGraphSpec,
) -> Result<ScalarCostTable, String> {
    validate_graph_nodes(old_graph)?;
    validate_graph_nodes(new_graph)?;
    if old_table.base == "bytes" || old_table.base.is_empty() {
        // Per-byte multipliers transfer directly to recomputed nominal bytes on new_graph.
        return Ok(ScalarCostTable {
            base: "bytes".into(),
            global: old_table.global.clone(),
            layers: old_table.layers.clone(),
        });
    }
    if old_table.base != "unit" {
        return Err(format!("unsupported cost base '{}'", old_table.base));
    }

    let mean_by_op = |g: &TaskGraphSpec| -> BTreeMap<u32, f64> {
        let mut sums: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
        for t in &g.tasks {
            let e = sums.entry(t.opcode).or_insert((0.0, 0));
            e.0 += t.nominal_bytes;
            e.1 += 1;
        }
        sums.into_iter()
            .map(|(k, (s, c))| (k, if c > 0 { s / (c as f64) } else { 0.0 }))
            .collect()
    };
    let mean_by_layer_op = |g: &TaskGraphSpec| -> BTreeMap<(u32, u32), f64> {
        let mut sums: BTreeMap<(u32, u32), (f64, usize)> = BTreeMap::new();
        for t in &g.tasks {
            if let Some(l) = t.layer {
                let e = sums.entry((l, t.opcode)).or_insert((0.0, 0));
                e.0 += t.nominal_bytes;
                e.1 += 1;
            }
        }
        sums.into_iter()
            .map(|(k, (s, c))| (k, if c > 0 { s / (c as f64) } else { 0.0 }))
            .collect()
    };

    let old_op_bytes = mean_by_op(old_graph);
    let new_op_bytes = mean_by_op(new_graph);
    let old_lop_bytes = mean_by_layer_op(old_graph);
    let new_lop_bytes = mean_by_layer_op(new_graph);

    let mut new_global = BTreeMap::new();
    for (&op, &c_old) in &old_table.global {
        let b_old = old_op_bytes.get(&op).copied().unwrap_or(0.0);
        let b_new = new_op_bytes.get(&op).copied().unwrap_or(0.0);
        let c_new = if b_old > 0.0 && b_new > 0.0 {
            c_old * (b_new / b_old)
        } else {
            c_old
        };
        new_global.insert(op, c_new);
    }

    let mut new_layers: BTreeMap<u32, BTreeMap<u32, f64>> = BTreeMap::new();
    for (&layer, ops) in &old_table.layers {
        for (&op, &c_old) in ops {
            let b_old = old_lop_bytes.get(&(layer, op)).copied().unwrap_or(0.0);
            let b_new = new_lop_bytes.get(&(layer, op)).copied().unwrap_or(0.0);
            let c_new = if b_old > 0.0 && b_new > 0.0 {
                c_old * (b_new / b_old)
            } else {
                new_global.get(&op).copied().unwrap_or(1.0)
            };
            new_layers.entry(layer).or_default().insert(op, c_new);
        }
    }

    Ok(ScalarCostTable {
        base: "unit".into(),
        global: new_global,
        layers: new_layers,
    })
}

fn expand_cost_grid(spec: &CostTableSpec) -> Result<Vec<ScalarCostTable>, String> {
    #[derive(Clone)]
    enum AxisKey {
        Global(u32),
        Layer(u32, u32),
    }
    let mut axes: Vec<(AxisKey, Vec<f64>)> = Vec::new();
    for (&op, vals) in &spec.global {
        if vals.is_empty() {
            return Err(format!(
                "global cost list for opcode {op} must not be empty"
            ));
        }
        for &v in vals {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!(
                    "cost multiplier for opcode {op} must be finite and > 0"
                ));
            }
        }
        axes.push((AxisKey::Global(op), vals.clone()));
    }
    for (&layer, ops) in &spec.layers {
        for (&op, vals) in ops {
            if vals.is_empty() {
                return Err(format!(
                    "layer {layer} opcode {op} cost list must not be empty"
                ));
            }
            for &v in vals {
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!(
                        "cost multiplier for layer {layer} opcode {op} must be finite and > 0"
                    ));
                }
            }
            axes.push((AxisKey::Layer(layer, op), vals.clone()));
        }
    }

    let mut total = 1usize;
    for (_, vals) in &axes {
        total = total
            .checked_mul(vals.len())
            .filter(|&c| c <= MAX_GRID_COMBINATIONS)
            .ok_or_else(|| {
                format!("cost grid exceeds maximum {MAX_GRID_COMBINATIONS} combinations")
            })?;
    }

    let mut tables = vec![ScalarCostTable {
        base: if spec.base.is_empty() {
            "bytes".into()
        } else {
            spec.base.clone()
        },
        global: BTreeMap::new(),
        layers: BTreeMap::new(),
    }];

    for (key, vals) in axes {
        let mut next = Vec::with_capacity(tables.len() * vals.len());
        for tbl in &tables {
            for &v in &vals {
                let mut cloned = tbl.clone();
                match key {
                    AxisKey::Global(op) => {
                        cloned.global.insert(op, v);
                    }
                    AxisKey::Layer(l, op) => {
                        cloned.layers.entry(l).or_default().insert(op, v);
                    }
                }
                next.push(cloned);
            }
        }
        tables = next;
    }
    Ok(tables)
}

/// Search a discrete cost grid on a fixed compiled binary's task graph, deduplicating identical
/// 2-D worker FIFO sequences so equivalent cost settings never re-run on the GPU.
pub fn plan_schedule_grid(
    graph: &TaskGraphSpec,
    initial_queues: Option<&[Vec<usize>]>,
    cost_spec: &CostTableSpec,
    bandwidth_gbps: Option<f64>,
) -> Result<ScheduleGridReport, String> {
    validate_graph_nodes(graph)?;
    let tables = expand_cost_grid(cost_spec)?;
    let mut seen_hashes: BTreeMap<String, usize> = BTreeMap::new();
    let mut candidates = Vec::new();

    let mut best_hash = String::new();
    let mut best_queues: Vec<Vec<usize>> = Vec::new();
    let mut best_makespan: Option<f64> = None;
    let mut best_idle: Option<f64> = None;

    let mut consider = |trial_idx: usize,
                        tbl: ScalarCostTable,
                        qs: Vec<Vec<usize>>,
                        seen: &mut BTreeMap<String, usize>,
                        cands: &mut Vec<PlannedScheduleCandidate>|
     -> Result<(), String> {
        let q_hash = hash_queues(&qs);
        if let Some(&orig_idx) = seen.get(&q_hash) {
            cands.push(PlannedScheduleCandidate {
                trial_index: trial_idx,
                queue_hash: q_hash,
                is_duplicate: true,
                duplicate_of_trial: Some(orig_idx),
                cost_table: tbl,
                queues: Vec::new(),
                estimated_makespan_us: None,
                estimated_idle_fraction: None,
            });
            return Ok(());
        }
        let val = validate_task_schedule(graph, &qs, bandwidth_gbps);
        if !val.valid {
            return Err(val
                .error
                .unwrap_or_else(|| "generated schedule failed validation".into()));
        }
        seen.insert(q_hash.clone(), trial_idx);
        let better = match (val.estimated_makespan_us, best_makespan) {
            (_, None) if best_queues.is_empty() => true,
            (Some(m), Some(bm)) => m < bm - 1e-12,
            _ => false,
        };
        if better {
            best_hash = q_hash.clone();
            best_queues = qs.clone();
            best_makespan = val.estimated_makespan_us;
            best_idle = val.estimated_idle_fraction;
        }
        cands.push(PlannedScheduleCandidate {
            trial_index: trial_idx,
            queue_hash: q_hash,
            is_duplicate: false,
            duplicate_of_trial: None,
            cost_table: tbl,
            queues: qs,
            estimated_makespan_us: val.estimated_makespan_us,
            estimated_idle_fraction: val.estimated_idle_fraction,
        });
        Ok(())
    };

    let mut trial_cursor = 0usize;
    if let Some(init_q) = initial_queues {
        consider(
            trial_cursor,
            ScalarCostTable {
                base: "initial".into(),
                ..Default::default()
            },
            init_q.to_vec(),
            &mut seen_hashes,
            &mut candidates,
        )?;
        trial_cursor += 1;
    }

    for tbl in tables {
        let costs = task_costs_for_table(graph, &tbl)?;
        let qs = rank_plan(graph, &costs)?;
        consider(trial_cursor, tbl, qs, &mut seen_hashes, &mut candidates)?;
        trial_cursor += 1;
    }

    let unique_plans = seen_hashes.len();
    let total_trials = candidates.len();
    Ok(ScheduleGridReport {
        total_trials,
        unique_plans,
        duplicates_skipped: total_trials.saturating_sub(unique_plans),
        best_queue_hash: best_hash,
        best_queues,
        best_estimated_makespan_us: best_makespan,
        best_estimated_idle_fraction: best_idle,
        candidates,
    })
}

pub fn selftest_megakernel() -> bool {
    // 1. Cross-worker deadlock detection: DAG 0 -> 2 and 1 -> 3, but Worker 0 runs [2, 1] and Worker 1 runs [3, 0].
    let deadlock_graph = TaskGraphSpec {
        workers: 2,
        inter_worker_handoff_us: 0.0,
        tasks: vec![
            TaskNode {
                id: 0,
                opcode: 1,
                layer: Some(0),
                nominal_bytes: 1024.0,
                parents: vec![],
            },
            TaskNode {
                id: 1,
                opcode: 1,
                layer: Some(0),
                nominal_bytes: 1024.0,
                parents: vec![],
            },
            TaskNode {
                id: 2,
                opcode: 2,
                layer: Some(0),
                nominal_bytes: 1024.0,
                parents: vec![0],
            },
            TaskNode {
                id: 3,
                opcode: 2,
                layer: Some(0),
                nominal_bytes: 1024.0,
                parents: vec![1],
            },
        ],
    };
    let bad_queues = vec![vec![2, 1], vec![3, 0]];
    let bad_rep = validate_task_schedule(&deadlock_graph, &bad_queues, Some(1000.0));
    if bad_rep.valid {
        return false;
    }
    let wit = match bad_rep.cycle_witness {
        Some(ref w) => w,
        None => return false,
    };
    if !wit.contains("DAG + FIFO cycle")
        || !wit.contains("--FIFO worker")
        || !wit.contains("--DAG-->")
    {
        return false;
    }

    // 2. Layered DAG RR equivalence under uniform unit cost 1.0 (MAGOS schedule.md theorem 1).
    let rr = match round_robin_queues(4, 2) {
        Ok(q) => q,
        Err(_) => return false,
    };
    let unit_plan = match rank_plan(&deadlock_graph, &[1.0, 1.0, 1.0, 1.0]) {
        Ok(q) => q,
        Err(_) => return false,
    };
    if rr != unit_plan {
        return false;
    }

    // 3. Cost-grid deduplication: uniform scalar scaling (1.0 vs 2.0 across both opcodes)
    // yields identical queues -> 1 unique plan across initial RR + 4 grid trials.
    let spec = CostTableSpec {
        base: "unit".into(),
        global: {
            let mut m = BTreeMap::new();
            m.insert(1, vec![1.0, 2.0]);
            m.insert(2, vec![1.0, 2.0]);
            m
        },
        layers: BTreeMap::new(),
    };
    let grid_rep = match plan_schedule_grid(&deadlock_graph, Some(&rr), &spec, Some(1000.0)) {
        Ok(r) => r,
        Err(_) => return false,
    };
    if grid_rep.total_trials != 5
        || grid_rep.unique_plans != 1
        || grid_rep.duplicates_skipped != 4
        || grid_rep.best_queues != rr
    {
        return false;
    }
    let has_unit_scale = grid_rep.candidates.iter().any(|c| {
        c.is_duplicate
            && c.duplicate_of_trial == Some(0)
            && c.cost_table.global.get(&1) == Some(&1.0)
            && c.cost_table.global.get(&2) == Some(&1.0)
    });
    let has_double_scale = grid_rep.candidates.iter().any(|c| {
        c.is_duplicate
            && c.duplicate_of_trial == Some(0)
            && c.cost_table.global.get(&1) == Some(&2.0)
            && c.cost_table.global.get(&2) == Some(&2.0)
    });
    if !has_unit_scale || !has_double_scale {
        return false;
    }

    // 4. Cost rebasing across 2x task split halves unit cost proportionally.
    let split_graph = TaskGraphSpec {
        workers: 2,
        inter_worker_handoff_us: 0.0,
        tasks: vec![
            TaskNode {
                id: 0,
                opcode: 1,
                layer: Some(0),
                nominal_bytes: 512.0,
                parents: vec![],
            },
            TaskNode {
                id: 1,
                opcode: 1,
                layer: Some(0),
                nominal_bytes: 512.0,
                parents: vec![],
            },
        ],
    };
    let mut old_tbl = ScalarCostTable {
        base: "unit".into(),
        global: BTreeMap::new(),
        layers: BTreeMap::new(),
    };
    old_tbl.global.insert(1, 4.0);
    let rebased = match rebase_task_costs(&deadlock_graph, &old_tbl, &split_graph) {
        Ok(r) => r,
        Err(_) => return false,
    };
    let c1 = rebased.global.get(&1).copied().unwrap_or(0.0);
    if (c1 - 2.0).abs() >= 1e-9 {
        return false;
    }

    // 5. Cross-worker L2 handoff penalty applies strictly when worker[parent] != worker[child].
    let handoff_graph = TaskGraphSpec {
        workers: 2,
        inter_worker_handoff_us: 1.05,
        tasks: vec![
            TaskNode {
                id: 0,
                opcode: 1,
                layer: Some(0),
                nominal_bytes: 1_000_000.0,
                parents: vec![],
            },
            TaskNode {
                id: 1,
                opcode: 2,
                layer: Some(0),
                nominal_bytes: 1_000_000.0,
                parents: vec![0],
            },
        ],
    };
    let cross_rep = validate_task_schedule(&handoff_graph, &[vec![0], vec![1]], Some(1000.0));
    let same_rep = validate_task_schedule(&handoff_graph, &[vec![0, 1], vec![]], Some(1000.0));
    match (
        cross_rep.estimated_makespan_us,
        same_rep.estimated_makespan_us,
    ) {
        (Some(mc), Some(ms)) => ((mc - ms) - 1.05).abs() < 1e-9,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selftest_megakernel_passes() {
        assert!(selftest_megakernel());
    }

    #[test]
    fn hoist_critical_producer_reduces_modeled_makespan_and_idle() {
        // Producer 1 feeds both consumers 2 and 3, while unrelated long task 0 has no dependents.
        // Putting [0, 1] on worker 0 delays producer 1 behind task 0, stalling worker 1 on consumer 2.
        let graph = TaskGraphSpec {
            workers: 2,
            inter_worker_handoff_us: 0.0,
            tasks: vec![
                TaskNode {
                    id: 0,
                    opcode: 10,
                    layer: Some(0),
                    nominal_bytes: 8_000_000.0,
                    parents: vec![],
                },
                TaskNode {
                    id: 1,
                    opcode: 20,
                    layer: Some(0),
                    nominal_bytes: 2_000_000.0,
                    parents: vec![],
                },
                TaskNode {
                    id: 2,
                    opcode: 30,
                    layer: Some(0),
                    nominal_bytes: 4_000_000.0,
                    parents: vec![1],
                },
                TaskNode {
                    id: 3,
                    opcode: 30,
                    layer: Some(0),
                    nominal_bytes: 4_000_000.0,
                    parents: vec![1],
                },
            ],
        };
        let stalled_queues = vec![vec![0, 1], vec![2, 3]];
        let stalled = validate_task_schedule(&graph, &stalled_queues, Some(1000.0));
        assert!(stalled.valid);
        assert_eq!(stalled.top_blocking_producers[0].producer_id, 1);

        let mut global = BTreeMap::new();
        global.insert(20, vec![0.5, 1.0, 4.0]); // boosting producer 1 hoists it to the front
        let grid = plan_schedule_grid(
            &graph,
            Some(&stalled_queues),
            &CostTableSpec {
                base: "bytes".into(),
                global,
                layers: BTreeMap::new(),
            },
            Some(1000.0),
        )
        .unwrap();
        assert!(grid.best_estimated_makespan_us.unwrap() < stalled.estimated_makespan_us.unwrap());
        assert!(
            grid.best_estimated_idle_fraction.unwrap() < stalled.estimated_idle_fraction.unwrap()
        );
    }

    #[test]
    fn inter_worker_handoff_penalizes_cross_sm_edges_and_defaults_to_zero_in_serde() {
        let parsed: TaskGraphSpec = serde_json::from_str(
            r#"{"workers":2,"tasks":[{"id":0,"nominal_bytes":500000},{"id":1,"nominal_bytes":500000,"parents":[0]}]}"#,
        )
        .unwrap();
        assert_eq!(parsed.inter_worker_handoff_us, 0.0);

        let mut b200_graph = parsed.clone();
        b200_graph.inter_worker_handoff_us = 1.05; // B200 MPK median L2 notification (~1,056 ns)
        let cross = validate_task_schedule(&b200_graph, &[vec![0], vec![1]], Some(1000.0));
        let colocated = validate_task_schedule(&b200_graph, &[vec![0, 1], vec![]], Some(1000.0));
        assert!(cross.valid && colocated.valid);
        assert!((colocated.estimated_makespan_us.unwrap() - 2.0).abs() < 1e-9);
        assert!((cross.estimated_makespan_us.unwrap() - 3.05).abs() < 1e-9);
        assert_eq!(cross.top_blocking_producers[0].producer_id, 0);
        assert!((cross.top_blocking_producers[0].cumulative_wait_us - 2.05).abs() < 1e-9);
    }
}
