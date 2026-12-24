-- Unified SQLite coordination & search store for kernel-agent-rsi (SCHEMA_VERSION = 1).
-- Distilled from TPU Agent Suite framework/hc/schema.sql (STRICT + FK + WAL),
-- MaxKernel search_graph.json, FunSearch islands/clusters, Vizier FireflyPool,
-- and Harness2 experience library (FTS5 + bm25).

CREATE TABLE IF NOT EXISTS protocols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    workload_kind TEXT NOT NULL,
    primary_metric TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('minimize', 'maximize')),
    min_replicates INTEGER NOT NULL CHECK (min_replicates >= 1),
    min_win_pct REAL NOT NULL,
    max_cell_regression_pct REAL,
    noise_floor_pct REAL NOT NULL,
    max_rounds INTEGER,
    max_barren_rounds INTEGER,
    target_improvement_pct REAL,
    exec_config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS protocol_cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    protocol_id INTEGER NOT NULL REFERENCES protocols(id) ON DELETE CASCADE,
    cell_index INTEGER NOT NULL,
    label TEXT NOT NULL,
    weight REAL NOT NULL CHECK (weight > 0.0),
    shape_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE (protocol_id, cell_index)
) STRICT;

CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    protocol_id INTEGER REFERENCES protocols(id),
    champion_node_id TEXT,
    state TEXT NOT NULL CHECK (state IN ('active', 'blocked', 'closed')),
    close_reason TEXT,
    barren_rounds INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    closed_at TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL CHECK (round_number >= 1),
    champion_node_id TEXT,
    state TEXT NOT NULL CHECK (state IN ('open', 'closed')),
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    closed_at TEXT,
    UNIQUE (campaign_id, round_number)
) STRICT;

CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    round_id INTEGER REFERENCES rounds(id) ON DELETE SET NULL,
    family TEXT NOT NULL,
    target_scope TEXT NOT NULL DEFAULT '',
    claim TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('open', 'supported', 'refuted', 'archived')),
    refutation_reason TEXT,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    round_id INTEGER REFERENCES rounds(id) ON DELETE SET NULL,
    hypothesis_id INTEGER REFERENCES hypotheses(id) ON DELETE SET NULL,
    parent_id TEXT,
    patch_sha TEXT NOT NULL DEFAULT '',
    artifact_dir TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    subject_id TEXT NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    protocol_id INTEGER REFERENCES protocols(id),
    is_e2e INTEGER NOT NULL DEFAULT 0 CHECK (is_e2e IN (0, 1)),
    trial_id TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifact_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    is_e2e INTEGER NOT NULL DEFAULT 0 CHECK (is_e2e IN (0, 1)),
    subject_measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    reference_measurement_id INTEGER NOT NULL REFERENCES measurements(id) ON DELETE CASCADE,
    verdict TEXT NOT NULL,
    weighted_delta_pct REAL,
    worst_cell_delta_pct REAL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('claim', 'stop')),
    target_id TEXT NOT NULL,
    reviewer TEXT NOT NULL DEFAULT 'critical-review',
    verdict TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    findings_json TEXT NOT NULL DEFAULT '[]',
    continuations_json TEXT NOT NULL DEFAULT '[]',
    report_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS sealed_manifests (
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    PRIMARY KEY (campaign_id, rel_path)
) STRICT;

CREATE TABLE IF NOT EXISTS search_nodes (
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    parent_id TEXT NOT NULL DEFAULT '',
    island_id INTEGER NOT NULL DEFAULT 0,
    cluster_sig TEXT NOT NULL DEFAULT '',
    family TEXT NOT NULL DEFAULT '',
    strategy TEXT NOT NULL DEFAULT '',
    dna_json TEXT NOT NULL DEFAULT '{}',
    code_hash TEXT NOT NULL DEFAULT '',
    code_len INTEGER NOT NULL DEFAULT 0,
    depth INTEGER NOT NULL DEFAULT 0,
    speedup_pct REAL NOT NULL DEFAULT 0.0,
    valid INTEGER NOT NULL DEFAULT 0 CHECK (valid IN (0, 1)),
    regressed INTEGER NOT NULL DEFAULT 0 CHECK (regressed IN (0, 1)),
    visits INTEGER NOT NULL DEFAULT 1,
    total_value REAL NOT NULL DEFAULT 0.0,
    case_speedups_json TEXT NOT NULL DEFAULT '{}',
    phase_timing_json TEXT NOT NULL DEFAULT '{}',
    seq INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (campaign_id, node_id)
) STRICT;

CREATE TABLE IF NOT EXISTS firefly_pool (
    study_id TEXT NOT NULL,
    fly_id INTEGER NOT NULL,
    perturbation REAL NOT NULL,
    generation INTEGER NOT NULL,
    objective REAL NOT NULL,
    feasible INTEGER NOT NULL CHECK (feasible IN (0, 1)),
    dna_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (study_id, fly_id)
) STRICT;

CREATE TABLE IF NOT EXISTS harness_versions (
    id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL DEFAULT '',
    surface_hash TEXT NOT NULL,
    diff_json TEXT NOT NULL DEFAULT '{}',
    adopted INTEGER NOT NULL DEFAULT 0 CHECK (adopted IN (0, 1)),
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS experience_entries (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL DEFAULT '',
    harness_version_id TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    why TEXT NOT NULL DEFAULT '',
    edits_json TEXT NOT NULL DEFAULT '[]',
    trajectory_ids_json TEXT NOT NULL DEFAULT '[]',
    tags TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE VIRTUAL TABLE IF NOT EXISTS experience_fts USING fts5(
    entry_id UNINDEXED,
    title,
    summary,
    why,
    tags
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    campaign_id TEXT NOT NULL DEFAULT '',
    workspace_json TEXT NOT NULL DEFAULT '{}',
    model_json TEXT NOT NULL DEFAULT '{}',
    gateway_name TEXT NOT NULL DEFAULT '',
    from_node_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL CHECK (state IN ('suspended', 'resuming', 'running', 'suspending', 'crashed', 'completed')),
    checkpoint_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_rounds_campaign ON rounds(campaign_id);
CREATE INDEX IF NOT EXISTS idx_hypotheses_campaign ON hypotheses(campaign_id);
CREATE INDEX IF NOT EXISTS idx_candidates_campaign ON candidates(campaign_id);
CREATE INDEX IF NOT EXISTS idx_measurements_subject ON measurements(subject_id);
CREATE INDEX IF NOT EXISTS idx_decisions_subject ON decisions(subject_measurement_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_decisions_unique_pair
    ON decisions(is_e2e, subject_measurement_id, reference_measurement_id);
CREATE INDEX IF NOT EXISTS idx_reviews_campaign ON reviews(campaign_id);
CREATE INDEX IF NOT EXISTS idx_search_nodes_island ON search_nodes(campaign_id, island_id, cluster_sig);
CREATE INDEX IF NOT EXISTS idx_search_nodes_parent ON search_nodes(campaign_id, parent_id);
CREATE INDEX IF NOT EXISTS idx_tasks_session ON tasks(session_id);

-- SCHEMA_VERSION = 2 additions (AccelOpt slow-fast pairs, KOPE experience graph edges, ACE delta playbook).
CREATE TABLE IF NOT EXISTS slow_fast_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL,
    bottleneck_tag TEXT NOT NULL,
    arch_tag TEXT NOT NULL DEFAULT '',
    before_slice TEXT NOT NULL,
    after_slice TEXT NOT NULL,
    diff_hunk TEXT NOT NULL DEFAULT '',
    sol_delta REAL NOT NULL DEFAULT 0.0,
    speedup_pct REAL NOT NULL DEFAULT 0.0,
    verified INTEGER NOT NULL DEFAULT 1 CHECK (verified IN (0, 1)),
    wave_width INTEGER NOT NULL DEFAULT 0,
    lib_eff_pct REAL NOT NULL DEFAULT 0.0,
    roofline_rho REAL NOT NULL DEFAULT 0.0,
    monotone_all_shapes INTEGER NOT NULL DEFAULT 1 CHECK (monotone_all_shapes IN (0, 1)),
    q1_feasibility REAL NOT NULL DEFAULT 0.5,
    q2_latency_gain REAL NOT NULL DEFAULT 0.5,
    consecutive_fails INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS experience_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL,
    bottleneck_tag TEXT NOT NULL,
    strategy TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('gain', 'neutral', 'loss', 'fail')),
    fail_class TEXT NOT NULL DEFAULT '',
    sol_delta REAL NOT NULL DEFAULT 0.0,
    evidence_node_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS playbook_bullets (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL DEFAULT 'global',
    section TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    helpful_count INTEGER NOT NULL DEFAULT 0,
    harmful_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    updated_at TEXT NOT NULL,
    UNIQUE (scope, section, content_hash)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_slow_fast_lookup ON slow_fast_pairs(bottleneck_tag, arch_tag, verified, sol_delta);
CREATE INDEX IF NOT EXISTS idx_exp_edges_lookup ON experience_edges(bottleneck_tag, outcome);
CREATE INDEX IF NOT EXISTS idx_playbook_scope ON playbook_bullets(scope, active, helpful_count, harmful_count);

-- SCHEMA_VERSION = 3 additions: unified Data RSI tables, probe_events, and scheduler_jobs.
CREATE TABLE IF NOT EXISTS datarsi_trajectories (
    episode_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    chain_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL DEFAULT 0,
    parent_id TEXT NOT NULL DEFAULT '',
    family TEXT NOT NULL DEFAULT '',
    bottleneck_tag TEXT NOT NULL DEFAULT '',
    arch_tag TEXT NOT NULL DEFAULT '',
    oracle_version TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    original_verdict TEXT NOT NULL,
    regraded INTEGER NOT NULL DEFAULT 0 CHECK (regraded IN (0, 1)),
    sol_score REAL NOT NULL DEFAULT 0.0,
    sol_delta REAL NOT NULL DEFAULT 0.0,
    speedup_pct REAL NOT NULL DEFAULT 0.0,
    discounted_sol_return REAL NOT NULL DEFAULT 0.0,
    compile_recovered INTEGER NOT NULL DEFAULT 0 CHECK (compile_recovered IN (0, 1)),
    is_anti_hack_negative INTEGER NOT NULL DEFAULT 0 CHECK (is_anti_hack_negative IN (0, 1)),
    template_hash TEXT NOT NULL DEFAULT '',
    difficulty_bucket TEXT NOT NULL DEFAULT 'medium',
    fail_class TEXT NOT NULL DEFAULT '',
    cases_json TEXT NOT NULL DEFAULT '[]',
    before_slice TEXT NOT NULL DEFAULT '',
    after_slice TEXT NOT NULL DEFAULT '',
    diff_hunk TEXT NOT NULL DEFAULT '',
    trace_excerpt TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS datarsi_dataset_manifests (
    dataset_id TEXT PRIMARY KEY,
    arm TEXT NOT NULL CHECK (arm IN ('A_raw', 'B_regraded', 'C_resampled', 'D_rewritten')),
    oracle_version TEXT NOT NULL DEFAULT '',
    parent_dataset_id TEXT NOT NULL DEFAULT '',
    out_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    total_input INTEGER NOT NULL DEFAULT 0,
    exported_count INTEGER NOT NULL DEFAULT 0,
    dedup_dropped INTEGER NOT NULL DEFAULT 0,
    zero_var_dropped INTEGER NOT NULL DEFAULT 0,
    regrade_flipped INTEGER NOT NULL DEFAULT 0,
    anti_hack_count INTEGER NOT NULL DEFAULT 0,
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS datarsi_failure_clusters (
    cluster_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    fail_class TEXT NOT NULL,
    signature TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    episode_ids_json TEXT NOT NULL DEFAULT '[]',
    sample_traces_json TEXT NOT NULL DEFAULT '[]',
    sample_diffs_json TEXT NOT NULL DEFAULT '[]',
    escalated INTEGER NOT NULL DEFAULT 0 CHECK (escalated IN (0, 1)),
    updated_at TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_datarsi_traj_campaign_chain
    ON datarsi_trajectories(campaign_id, chain_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_datarsi_traj_campaign_verdict
    ON datarsi_trajectories(campaign_id, verdict);
CREATE INDEX IF NOT EXISTS idx_datarsi_traj_campaign_tpl
    ON datarsi_trajectories(campaign_id, template_hash);
CREATE INDEX IF NOT EXISTS idx_datarsi_clusters_campaign
    ON datarsi_failure_clusters(campaign_id, escalated, count DESC);

CREATE TABLE IF NOT EXISTS probe_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    probe_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pass', 'warn', 'fail', 'error')),
    coverage TEXT NOT NULL DEFAULT 'complete' CHECK (coverage IN ('complete', 'partial')),
    metrics_json TEXT NOT NULL DEFAULT '{}',
    reasons_json TEXT NOT NULL DEFAULT '[]',
    artifact_ref TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS scheduler_jobs (
    job_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL CHECK (kind IN ('gpu', 'llm', 'profile')),
    slot TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL CHECK (state IN ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELED')),
    preflight_status TEXT NOT NULL DEFAULT '',
    error_text TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_probe_events_lookup ON probe_events(probe_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_probe_events_kind ON probe_events(kind, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scheduler_jobs_state ON scheduler_jobs(state, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_scheduler_jobs_campaign ON scheduler_jobs(campaign_id, updated_at DESC);

-- SCHEMA_VERSION = 7 additions: exploration quota exemption metadata (zero_gpu_t0, quota_exempt) on campaign_submissions.
CREATE TABLE IF NOT EXISTS campaign_contracts (
    campaign_id TEXT PRIMARY KEY REFERENCES campaigns(id) ON DELETE CASCADE,
    config_json TEXT NOT NULL DEFAULT '{}',
    baseline_sha256 TEXT NOT NULL,
    max_submissions INTEGER CHECK (max_submissions >= 0),
    max_gpu_ms INTEGER CHECK (max_gpu_ms >= 0),
    max_wall_ms INTEGER CHECK (max_wall_ms >= 0),
    started_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS campaign_submissions (
    id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL REFERENCES campaign_contracts(campaign_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    dedup_key TEXT NOT NULL,
    attempt INTEGER NOT NULL CHECK (attempt >= 1),
    purpose TEXT NOT NULL CHECK (purpose IN ('quick', 'score', 'ablate', 'confirm')),
    parent_id TEXT NOT NULL DEFAULT '',
    parent_sha256 TEXT NOT NULL DEFAULT '',
    source_sha256 TEXT NOT NULL,
    source_ext TEXT NOT NULL DEFAULT '',
    family TEXT NOT NULL DEFAULT '',
    hypothesis TEXT NOT NULL DEFAULT '',
    cases_json TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL CHECK (state IN ('queued', 'running', 'done', 'infra', 'void')),
    worker_job TEXT NOT NULL DEFAULT '',
    retryable INTEGER NOT NULL DEFAULT 0 CHECK (retryable IN (0, 1)),
    zero_gpu_t0 INTEGER NOT NULL DEFAULT 0 CHECK (zero_gpu_t0 IN (0, 1)),
    quota_exempt INTEGER NOT NULL DEFAULT 0 CHECK (quota_exempt IN (0, 1)),
    gpu_ms INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL DEFAULT '{}',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    UNIQUE (campaign_id, seq),
    UNIQUE (campaign_id, dedup_key, attempt)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_campaign_submissions_state ON campaign_submissions(campaign_id, state, seq);

-- Workflow problems of a campaign: tool errors and odd submissions seen by the engine, and causes the agent
-- reports. campaign_id is empty when an error came before any campaign could be resolved, so it is no foreign key.
CREATE TABLE IF NOT EXISTS campaign_frictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL CHECK (source IN ('engine', 'agent')),
    kind TEXT NOT NULL,
    raw_kind TEXT NOT NULL DEFAULT '',
    pattern_key TEXT NOT NULL DEFAULT '',
    signature TEXT NOT NULL,
    tool TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    what_i_tried TEXT NOT NULL DEFAULT '',
    workaround TEXT NOT NULL DEFAULT '',
    about_id INTEGER REFERENCES campaign_frictions(id) ON DELETE SET NULL,
    submissions_json TEXT NOT NULL DEFAULT '[]',
    hits INTEGER NOT NULL DEFAULT 1 CHECK (hits >= 1),
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved')),
    resolution TEXT NOT NULL DEFAULT '',
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    resolved_at TEXT,
    UNIQUE (campaign_id, source, signature)
) STRICT;
