CREATE TABLE IF NOT EXISTS campaigns (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    protocol_id INTEGER,
    champion_node_id TEXT,
    state TEXT NOT NULL CHECK (state IN ('active', 'blocked', 'closed')),
    close_reason TEXT,
    barren_rounds INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    closed_at TEXT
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

CREATE INDEX IF NOT EXISTS idx_reviews_campaign ON reviews(campaign_id);
CREATE INDEX IF NOT EXISTS idx_search_nodes_island ON search_nodes(campaign_id, island_id, cluster_sig);
CREATE INDEX IF NOT EXISTS idx_search_nodes_parent ON search_nodes(campaign_id, parent_id);

-- SCHEMA_VERSION = 2 additions (AccelOpt slow-fast pairs, KOPE experience graph edges, ACE delta playbook).
CREATE TABLE IF NOT EXISTS slow_fast_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL,
    bottleneck_tag TEXT NOT NULL,
    family TEXT NOT NULL DEFAULT '',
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
    last_campaign_id TEXT NOT NULL DEFAULT '',
    last_submission_id TEXT NOT NULL DEFAULT '',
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
    submission_id TEXT NOT NULL DEFAULT '',
    node_id TEXT NOT NULL DEFAULT '',
    source_sha256 TEXT NOT NULL DEFAULT '',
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
    mask_sample INTEGER NOT NULL DEFAULT 0 CHECK (mask_sample IN (0, 1)),
    mask_reason TEXT NOT NULL DEFAULT '',
    process_credit REAL NOT NULL DEFAULT 0.0,
    checklist_gain REAL NOT NULL DEFAULT 0.0,
    semantic_regression INTEGER NOT NULL DEFAULT 0 CHECK (semantic_regression IN (0, 1)),
    template_hash TEXT NOT NULL DEFAULT '',
    difficulty_bucket TEXT NOT NULL DEFAULT 'medium',
    fail_class TEXT NOT NULL DEFAULT '',
    cases_json TEXT NOT NULL DEFAULT '[]',
    before_slice TEXT NOT NULL DEFAULT '',
    after_slice TEXT NOT NULL DEFAULT '',
    diff_hunk TEXT NOT NULL DEFAULT '',
    trace_excerpt TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    raw_json TEXT NOT NULL DEFAULT ''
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
    campaign_id TEXT NOT NULL DEFAULT '',
    submission_id TEXT NOT NULL DEFAULT '',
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
    harness_version_id TEXT NOT NULL DEFAULT '',
    surface_hash TEXT NOT NULL DEFAULT '',
    verifier_rules_sha256 TEXT NOT NULL DEFAULT '',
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
    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
    constituent_parents_json TEXT NOT NULL DEFAULT '[]',
    pruned_source_sha256 TEXT NOT NULL DEFAULT '',
    injected_context_json TEXT NOT NULL DEFAULT '[]',
    settled_attribution_at TEXT NOT NULL DEFAULT '',
    cases_json TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL CHECK (state IN ('queued', 'running', 'done', 'infra', 'void')),
    worker_job TEXT NOT NULL DEFAULT '',
    retryable INTEGER NOT NULL DEFAULT 0 CHECK (retryable IN (0, 1)),
    zero_gpu_t0 INTEGER NOT NULL DEFAULT 0 CHECK (zero_gpu_t0 IN (0, 1)),
    quota_exempt INTEGER NOT NULL DEFAULT 0 CHECK (quota_exempt IN (0, 1)),
    exempt_reason TEXT NOT NULL DEFAULT '',
    gpu_ms INTEGER NOT NULL DEFAULT 0,
    gpu_lock_wait_ms INTEGER NOT NULL DEFAULT 0,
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

-- SCHEMA_VERSION = 12 additions: offline single-DB source mirror & workspace restore audit trail.
CREATE TABLE IF NOT EXISTS campaign_sources (
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL,
    ext TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'candidate',
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (campaign_id, sha256)
) STRICT;

CREATE TABLE IF NOT EXISTS campaign_workspace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    target_path TEXT NOT NULL,
    prev_sha256 TEXT NOT NULL DEFAULT '',
    restored_parent_id TEXT NOT NULL,
    restored_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_campaign_ws_events ON campaign_workspace_events(campaign_id, id DESC);

-- SCHEMA_VERSION = 13 additions: append-only history of every RSI layer. The state tables above overwrite counters
-- in place, so triggers record each change in the same transaction, whichever code path made it.
CREATE TABLE IF NOT EXISTS rsi_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    layer TEXT NOT NULL CHECK (layer IN ('experience', 'failure', 'harness', 'gate')),
    kind TEXT NOT NULL,
    subject_id TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT '',
    delta REAL NOT NULL DEFAULT 0.0,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
) STRICT;

CREATE TRIGGER IF NOT EXISTS rsi_playbook_insert AFTER INSERT ON playbook_bullets BEGIN
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    VALUES ('experience', 'add', NEW.id, NEW.scope, NEW.active, NEW.section, NEW.updated_at);
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', 'helpful', NEW.id, NEW.scope, NEW.helpful_count, NEW.section, NEW.updated_at WHERE NEW.helpful_count <> 0;
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', 'harmful', NEW.id, NEW.scope, NEW.harmful_count, NEW.section, NEW.updated_at WHERE NEW.harmful_count <> 0;
END;

CREATE TRIGGER IF NOT EXISTS rsi_playbook_update AFTER UPDATE ON playbook_bullets BEGIN
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', 'helpful', NEW.id, NEW.scope, NEW.helpful_count - OLD.helpful_count, NEW.section, NEW.updated_at
    WHERE NEW.helpful_count <> OLD.helpful_count;
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', 'harmful', NEW.id, NEW.scope, NEW.harmful_count - OLD.harmful_count, NEW.section, NEW.updated_at
    WHERE NEW.harmful_count <> OLD.harmful_count;
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', CASE WHEN NEW.active = 1 THEN 'revive' ELSE 'retire' END, NEW.id, NEW.scope,
           NEW.active - OLD.active, NEW.section, NEW.updated_at
    WHERE NEW.active <> OLD.active;
END;

CREATE TRIGGER IF NOT EXISTS rsi_playbook_delete AFTER DELETE ON playbook_bullets BEGIN
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    VALUES ('experience', 'remove', OLD.id, OLD.scope, -OLD.active, OLD.section, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', 'helpful', OLD.id, OLD.scope, -OLD.helpful_count, OLD.section, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    WHERE OLD.helpful_count <> 0;
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'experience', 'harmful', OLD.id, OLD.scope, -OLD.harmful_count, OLD.section, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    WHERE OLD.harmful_count <> 0;
END;

CREATE TRIGGER IF NOT EXISTS rsi_cluster_insert AFTER INSERT ON datarsi_failure_clusters BEGIN
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    VALUES ('failure', 'grow', NEW.cluster_id, NEW.campaign_id, NEW.count, NEW.fail_class, NEW.updated_at);
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'failure', 'escalate', NEW.cluster_id, NEW.campaign_id, 1, NEW.fail_class, NEW.updated_at WHERE NEW.escalated = 1;
END;

CREATE TRIGGER IF NOT EXISTS rsi_cluster_update AFTER UPDATE ON datarsi_failure_clusters BEGIN
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'failure', 'grow', NEW.cluster_id, NEW.campaign_id, NEW.count - OLD.count, NEW.fail_class, NEW.updated_at
    WHERE NEW.count <> OLD.count;
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    SELECT 'failure', 'escalate', NEW.cluster_id, NEW.campaign_id, NEW.escalated - OLD.escalated, NEW.fail_class, NEW.updated_at
    WHERE NEW.escalated <> OLD.escalated;
END;

CREATE TRIGGER IF NOT EXISTS rsi_harness_insert AFTER INSERT ON harness_versions BEGIN
    INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
    VALUES ('harness', CASE WHEN NEW.adopted = 1 THEN 'adopt' ELSE 'reject' END, NEW.id, '', NEW.adopted, NEW.notes, NEW.created_at);
END;

-- SCHEMA_VERSION = 15 additions: the evidence behind every promoted gain, and one outcome per submission and pair.
CREATE TABLE IF NOT EXISTS experience_provenance (
    campaign_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('pair', 'edge', 'bullet')),
    item_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (campaign_id, evidence_id, kind, item_id)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_experience_provenance_item ON experience_provenance(kind, item_id);

CREATE TABLE IF NOT EXISTS pair_settlements (
    submission_id TEXT NOT NULL,
    pair_id INTEGER NOT NULL,
    settled_at TEXT NOT NULL,
    PRIMARY KEY (submission_id, pair_id)
) STRICT;

-- SCHEMA_VERSION = 17 additions: the decision of each settled submission. A row stays undelivered until the
-- shared JSON counters have it too.
CREATE TABLE IF NOT EXISTS attribution_settlements (
    submission_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    delivery_id TEXT NOT NULL UNIQUE,
    effects_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    delivered_at TEXT NOT NULL DEFAULT ''
) STRICT;
CREATE INDEX IF NOT EXISTS idx_attribution_settlements_open ON attribution_settlements(campaign_id) WHERE delivered_at = '';
