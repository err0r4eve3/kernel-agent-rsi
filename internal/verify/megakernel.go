package verify

// --- MAGOS-inspired Task-Graph / FIFO Schedule & Stage-Trace Alignment IPC types ---

type TaskNode struct {
	ID           int     `json:"id"`
	Opcode       uint32  `json:"opcode,omitempty"`
	Layer        *uint32 `json:"layer,omitempty"`
	NominalBytes float64 `json:"nominal_bytes,omitempty"`
	Parents      []int   `json:"parents,omitempty"`
}

type TaskGraphSpec struct {
	Tasks                []TaskNode `json:"tasks"`
	Workers              int        `json:"workers"`
	InterWorkerHandoffUs float64    `json:"inter_worker_handoff_us,omitempty"`
}

type IdleBlocker struct {
	ProducerID       int     `json:"producer_id"`
	Opcode           uint32  `json:"opcode"`
	Layer            *uint32 `json:"layer,omitempty"`
	CumulativeWaitUs float64 `json:"cumulative_wait_us"`
	WaiterCount      int     `json:"waiter_count"`
}

type ScheduleValidationReport struct {
	Valid                 bool          `json:"valid"`
	TaskCount             int           `json:"task_count"`
	Workers               int           `json:"workers"`
	QueueHash             string        `json:"queue_hash"`
	LinearOrder           []int         `json:"linear_order,omitempty"`
	CycleWitness          string        `json:"cycle_witness,omitempty"`
	Error                 string        `json:"error,omitempty"`
	EstimatedMakespanUs   *float64      `json:"estimated_makespan_us,omitempty"`
	WorkBoundUs           *float64      `json:"work_bound_us,omitempty"`
	DAGCriticalPathUs     *float64      `json:"dag_critical_path_us,omitempty"`
	EstimatedIdleFraction *float64      `json:"estimated_idle_fraction,omitempty"`
	TopBlockingProducers  []IdleBlocker `json:"top_blocking_producers,omitempty"`
}

type CostTableSpec struct {
	Base   string                          `json:"base,omitempty"`
	Global map[string][]float64            `json:"global,omitempty"`
	Layers map[string]map[string][]float64 `json:"layers,omitempty"`
}

type ScalarCostTable struct {
	Base   string                        `json:"base,omitempty"`
	Global map[string]float64            `json:"global,omitempty"`
	Layers map[string]map[string]float64 `json:"layers,omitempty"`
}

type PlannedScheduleCandidate struct {
	TrialIndex            int             `json:"trial_index"`
	QueueHash             string          `json:"queue_hash"`
	IsDuplicate           bool            `json:"is_duplicate"`
	DuplicateOfTrial      *int            `json:"duplicate_of_trial,omitempty"`
	CostTable             ScalarCostTable `json:"cost_table"`
	Queues                [][]int         `json:"queues,omitempty"`
	EstimatedMakespanUs   *float64        `json:"estimated_makespan_us,omitempty"`
	EstimatedIdleFraction *float64        `json:"estimated_idle_fraction,omitempty"`
}

type ScheduleGridReport struct {
	TotalTrials               int                        `json:"total_trials"`
	UniquePlans               int                        `json:"unique_plans"`
	DuplicatesSkipped         int                        `json:"duplicates_skipped"`
	BestQueueHash             string                     `json:"best_queue_hash"`
	BestQueues                [][]int                    `json:"best_queues"`
	BestEstimatedMakespanUs   *float64                   `json:"best_estimated_makespan_us,omitempty"`
	BestEstimatedIdleFraction *float64                   `json:"best_estimated_idle_fraction,omitempty"`
	Candidates                []PlannedScheduleCandidate `json:"candidates"`
}

type PMSampleInput struct {
	TimestampNs    uint64  `json:"timestamp_ns"`
	DRAMReadBytes  float64 `json:"dram_read_bytes,omitempty"`
	DRAMWriteBytes float64 `json:"dram_write_bytes,omitempty"`
}

type StageTraceEvent struct {
	TaskID               int     `json:"task_id"`
	WorkerID             int     `json:"worker_id,omitempty"`
	QueueIndex           int     `json:"queue_index,omitempty"`
	Opcode               uint32  `json:"opcode,omitempty"`
	Role                 string  `json:"role,omitempty"`
	Stage                string  `json:"stage,omitempty"`
	DepWaitBeginNs       *uint64 `json:"dep_wait_begin_ns,omitempty"`
	DepReadyNs           *uint64 `json:"dep_ready_ns,omitempty"`
	ControllerDispatchNs *uint64 `json:"controller_dispatch_ns,omitempty"`
	SignalPublishNs      *uint64 `json:"signal_publish_ns,omitempty"`
	Parents              []int   `json:"parents,omitempty"`
	PhysicalPage         *uint32 `json:"physical_page,omitempty"`
	PageWaitBeginNs      *uint64 `json:"page_wait_begin_ns,omitempty"`
	PageReadyNs          *uint64 `json:"page_ready_ns,omitempty"`
	PageReleaseEndNs     *uint64 `json:"page_release_end_ns,omitempty"`
}

type StageTraceAlignRequest struct {
	OriginGlobaltimerNs uint64            `json:"origin_globaltimer_ns"`
	TimeUnit            string            `json:"time_unit,omitempty"`
	ClockMHz            *float64          `json:"clock_mhz,omitempty"`
	SoftwareSpanNs      *uint64           `json:"software_span_ns,omitempty"`
	HWStartNs           *uint64           `json:"hw_start_ns,omitempty"`
	HWEndNs             *uint64           `json:"hw_end_ns,omitempty"`
	ReplayPasses        uint32            `json:"replay_passes,omitempty"`
	DroppedSamples      uint64            `json:"dropped_samples,omitempty"`
	PMSamples           []PMSampleInput   `json:"pm_samples,omitempty"`
	Events              []StageTraceEvent `json:"events"`
	WindowUs            *[2]float64       `json:"window_us,omitempty"`
}

type AlignedPMSample struct {
	Index            int        `json:"index"`
	SoftwareCenterUs float64    `json:"software_center_us"`
	SupportUs        [2]float64 `json:"support_us"`
	BandwidthGBPS    float64    `json:"bandwidth_gbps"`
	BoundaryCrossing bool       `json:"boundary_crossing"`
}

type AttributedBlocker struct {
	ProducerTaskID              int     `json:"producer_task_id"`
	Opcode                      uint32  `json:"opcode"`
	WaiterOverlapUs             float64 `json:"waiter_overlap_us"`
	WaiterCount                 int     `json:"waiter_count"`
	InputsReadyBeforeDispatchUs float64 `json:"inputs_ready_before_dispatch_us"`
	RecommendedGOSAxis          string  `json:"recommended_gos_axis"`
}

type PageHandoffWait struct {
	TaskID              int     `json:"task_id"`
	WorkerID            int     `json:"worker_id"`
	PhysicalPage        uint32  `json:"physical_page"`
	PreviousOwnerTaskID *int    `json:"previous_owner_task_id,omitempty"`
	WaitUs              float64 `json:"wait_us"`
}

type StageTraceAlignReport struct {
	SpanUs                 float64             `json:"span_us"`
	EffectiveClockMHz      *float64            `json:"effective_clock_mhz,omitempty"`
	ClockOffsetBoundsNs    *[2]int64           `json:"clock_offset_bounds_ns,omitempty"`
	ClockHalfwidthUs       *float64            `json:"clock_halfwidth_us,omitempty"`
	TargetWindowUs         [2]float64          `json:"target_window_us"`
	MinimumBandwidthSample *AlignedPMSample    `json:"minimum_bandwidth_sample,omitempty"`
	AlignedPMSamples       []AlignedPMSample   `json:"aligned_pm_samples,omitempty"`
	TopBlockers            []AttributedBlocker `json:"top_blockers"`
	WaitChain              []int               `json:"wait_chain"`
	TopPageWaits           []PageHandoffWait   `json:"top_page_waits,omitempty"`
}

func (c *Client) ValidateSchedule(graph TaskGraphSpec, queues [][]int, bandwidthGBPS *float64) (ScheduleValidationReport, error) {
	payload := map[string]any{
		"graph":  graph,
		"queues": queues,
	}
	if bandwidthGBPS != nil {
		payload["bandwidth_gbps"] = *bandwidthGBPS
	}
	var out ScheduleValidationReport
	err := c.Call("validate_schedule", payload, &out)
	return out, err
}

func (c *Client) PlanScheduleGrid(graph TaskGraphSpec, initialQueues [][]int, costSpec CostTableSpec, bandwidthGBPS *float64) (ScheduleGridReport, error) {
	payload := map[string]any{
		"graph":     graph,
		"cost_spec": costSpec,
	}
	if len(initialQueues) > 0 {
		payload["initial_queues"] = initialQueues
	}
	if bandwidthGBPS != nil {
		payload["bandwidth_gbps"] = *bandwidthGBPS
	}
	var out ScheduleGridReport
	err := c.Call("plan_schedule_grid", payload, &out)
	return out, err
}

func (c *Client) RebaseScheduleCosts(oldGraph TaskGraphSpec, oldTable ScalarCostTable, newGraph TaskGraphSpec) (ScalarCostTable, error) {
	var out ScalarCostTable
	err := c.Call("rebase_schedule_costs", map[string]any{
		"old_graph": oldGraph,
		"old_table": oldTable,
		"new_graph": newGraph,
	}, &out)
	return out, err
}

func (c *Client) AlignStageTrace(req StageTraceAlignRequest) (StageTraceAlignReport, error) {
	if req.ReplayPasses == 0 {
		req.ReplayPasses = 1
	}
	var out StageTraceAlignReport
	err := c.Call("align_stage_trace", req, &out)
	return out, err
}
