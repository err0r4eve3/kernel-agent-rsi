package gateway

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// WorkspaceSpec declares reusable repo/MCP/skill bindings (distilled from Google AX Workspace).
type WorkspaceSpec struct {
	Name       string   `json:"name"`
	RepoPath   string   `json:"repo_path,omitempty"`
	SkillsDir  string   `json:"skills_dir,omitempty"`
	MCPServers []string `json:"mcp_servers,omitempty"`
}

// ModelSpec declares LLM provider configuration separately from secret values (Google AX Model).
type ModelSpec struct {
	Name      string `json:"name"`
	Provider  string `json:"provider"`
	ModelID   string `json:"model_id"`
	MaxTokens int    `json:"max_tokens,omitempty"`
	SecretRef string `json:"secret_ref,omitempty"`
}

// TaskSpec is the immutable declarative launch contract for one agent task.
type TaskSpec struct {
	ID              string            `json:"id"`
	SessionID       string            `json:"session_id,omitempty"`
	CampaignID      string            `json:"campaign_id,omitempty"`
	Workspace       WorkspaceSpec     `json:"workspace"`
	Model           ModelSpec         `json:"model"`
	GatewayName     string            `json:"gateway_name,omitempty"`
	FromNodeID      string            `json:"from_node_id,omitempty"`
	EnvPlaceholders map[string]string `json:"env_placeholders,omitempty"`
}

// RuntimeManager persists AX-style Task lifecycle (suspended -> running -> suspended -> branch) in SQLite.
type RuntimeManager struct {
	DB *store.DB
}

// NewRuntimeManager wraps a store.DB.
func NewRuntimeManager(db *store.DB) *RuntimeManager { return &RuntimeManager{DB: db} }

// CreateTask creates a new task starting in "suspended" state (matching Google AX semantics).
// Empty SessionID defaults to spec.ID.
func (m *RuntimeManager) CreateTask(ctx context.Context, spec TaskSpec) (store.TaskRecord, error) {
	if spec.ID == "" {
		return store.TaskRecord{}, fmt.Errorf("task id is required")
	}
	if existing, gerr := m.DB.GetTask(ctx, spec.ID); gerr == nil && existing.ID != "" {
		return store.TaskRecord{}, fmt.Errorf("task %q already exists (state=%s)", spec.ID, existing.State)
	}
	sess := spec.SessionID
	if sess == "" {
		sess = spec.ID
	}
	wj, _ := json.Marshal(spec.Workspace)
	mj, _ := json.Marshal(spec.Model)
	rec := store.TaskRecord{
		ID:             spec.ID,
		SessionID:      sess,
		CampaignID:     spec.CampaignID,
		WorkspaceJSON:  string(wj),
		ModelJSON:      string(mj),
		GatewayName:    spec.GatewayName,
		FromNodeID:     spec.FromNodeID,
		State:          "suspended",
		CheckpointJSON: "{}",
	}
	if err := m.DB.UpsertTask(ctx, rec); err != nil {
		return store.TaskRecord{}, err
	}
	return m.DB.GetTask(ctx, spec.ID)
}

// ResumeTask transitions a suspended task into "running" state.
func (m *RuntimeManager) ResumeTask(ctx context.Context, taskID string) (store.TaskRecord, error) {
	t, err := m.DB.GetTask(ctx, taskID)
	if err != nil {
		return store.TaskRecord{}, err
	}
	if t.State != "suspended" {
		return store.TaskRecord{}, fmt.Errorf("cannot resume task %q from state %q (expected suspended)", taskID, t.State)
	}
	t.State = "running"
	if err := m.DB.UpsertTask(ctx, t); err != nil {
		return store.TaskRecord{}, err
	}
	return m.DB.GetTask(ctx, taskID)
}

// SuspendTask checkpoints task state and transitions a running/suspended task back to "suspended".
func (m *RuntimeManager) SuspendTask(ctx context.Context, taskID string, checkpoint map[string]any) (store.TaskRecord, error) {
	t, err := m.DB.GetTask(ctx, taskID)
	if err != nil {
		return store.TaskRecord{}, err
	}
	if t.State != "running" && t.State != "suspended" {
		return store.TaskRecord{}, fmt.Errorf("cannot suspend task %q from terminal state %q", taskID, t.State)
	}
	cj := t.CheckpointJSON
	if checkpoint != nil {
		b, err := json.Marshal(checkpoint)
		if err != nil {
			return store.TaskRecord{}, err
		}
		cj = string(b)
	}
	t.State = "suspended"
	t.CheckpointJSON = cj
	if err := m.DB.UpsertTask(ctx, t); err != nil {
		return store.TaskRecord{}, err
	}
	return m.DB.GetTask(ctx, taskID)
}

// BranchTask forks a new suspended task from parentTaskID pinned at fromNodeID,
// inheriting SessionID, Workspace, Model, and Gateway bindings.
func (m *RuntimeManager) BranchTask(ctx context.Context, parentTaskID, fromNodeID, newTaskID string) (store.TaskRecord, error) {
	if newTaskID == "" {
		return store.TaskRecord{}, fmt.Errorf("new task id is required")
	}
	parent, err := m.DB.GetTask(ctx, parentTaskID)
	if err != nil {
		return store.TaskRecord{}, err
	}
	branch := store.TaskRecord{
		ID:             newTaskID,
		SessionID:      parent.SessionID,
		CampaignID:     parent.CampaignID,
		WorkspaceJSON:  parent.WorkspaceJSON,
		ModelJSON:      parent.ModelJSON,
		GatewayName:    parent.GatewayName,
		FromNodeID:     fromNodeID,
		State:          "suspended",
		CheckpointJSON: parent.CheckpointJSON,
	}
	if err := m.DB.UpsertTask(ctx, branch); err != nil {
		return store.TaskRecord{}, err
	}
	return m.DB.GetTask(ctx, newTaskID)
}
