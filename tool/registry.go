// Copyright 2026 Redpanda Data, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package tool

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"

	"golang.org/x/sync/errgroup"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

// Registry manages tool registration, discovery, and execution.
// It serves as the central coordination point for all tool operations.
//
// Design Philosophy:
// - Registry handles the orchestration and lifecycle management
// - Individual Tool implementations focus only on their specific logic
// - Clean separation allows for different tool types (MCP, custom functions, external APIs).
type Registry interface {
	// Register adds a tool to the registry with optional configuration
	Register(tool Tool, opts ...Option) error

	// Unregister removes a tool by name
	Unregister(name string) error

	// List returns tool definitions for use in llm.Request.Tools.
	// Every member of a group carries the same resolved group metadata.
	List(ctx context.Context) ([]llm.ToolDefinition, error)

	// Get retrieves a registered tool by name.
	Get(ctx context.Context, name string) (Tool, error)

	// Execute runs a tool synchronously and returns the complete result.
	// Returns (nil, error) for validation errors; otherwise returns a ToolResponse with
	// execution errors encoded in the Error field.
	Execute(ctx context.Context, req *llm.ToolRequestPart) (*llm.ToolResponsePart, error)

	// ExecuteAll runs multiple tool requests concurrently with optional concurrency limits.
	// Always returns len(reqs) responses in the same order. All failures (tool errors,
	// timeouts, cancellation) are encoded in ToolResponse.Error, never as a top-level error.
	// This ensures callers get a uniform response shape regardless of failure mode.
	ExecuteAll(ctx context.Context, reqs []*llm.ToolRequestPart, opts ...BatchOption) []*llm.ToolResponsePart
}

// SnapshotRegistry is a Registry with the optional capability to capture the
// calling context's tools. Snapshot uses it when an input's dynamic type has it.
//
// Snapshot resolves ctx into an immutable registry. The captured definitions,
// membership, and execution policies must stay fixed, and the returned registry
// executes every tool it captured. A type that embeds a SnapshotRegistry, or a
// concrete registry that has Snapshot, inherits the method: if it overrides
// Execute, List, or Get, it must override Snapshot as well and apply its policy
// to the captured registry, or the capture bypasses that policy. Embedding the
// base Registry interface does not inherit Snapshot.
type SnapshotRegistry interface {
	Registry

	Snapshot(ctx context.Context) (Registry, error)
}

// RegistryConfig configures the overall registry behavior.
// Currently empty but reserved for future registry-level settings.
type RegistryConfig struct {
	// Reserved for future registry-wide settings
	// Tool-specific configuration is handled via functional options
}

// ExecutionContext provides additional context during tool execution
// This allows tools to access registry-level services and configuration.
type ExecutionContext struct {
	// Original LLM request for context
	ToolRequest *llm.ToolRequestPart

	// Tool configuration
	Config *Config
}

// registry is the concrete implementation of Registry interface.
type registry struct {
	mu     sync.RWMutex
	tools  map[string]*registeredTool
	config RegistryConfig
	frozen bool
}

// registeredTool wraps a tool with its configuration.
type registeredTool struct {
	tool       Tool
	config     Config
	definition *llm.ToolDefinition
	executor   Registry
}

// NewRegistry creates a new tool registry with the given configuration.
func NewRegistry(config RegistryConfig) SnapshotRegistry {
	return &registry{
		tools:  make(map[string]*registeredTool),
		config: config,
	}
}

// Register adds a tool to the registry with optional configuration.
func (r *registry) Register(tool Tool, opts ...Option) error {
	if r.frozen {
		return ErrRegistryReadOnly
	}

	if tool == nil {
		return ErrToolNil
	}

	definition := tool.Definition()
	if definition.Name == "" {
		return ErrToolNameEmpty
	}

	// Create config with tool defaults
	config := defaultToolConfig()

	// Apply user options with validation
	err := config.applyOptions(opts...)
	if err != nil {
		return fmt.Errorf("%w for tool %q: %w", ErrInvalidToolConfig, definition.Name, err)
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	// Check for duplicate names
	if _, exists := r.tools[definition.Name]; exists {
		return fmt.Errorf("%w: %q", ErrToolAlreadyRegistered, definition.Name)
	}

	if err := r.checkGroup(config.Group); err != nil {
		return fmt.Errorf("%w for tool %q: %w", ErrInvalidToolConfig, definition.Name, err)
	}

	r.tools[definition.Name] = &registeredTool{
		tool:   tool,
		config: *config,
	}

	return nil
}

// Unregister removes a tool by name.
func (r *registry) Unregister(name string) error {
	if r.frozen {
		return ErrRegistryReadOnly
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if _, exists := r.tools[name]; !exists {
		return fmt.Errorf("%w: %q", ErrToolNotFound, name)
	}

	delete(r.tools, name)

	return nil
}

// List returns tool definitions for use in llm.Request.Tools.
func (r *registry) List(ctx context.Context) ([]llm.ToolDefinition, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	definitions := make([]llm.ToolDefinition, 0, len(r.tools))
	groups := make(map[string]llm.ToolGroup)

	for _, registered := range r.tools {
		// The tool describes itself; registration decides deferral and grouping.
		definition := registered.toolDefinition()
		definition.Deferred = registered.config.Deferred
		definition.Group = registered.config.Group

		definitions = append(definitions, definition)
		if group := definition.Group; group.Name != "" {
			merged := groups[group.Name]
			merged.Name = group.Name
			merged.Description = cmp.Or(merged.Description, group.Description)
			merged.Instructions = cmp.Or(merged.Instructions, group.Instructions)
			groups[group.Name] = merged
		}
	}

	// Resolve metadata before consumers filter tools for a model request.
	// Registration rejects conflicts, so the result is independent of map order.
	for i := range definitions {
		definitions[i].Group = groups[definitions[i].Group.Name]
	}

	// Sort by name so the tools array is byte-identical across calls. Ranging a
	// map yields a randomized order every time, and providers serialize
	// req.Tools verbatim into the request prefix; a stable order is required for
	// upstream prompt caching to ever hit. Names are unique (Register rejects
	// duplicates), so this is a total order.
	slices.SortFunc(definitions, func(a, b llm.ToolDefinition) int {
		return cmp.Compare(a.Name, b.Name)
	})

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	return definitions, nil
}

// Get retrieves a registered tool by name.
func (r *registry) Get(ctx context.Context, name string) (Tool, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	registered, exists := r.tools[name]
	if !exists {
		return nil, fmt.Errorf("%w: %q", ErrToolNotFound, name)
	}

	if registered.definition != nil {
		return &snapshotTool{Tool: registered.tool, definition: *registered.definition}, nil
	}

	return registered.tool, nil
}

// Execute runs a tool synchronously and returns the complete result.
func (r *registry) Execute(ctx context.Context, req *llm.ToolRequestPart) (*llm.ToolResponsePart, error) {
	if req == nil {
		return nil, ErrToolRequestNil
	}

	// Find the tool
	r.mu.RLock()
	registered, exists := r.tools[req.Name]
	r.mu.RUnlock()

	if !exists {
		return errorToolResponse(req, fmt.Sprintf("%v: %q", ErrToolNotFound, req.Name)), nil
	}

	if registered.executor != nil {
		return registered.executor.Execute(ctx, req)
	}

	// Apply timeout if configured
	executeCtx := ctx

	if registered.config.Timeout > 0 {
		var cancel context.CancelFunc

		executeCtx, cancel = context.WithTimeout(ctx, registered.config.Timeout)
		defer cancel()
	}

	var (
		res Result
		err error
	)

	if rt, ok := registered.tool.(ResultTool); ok {
		res, err = rt.ExecuteResult(executeCtx, req.Arguments)
	} else {
		var out json.RawMessage
		out, err = registered.tool.Execute(executeCtx, req.Arguments)
		res = Result{Output: out}
	}

	var resultErr *ResultError
	if errors.As(err, &resultErr) {
		processed, sizeErr := r.enforceResponseSizeLimit(Result{Output: resultErr.Result}, &registered.config)
		if sizeErr != nil {
			return errorToolResponse(req, fmt.Sprintf("failed to process response: %v", sizeErr)), nil
		}

		return &llm.ToolResponsePart{ID: req.ID, Name: req.Name, Result: processed.Output, IsError: true}, nil
	}

	// Handle execution errors
	if err != nil {
		// Check if it's a timeout
		if errors.Is(executeCtx.Err(), context.DeadlineExceeded) {
			return errorToolResponse(req, fmt.Sprintf("%v after %s", ErrToolExecutionTimeout, registered.config.Timeout)), nil
		}

		// Other execution errors
		return errorToolResponse(req, err.Error()), nil
	}

	// Check response size and apply limits across JSON and attachments.
	processed, err := r.enforceResponseSizeLimit(res, &registered.config)
	if err != nil {
		return errorToolResponse(req, fmt.Sprintf("failed to process response: %v", err)), nil
	}

	// Success
	return &llm.ToolResponsePart{
		ID:          req.ID,
		Name:        req.Name,
		Result:      processed.Output,
		Attachments: processed.Attachments,
	}, nil
}

// errorToolResponse builds a ToolResponsePart carrying an error payload.
// The error message is encoded as JSON {"error":"..."} in Result and IsError is set.
func errorToolResponse(req *llm.ToolRequestPart, message string) *llm.ToolResponsePart {
	payload, err := json.Marshal(map[string]string{"error": message})
	if err != nil {
		// json.Marshal on map[string]string cannot fail; fall back to a raw
		// JSON-safe payload so we still return a well-formed result.
		payload = []byte(`{"error":"tool error"}`)
	}

	return &llm.ToolResponsePart{
		ID:      req.ID,
		Name:    req.Name,
		Result:  payload,
		IsError: true,
	}
}

// ExecuteAll implements Registry.ExecuteAll.
// All errors are encoded in ToolResponse.Error fields, including:
// - Per-tool execution failures
// - Individual tool timeouts
// - Context cancellation (for tasks that never started or were interrupted)
//
// This "best-effort" pattern ensures callers always get a predictable response
// structure with len(reqs) entries, making it simpler to process results without
// checking for top-level errors.
func (r *registry) ExecuteAll(ctx context.Context, reqs []*llm.ToolRequestPart, opts ...BatchOption) []*llm.ToolResponsePart {
	n := len(reqs)
	if n == 0 {
		return []*llm.ToolResponsePart{}
	}

	cfg := defaultBatchConfig()
	for _, opt := range opts {
		opt(&cfg)
	}

	concurrency := cfg.concurrency
	if concurrency <= 0 || concurrency > n {
		concurrency = n
	}

	results := make([]*llm.ToolResponsePart, n)
	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(concurrency)

	for i, req := range reqs {
		g.Go(func() error {
			// Per-tool errors are encoded in resp.Error, never propagated to errgroup.
			// This prevents one tool failure from canceling other concurrent executions.
			resp, _ := r.executeOne(gctx, req)
			results[i] = resp

			return nil
		})
	}

	_ = g.Wait() // always nil since we never return errors from g.Go

	// Fill any nil slots (tasks that never started due to context cancellation)
	// with error responses so we always return len(reqs) results.
	if ctx.Err() != nil {
		for i := range results {
			if results[i] == nil {
				results[i] = errorToolResponse(&llm.ToolRequestPart{}, ctx.Err().Error())
			}
		}
	}

	return results
}

// checkGroup rejects a group whose description or instructions contradict what
// an already-registered tool of the same group declared. Empty values defer to
// the existing ones. Caller holds r.mu.
func (r *registry) checkGroup(group llm.ToolGroup) error {
	if group.Name == "" {
		return nil
	}

	for _, registered := range r.tools {
		existing := registered.config.Group
		if existing.Name != group.Name {
			continue
		}

		if group.Description != "" && existing.Description != "" && group.Description != existing.Description {
			return fmt.Errorf("group %q already has a different description", group.Name)
		}

		if group.Instructions != "" && existing.Instructions != "" && group.Instructions != existing.Instructions {
			return fmt.Errorf("group %q already has different instructions", group.Name)
		}
	}

	return nil
}

// enforceResponseSizeLimit checks response size (JSON plus attachments) and
// applies limits/fallbacks.
func (*registry) enforceResponseSizeLimit(res Result, config *Config) (Result, error) {
	if config.MaxResponseTokens <= 0 {
		return res, nil // No limit configured
	}

	// Rough token estimation: ~4 characters per token for JSON, plus image patch tokens.
	jsonTokens := len(res.Output) / 4
	attTokens := make([]int, len(res.Attachments))
	totalTokens := jsonTokens

	for i, att := range res.Attachments {
		attTokens[i] = toolimage.EstimateAttachmentTokens(att)
		totalTokens += attTokens[i]
	}

	if totalTokens <= config.MaxResponseTokens {
		return res, nil // Within limits
	}

	// When the JSON payload fits on its own, shed attachments from the end
	// until within budget while preserving per-attachment omission metadata.
	if jsonTokens <= config.MaxResponseTokens && len(res.Attachments) > 0 {
		attachments := slices.Clone(res.Attachments)
		remaining := totalTokens

		for i := len(attachments) - 1; i >= 0 && remaining > config.MaxResponseTokens; i-- {
			if attTokens[i] == 0 {
				continue
			}

			attachments[i] = toolimage.Omit(attachments[i], toolimage.ReasonResponseTooLarge)
			remaining -= attTokens[i]
		}

		return Result{
			Output:      res.Output,
			Attachments: attachments,
		}, nil
	}

	// JSON output itself is too large - create fallback response and omit attachments.
	message := config.ResponseTooLargeMessage
	if message == "" {
		message = ErrToolResponseTooLarge.Error()
	}

	fallbackResponse := map[string]any{
		"error":   "response_too_large",
		"message": message,
		"details": map[string]any{
			"estimated_tokens": totalTokens,
			"max_tokens":       config.MaxResponseTokens,
		},
	}

	payload, err := json.Marshal(fallbackResponse)
	if err != nil {
		return Result{}, err
	}

	return Result{
		Output:      payload,
		Attachments: toolimage.OmitAll(res.Attachments, toolimage.ReasonResponseTooLarge),
	}, nil
}

// executeOne is a helper that handles nil requests and calls Execute.
// It always returns a non-nil ToolResponse, with errors populated in the Error field.
func (r *registry) executeOne(ctx context.Context, req *llm.ToolRequestPart) (*llm.ToolResponsePart, error) {
	if req == nil {
		return errorToolResponse(&llm.ToolRequestPart{}, ErrToolRequestNil.Error()), ErrToolRequestNil
	}

	resp, err := r.Execute(ctx, req)
	if resp == nil {
		resp = &llm.ToolResponsePart{ID: req.ID, Name: req.Name}
	}

	if err != nil {
		resp.IsError = true

		payload, mErr := json.Marshal(map[string]string{"error": err.Error()})
		if mErr == nil {
			resp.Result = payload
		}
	}

	return resp, err
}

// BatchOption configures ExecuteAll behavior.
type BatchOption func(*batchConfig)

type batchConfig struct {
	concurrency int
}

// WithMaxConcurrency limits the number of in-flight tool executions.
// Default is len(reqs), meaning all tools execute concurrently.
// Set to 1 for sequential execution.
func WithMaxConcurrency(n int) BatchOption {
	return func(c *batchConfig) { c.concurrency = n }
}

func defaultBatchConfig() batchConfig {
	return batchConfig{
		concurrency: 0, // Will be set to len(reqs) in ExecuteAll
	}
}
