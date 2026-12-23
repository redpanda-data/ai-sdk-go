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

package mcp

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

// ListTools returns tool definitions for all available MCP server tools.
//
// Tool names are namespaced with serverID (e.g., "github__create-issue").
// Names that would exceed 64 chars are deterministically mangled (a hash
// prefix replaces the head); the original server tool name is preserved
// internally and used when forwarding the call to the MCP server.
//
// The returned definitions can be:
//   - Passed to an LLM for tool calling
//   - Used with ExecuteTool() using the Definition.Name
func (c *clientImpl) ListTools(context.Context) ([]llm.ToolDefinition, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if c.bgCtx == nil {
		return nil, ErrNotStarted
	}

	tools := make([]llm.ToolDefinition, 0, len(c.tools))
	for _, wrapper := range c.tools {
		tools = append(tools, wrapper.definition)
	}

	// Sort by name so the returned slice is byte-stable across calls. Ranging
	// the map yields a randomized order every time, and callers pass this
	// straight into llm.Request.Tools, so a stable order is required for
	// upstream prompt caching to hit. Names are unique (namespaced by server
	// ID), giving a total order.
	slices.SortFunc(tools, func(a, b llm.ToolDefinition) int {
		return cmp.Compare(a.Name, b.Name)
	})

	return tools, nil
}

type attachmentMode int

const (
	attachmentsRaw attachmentMode = iota
	attachmentsDrop
	attachmentsExtract
)

// ExecuteTool executes a tool on the MCP server.
//
// The toolName should be the namespaced name from ListTools() (e.g., "github__create-issue").
// The client automatically strips the namespace prefix before calling the MCP server.
//
// Example:
//
//	tools, _ := client.ListTools(ctx)
//	result, _ := client.ExecuteTool(ctx, tools[0].Name, argsJSON)
func (c *clientImpl) ExecuteTool(ctx context.Context, toolName string, args json.RawMessage) (json.RawMessage, error) {
	res, err := c.executeTool(ctx, toolName, args, attachmentsRaw)

	return res.Output, err
}

// ExecuteToolResult implements [ResultExecutor].
func (c *clientImpl) ExecuteToolResult(ctx context.Context, toolName string, args json.RawMessage) (tool.Result, error) {
	return c.executeTool(ctx, toolName, args, attachmentsExtract)
}

func (c *clientImpl) executeTool(ctx context.Context, toolName string, args json.RawMessage, mode attachmentMode) (tool.Result, error) {
	end, err := c.beginOp()
	if err != nil {
		return tool.Result{}, err
	}
	defer end()

	session, bgCtx, err := c.waitForSession(ctx)
	if err != nil {
		return tool.Result{}, err
	}

	// Resolve the server-side tool name. Prefer the stored mapping (required
	// when the namespaced name was mangled to fit the 64-char limit), falling
	// back to prefix-stripping for direct ExecuteTool calls.
	c.mu.RLock()
	wrapper := c.tools[toolName]
	c.mu.RUnlock()

	var serverToolName string

	switch {
	case wrapper != nil:
		wrapper.mu.RLock()
		serverToolName = wrapper.serverToolName
		wrapper.mu.RUnlock()
	case c.readOnly:
		// The fallback below would forward any name to the server, including
		// the write tools that WithReadOnly dropped at sync.
		return tool.Result{}, fmt.Errorf("tool %q is not a synced read-only tool: %w", toolName, tool.ErrToolNotFound)
	default:
		// Defensive fallback for callers that hand-construct a namespaced
		// name instead of taking it from ListTools(). Mangled names cannot
		// be recovered this way, but plain serverID__tool names still work.
		serverToolName = strings.TrimPrefix(toolName, c.serverID+"__")
	}

	// Parse arguments directly into map
	var argsMap map[string]any
	if len(args) > 0 {
		err := json.Unmarshal(args, &argsMap)
		if err != nil {
			return tool.Result{}, fmt.Errorf("tool %q arguments must be a JSON object: %w", toolName, err)
		}
	}

	// Always send a JSON object. The MCP spec types tools/call arguments as
	// an object, but a nil map here is not dropped by omitempty (the
	// interface field holds a typed-nil map) and serializes as
	// `"arguments": null`, which strict servers reject. Empty arguments are
	// routine for zero-parameter tools: OpenAI-format models emit
	// `"arguments": ""`, and JSON null unmarshals to a nil map above.
	if argsMap == nil {
		argsMap = map[string]any{}
	}

	// Create operation context that respects both client lifetime and caller's deadline
	opCtx, cancel := opContext(bgCtx, ctx)
	defer cancel()

	// Call MCP server with server tool name (prefix stripped)
	result, err := session.CallTool(opCtx, &sdkmcp.CallToolParams{
		Name:      serverToolName,
		Arguments: argsMap,
	})
	if err != nil {
		return tool.Result{}, fmt.Errorf("tool %q execution failed: %w", toolName, err)
	}

	// An error result reaches the model without attachments; direct ExecuteTool
	// callers (attachmentsRaw) receive the unmodified MCP content array.
	var attachments []llm.Attachment

	received := countAttachments(result)

	switch {
	case mode == attachmentsExtract && !result.IsError:
		attachments = extractAttachments(result)
	case mode != attachmentsRaw:
		dropAttachments(result)
	}

	content, err := json.Marshal(result.Content)
	if err != nil {
		return tool.Result{}, err
	}

	if result.IsError {
		c.logger.Debug("tool execution returned error",
			"tool", toolName,
			"serverID", c.serverID,
			"attachmentsDropped", received)

		return tool.Result{Output: content}, &tool.ResultError{Result: content}
	}

	return tool.Result{Output: content, Attachments: attachments}, nil
}

// SyncTools fetches tools from the MCP server and reconciles with local state
// and registry (if configured). Concurrent calls are collapsed via singleflight.
func (c *clientImpl) SyncTools(ctx context.Context) error {
	end, err := c.beginOp()
	if err != nil {
		return err
	}
	defer end()

	_, err, _ = c.syncGroup.Do("sync", func() (any, error) {
		session, bgCtx, err := c.waitForSession(ctx)
		if err != nil {
			return nil, err
		}

		opCtx, cancel := opContext(bgCtx, ctx)
		defer cancel()

		// Fetch tools from server (network I/O, outside lock)
		fetched, err := c.fetchTools(opCtx, session)
		if err != nil {
			return nil, err
		}

		// Pre-process tools (marshal JSON, apply filters) before acquiring lock
		prepared, err := c.prepareTools(fetched)
		if err != nil {
			return nil, err
		}

		// Compute diff under lock, then execute registry ops outside lock
		c.mu.Lock()
		ops := c.computeToolDiff(prepared)
		toolCount := len(c.tools)
		c.mu.Unlock()

		// Execute registry operations outside lock
		if c.registry != nil && len(ops) > 0 {
			c.executeRegistryOps(ops)
		}

		c.logger.Info("tool sync completed",
			"serverID", c.serverID,
			"toolCount", toolCount)

		return nil, nil
	})

	return err
}

// fetchTools retrieves the current tool list from the MCP server.
func (*clientImpl) fetchTools(ctx context.Context, session *sdkmcp.ClientSession) (map[string]*sdkmcp.Tool, error) {
	if session == nil {
		return nil, errors.New("no active session")
	}

	out := make(map[string]*sdkmcp.Tool)

	for mcpTool, err := range session.Tools(ctx, nil) {
		if err != nil {
			return nil, fmt.Errorf("failed to list tools: %w", err)
		}

		out[mcpTool.Name] = mcpTool
	}

	return out, nil
}

// registryOp represents a pending registry operation to execute outside the lock.
type registryOp struct {
	register   tool.Tool // non-nil for register operations
	unregister string    // non-empty for unregister operations
	serverName string    // server-side tool name, for register operations
}

// validMCPToolName is the tool-name format the MCP specification allows: 1 to
// 128 ASCII letters, digits, underscores, hyphens and dots.
var validMCPToolName = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,128}$`)

// preparedTool holds a tool with its pre-marshalled parameters JSON.
type preparedTool struct {
	mcpTool        *sdkmcp.Tool
	paramsJSON     json.RawMessage
	namespacedName string
	serverToolName string // original name on the MCP server (pre-namespace)
}

// prepareTools pre-processes fetched tools by marshalling JSON and applying filters.
// This expensive operation happens before acquiring locks.
//
// Returns an error when two distinct server tools map to the same namespaced
// name (possible only via mangling, e.g. a hash collision or a server tool
// literally named like a mangled output). Failing the whole sync keeps the
// previous tool set intact instead of silently making one tool unreachable.
func (c *clientImpl) prepareTools(fetched map[string]*sdkmcp.Tool) (map[string]*preparedTool, error) {
	prepared := make(map[string]*preparedTool, len(fetched))

	for _, mcpTool := range fetched {
		// Apply filter if configured
		if c.toolFilter != nil && !c.toolFilter(mcpTool.Name, mcpTool.Description) {
			continue
		}

		if c.readOnly && !isReadOnly(mcpTool) {
			c.logger.Debug("skipping tool not marked read-only",
				"tool", mcpTool.Name, "serverID", c.serverID)

			continue
		}

		// Server-supplied names are untrusted. One outside the specification's
		// character set cannot be called through any provider, and it would
		// otherwise reach the model's instructions verbatim.
		if !validMCPToolName.MatchString(mcpTool.Name) {
			c.logger.Warn("skipping tool with invalid name",
				"tool", mcpTool.Name, "serverID", c.serverID)

			continue
		}

		namespaced := c.namespaceTool(mcpTool.Name)

		// Marshal JSON outside lock
		paramsJSON, err := json.Marshal(mcpTool.InputSchema)
		if err != nil {
			c.logger.Warn("failed to marshal tool parameters",
				"tool", mcpTool.Name, "err", err)

			continue
		}

		if prev, exists := prepared[namespaced]; exists {
			return nil, fmt.Errorf("namespaced tool name collision on %q: server tools %q and %q both map to it",
				namespaced, prev.serverToolName, mcpTool.Name)
		}

		prepared[namespaced] = &preparedTool{
			mcpTool:        mcpTool,
			paramsJSON:     paramsJSON,
			namespacedName: namespaced,
			serverToolName: mcpTool.Name,
		}
	}

	return prepared, nil
}

// readOnlyHint is nil when the server sends no annotations. Annotations
// without the hint mean false, the MCP specification's default.
func readOnlyHint(t *sdkmcp.Tool) *bool {
	if t.Annotations == nil {
		return nil
	}

	return new(t.Annotations.ReadOnlyHint)
}

func isReadOnly(t *sdkmcp.Tool) bool {
	return t.Annotations != nil && t.Annotations.ReadOnlyHint
}

// computeToolDiff computes the diff between current and prepared tools.
// Returns registry operations to execute. MUST be called with write lock held.
func (c *clientImpl) computeToolDiff(prepared map[string]*preparedTool) []registryOp {
	var ops []registryOp

	// Remove tools that no longer exist on the server
	for namespaced := range c.tools {
		if _, exists := prepared[namespaced]; !exists {
			delete(c.tools, namespaced)

			if c.registry != nil {
				ops = append(ops, registryOp{unregister: namespaced})
			}

			c.logger.Debug("removed tool", "tool", namespaced)
		}
	}

	// Add new tools and update existing tools
	for namespaced, prep := range prepared {
		def := llm.ToolDefinition{
			Name:        namespaced,
			Description: prep.mcpTool.Description,
			Parameters:  prep.paramsJSON,
			Type:        llm.ToolTypeExtension, // MCP tools are remote (extension)
			ReadOnly:    readOnlyHint(prep.mcpTool),
		}

		if w, exists := c.tools[namespaced]; exists {
			// Update existing tool definition
			w.mu.Lock()
			w.definition = def
			w.serverToolName = prep.serverToolName
			w.mu.Unlock()
			c.logger.Debug("updated tool", "tool", namespaced)
		} else {
			// Create new tool wrapper
			w := &toolWrapper{
				client:         c,
				definition:     def,
				serverToolName: prep.serverToolName,
			}
			c.tools[namespaced] = w

			if c.registry != nil {
				ops = append(ops, registryOp{register: w, serverName: prep.serverToolName})
			}

			c.logger.Debug("added tool", "tool", namespaced)
		}
	}

	return ops
}

// executeRegistryOps executes registry operations. Called without lock.
func (c *clientImpl) executeRegistryOps(ops []registryOp) {
	for _, op := range ops {
		if op.unregister != "" {
			err := c.registry.Unregister(op.unregister)
			if err != nil {
				c.logger.Warn("failed to unregister tool",
					"tool", op.unregister,
					"err", err)
			}
		} else if op.register != nil {
			// Build registration options with timeout if configured
			var opts []tool.Option
			if c.toolTimeout > 0 {
				opts = append(opts, tool.WithTimeout(c.toolTimeout))
			}

			opts = append(opts, c.registrationPolicy(op.serverName)...)

			err := c.registry.Register(op.register, opts...)
			if err != nil {
				c.logger.Warn("failed to register tool",
					"tool", op.register.Definition().Name,
					"err", err)
			}
		}
	}
}

// registrationPolicy applies client deferral and grouping options at registration.
func (c *clientImpl) registrationPolicy(serverToolName string) []tool.Option {
	group := c.toolGroup
	if group.Name == "" {
		group.Name = c.serverID
	}

	opts := []tool.Option{tool.WithGroup(group)}
	if c.deferTools && !c.alwaysLoad[serverToolName] {
		opts = append(opts, tool.WithDeferred())
	}

	return opts
}

// autoSyncLoop runs in the background and periodically syncs tools.
// Handles both timer-based syncs and server notification-based syncs with debouncing.
func (c *clientImpl) autoSyncLoop() {
	defer c.wg.Done()

	ticker := time.NewTicker(c.autoSyncInterval)
	defer ticker.Stop()

	for {
		select {
		case <-c.bgCtx.Done():
			return

		case <-ticker.C:
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)

			err := c.SyncTools(ctx)
			if err != nil {
				c.logger.Warn("auto-sync failed",
					"serverID", c.serverID,
					"err", err)
			}

			cancel()

		case <-c.notifyCh:
			// Debounce: drain any additional queued notifications
			drain := true
			for drain {
				select {
				case <-c.notifyCh:
				default:
					drain = false
				}
			}

			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)

			err := c.SyncTools(ctx)
			if err != nil {
				c.logger.Warn("sync after notification failed",
					"serverID", c.serverID,
					"err", err)
			}

			cancel()
		}
	}
}

// namespaceTool creates a namespaced tool name to prevent collisions.
// Format: serverID__toolName (double underscore for LLM API compatibility).
// Names exceeding maxToolNameLen (64) are shortened to fit (namespacedToolName).
func (c *clientImpl) namespaceTool(name string) string {
	return namespacedToolName(c.serverID, name, maxToolNameLen)
}

// toolWrapper wraps an MCP tool and implements the tool.Tool interface.
type toolWrapper struct {
	client *clientImpl

	mu             sync.RWMutex
	definition     llm.ToolDefinition
	serverToolName string // original name on the MCP server (pre-namespace)
}

// Ensure toolWrapper implements tool.ResultTool at compile time.
var _ tool.ResultTool = (*toolWrapper)(nil)

// Definition returns the tool's definition for LLM consumption.
func (w *toolWrapper) Definition() llm.ToolDefinition {
	w.mu.RLock()
	defer w.mu.RUnlock()

	return w.definition
}

// Execute forwards the tool execution to the MCP client, replacing binary
// attachment blocks with text notes; use ExecuteResult to retain attachments.
func (w *toolWrapper) Execute(ctx context.Context, args json.RawMessage) (json.RawMessage, error) {
	w.mu.RLock()
	toolName := w.definition.Name
	w.mu.RUnlock()

	res, err := w.client.executeTool(ctx, toolName, args, attachmentsDrop)

	return res.Output, err
}

// ExecuteResult forwards the tool execution to the MCP client and returns any
// supported binary blocks as attachments beside the JSON output.
func (w *toolWrapper) ExecuteResult(ctx context.Context, args json.RawMessage) (tool.Result, error) {
	w.mu.RLock()
	toolName := w.definition.Name
	w.mu.RUnlock()

	return w.client.ExecuteToolResult(ctx, toolName, args)
}
