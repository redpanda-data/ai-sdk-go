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
	"context"
	"encoding/json"
	"sync"
	"testing"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

// annotatedServer serves one tool per readOnlyHint case and records calls.
type annotatedServer struct {
	mu    sync.Mutex
	calls []string
}

func (s *annotatedServer) called() []string {
	s.mu.Lock()
	defer s.mu.Unlock()

	return append([]string(nil), s.calls...)
}

func (s *annotatedServer) start(t *testing.T) func() (sdkmcp.Transport, error) {
	t.Helper()

	server := sdkmcp.NewServer(&sdkmcp.Implementation{Name: "annotated", Version: "1.0.0"}, nil)

	tools := []*sdkmcp.Tool{
		{Name: "search", Annotations: &sdkmcp.ToolAnnotations{ReadOnlyHint: true}},
		{Name: "delete", Annotations: &sdkmcp.ToolAnnotations{DestructiveHint: new(true)}},
		{Name: "legacy"},
	}

	for _, mcpTool := range tools {
		mcpTool.InputSchema = map[string]any{"type": "object"}
		server.AddTool(mcpTool, func(_ context.Context, req *sdkmcp.CallToolRequest) (*sdkmcp.CallToolResult, error) {
			s.mu.Lock()
			s.calls = append(s.calls, req.Params.Name)
			s.mu.Unlock()

			return &sdkmcp.CallToolResult{Content: []sdkmcp.Content{&sdkmcp.TextContent{Text: "ok"}}}, nil
		})
	}

	ct, st := sdkmcp.NewInMemoryTransports()

	ss, err := server.Connect(t.Context(), st, nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = ss.Close() })

	return func() (sdkmcp.Transport, error) { return ct, nil }
}

func startAnnotatedClient(t *testing.T, server *annotatedServer, opts ...ClientOption) Client {
	t.Helper()

	client, err := NewClient("srv", server.start(t), opts...)
	require.NoError(t, err)
	require.NoError(t, client.Start(t.Context()))
	t.Cleanup(func() { _ = client.Close() })

	return client
}

func readOnlyByName(defs []llm.ToolDefinition) map[string]*bool {
	got := make(map[string]*bool, len(defs))
	for _, def := range defs {
		got[def.Name] = def.ReadOnly
	}

	return got
}

func TestReadOnlyHint(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		opts []ClientOption
		want map[string]*bool
	}{
		{
			name: "default keeps every tool and reports the hint, nil without annotations",
			want: map[string]*bool{"srv__search": new(true), "srv__delete": new(false), "srv__legacy": nil},
		},
		{
			name: "WithReadOnly keeps only tools marked read-only",
			opts: []ClientOption{WithReadOnly()},
			want: map[string]*bool{"srv__search": new(true)},
		},
		{
			name: "WithReadOnly applies after WithToolFilter",
			opts: []ClientOption{WithReadOnly(), WithToolFilter(func(name, _ string) bool { return name != "search" })},
			want: map[string]*bool{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			client := startAnnotatedClient(t, &annotatedServer{}, tt.opts...)

			defs, err := client.ListTools(t.Context())
			require.NoError(t, err)

			assert.Equal(t, tt.want, readOnlyByName(defs))
		})
	}
}

func TestReadOnlyRegistry(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	startAnnotatedClient(t, &annotatedServer{}, WithRegistry(registry), WithReadOnly())

	defs, err := registry.List(t.Context())
	require.NoError(t, err)
	require.Len(t, defs, 1)
	assert.Equal(t, "srv__search", defs[0].Name)
	assert.Equal(t, new(true), defs[0].ReadOnly)
}

func TestContextRegistryReadOnlyHint(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		opts []RegistryOption
		want map[string]*bool
	}{
		{
			name: "default keeps every tool and reports the hint, nil without annotations",
			want: map[string]*bool{"remote__alice_only": nil, "remote__shared": nil, "remote__search": new(true), "remote__delete": new(false)},
		},
		{
			name: "WithRegistryReadOnly keeps only tools marked read-only",
			opts: []RegistryOption{WithRegistryReadOnly()},
			want: map[string]*bool{"remote__search": new(true)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			peer := newRegistryPeer(t, false)

			var (
				mu     sync.Mutex
				called []string
			)

			handler := func(_ context.Context, req *sdkmcp.CallToolRequest) (*sdkmcp.CallToolResult, error) {
				mu.Lock()

				called = append(called, req.Params.Name)
				mu.Unlock()

				return &sdkmcp.CallToolResult{}, nil
			}
			schema := map[string]any{"type": "object"}
			peer.servers["alice"].AddTool(&sdkmcp.Tool{Name: "search", InputSchema: schema, Annotations: &sdkmcp.ToolAnnotations{ReadOnlyHint: true}}, handler)
			peer.servers["alice"].AddTool(&sdkmcp.Tool{Name: "delete", InputSchema: schema, Annotations: &sdkmcp.ToolAnnotations{}}, handler)

			registry := newContextRegistry(t, peer, tt.opts...)
			ctx := registryCaller(t.Context(), "alice", "alice:one")

			defs, err := registry.List(ctx)
			require.NoError(t, err)

			assert.Equal(t, tt.want, readOnlyByName(defs))

			if _, kept := tt.want["remote__delete"]; !kept {
				response, err := registry.Execute(ctx, registryRequest("remote__delete"))
				require.NoError(t, err)
				assert.True(t, response.IsError)

				mu.Lock()
				defer mu.Unlock()

				assert.Empty(t, called, "a dropped tool must not reach the server")
			}
		})
	}
}

// TestReadOnlyRefusesUnsyncedTools: ExecuteTool must not reach the server for
// a write tool through the prefix-stripping fallback.
func TestReadOnlyRefusesUnsyncedTools(t *testing.T) {
	t.Parallel()

	server := &annotatedServer{}
	client := startAnnotatedClient(t, server, WithReadOnly())

	for _, name := range []string{"srv__delete", "srv__legacy"} {
		_, err := client.ExecuteTool(t.Context(), name, nil)
		require.ErrorIs(t, err, tool.ErrToolNotFound, name)
	}

	_, err := client.ExecuteTool(t.Context(), "srv__search", json.RawMessage(`{}`))
	require.NoError(t, err)

	assert.Equal(t, []string{"search"}, server.called())
}
