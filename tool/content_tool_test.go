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

package tool_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

type contentTool struct {
	err error
}

func (*contentTool) Definition() llm.ToolDefinition {
	return llm.ToolDefinition{
		Name:        "screenshot",
		Description: "Takes a screenshot",
		Parameters:  json.RawMessage(`{"type":"object"}`),
	}
}

func (*contentTool) Execute(context.Context, json.RawMessage) (json.RawMessage, error) {
	return nil, nil
}

func (c *contentTool) ExecuteContent(context.Context, json.RawMessage) (json.RawMessage, []llm.Part, error) {
	return json.RawMessage(`{"ok":true}`), []llm.Part{llm.NewImagePart("image/png", []byte("png"))}, c.err
}

func TestRegistryExecuteContentTool(t *testing.T) {
	t.Parallel()

	image := []llm.Part{llm.NewImagePart("image/png", []byte("png"))}
	req := &llm.ToolRequestPart{ID: "call_1", Name: "screenshot", Arguments: json.RawMessage(`{}`)}

	cases := []struct {
		name    string
		tool    *contentTool
		want    *llm.ToolResponsePart
		wrapper func(t *testing.T, r tool.SnapshotRegistry) tool.Registry
	}{
		{
			name: "success",
			tool: &contentTool{},
			want: &llm.ToolResponsePart{ID: "call_1", Name: "screenshot", Result: json.RawMessage(`{"ok":true}`), Content: image},
		},
		{
			name: "result error keeps content",
			tool: &contentTool{err: &tool.ResultError{Result: json.RawMessage(`{"error":"boom"}`)}},
			want: &llm.ToolResponsePart{ID: "call_1", Name: "screenshot", Result: json.RawMessage(`{"error":"boom"}`), IsError: true, Content: image},
		},
		{
			name: "snapshot",
			tool: &contentTool{},
			want: &llm.ToolResponsePart{ID: "call_1", Name: "screenshot", Result: json.RawMessage(`{"ok":true}`), Content: image},
			wrapper: func(t *testing.T, r tool.SnapshotRegistry) tool.Registry {
				t.Helper()

				frozen, err := tool.Snapshot(t.Context(), r)
				require.NoError(t, err)

				return frozen
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			registry := tool.NewRegistry(tool.RegistryConfig{})
			require.NoError(t, registry.Register(tc.tool))

			var exec tool.Registry = registry
			if tc.wrapper != nil {
				exec = tc.wrapper(t, registry)
			}

			got, err := exec.Execute(t.Context(), req)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}
}

func TestRegistryExecutePlainToolHasNoContent(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&mockTool{name: "plain"}))

	got, err := registry.Execute(t.Context(), &llm.ToolRequestPart{ID: "1", Name: "plain", Arguments: json.RawMessage(`{}`)})
	require.NoError(t, err)
	assert.Nil(t, got.Content)
}
