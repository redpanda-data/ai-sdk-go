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
	"net/http"
	"net/http/httptest"
	"testing"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRegistryDefinitionsCarryAnnotations(t *testing.T) {
	t.Parallel()

	destructive := false
	server := sdkmcp.NewServer(&sdkmcp.Implementation{Name: "peer", Version: "1"}, &sdkmcp.ServerOptions{HasTools: true})
	noop := func(context.Context, *sdkmcp.CallToolRequest) (*sdkmcp.CallToolResult, error) {
		return &sdkmcp.CallToolResult{}, nil
	}
	server.AddTool(&sdkmcp.Tool{Name: "search", InputSchema: map[string]any{"type": "object"},
		Annotations: &sdkmcp.ToolAnnotations{ReadOnlyHint: true, Title: "Search"}}, noop)
	server.AddTool(&sdkmcp.Tool{Name: "create", InputSchema: map[string]any{"type": "object"},
		Annotations: &sdkmcp.ToolAnnotations{DestructiveHint: &destructive}}, noop)
	server.AddTool(&sdkmcp.Tool{Name: "plain", InputSchema: map[string]any{"type": "object"}}, noop)

	handler := sdkmcp.NewStreamableHTTPHandler(func(*http.Request) *sdkmcp.Server { return server }, &sdkmcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true})
	peer := httptest.NewServer(handler)
	t.Cleanup(peer.Close)

	registry, err := NewRegistry("jira", peer.URL, WithCredentials(func(context.Context) (Credentials, error) {
		return NewCredentials(WithPartitionKey("bot"))
	}))
	require.NoError(t, err)
	t.Cleanup(func() { assert.NoError(t, registry.Close()) })

	definitions, err := registry.List(t.Context())
	require.NoError(t, err)
	require.Len(t, definitions, 3)

	byTool := map[string]map[string]any{}

	for _, d := range definitions {
		assert.Equal(t, "jira", d.Metadata[MetadataServer])
		name, ok := d.Metadata[MetadataTool].(string)
		require.True(t, ok)
		assert.Equal(t, "jira__"+name, d.Name)
		annotations, _ := d.Metadata[MetadataAnnotations].(map[string]any)
		byTool[name] = annotations
	}

	assert.Equal(t, true, byTool["search"]["readOnlyHint"])
	assert.Equal(t, "Search", byTool["search"]["title"])
	assert.Equal(t, false, byTool["create"]["destructiveHint"])
	assert.Equal(t, false, byTool["create"]["readOnlyHint"])
	assert.Nil(t, byTool["plain"])
}
