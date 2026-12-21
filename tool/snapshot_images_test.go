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

type imageProbe struct{ name string }

func (p *imageProbe) Definition() llm.ToolDefinition {
	return llm.ToolDefinition{Name: p.name, Description: "Returns a picture.", Parameters: json.RawMessage(`{"type":"object"}`)}
}

func (*imageProbe) Execute(context.Context, json.RawMessage) (json.RawMessage, error) {
	return json.RawMessage(`"text only"`), nil
}

func (*imageProbe) ExecuteWithImages(context.Context, json.RawMessage) (json.RawMessage, []llm.ImageData, error) {
	return json.RawMessage(`"with picture"`), []llm.ImageData{{MIMEType: "image/png", Data: []byte("png")}}, nil
}

func TestWrappedToolsKeepImages(t *testing.T) {
	t.Parallel()

	source := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, source.Register(&imageProbe{name: "picture"}))
	require.NoError(t, source.Register(&mockTool{name: "plain"}))

	snapshot, err := tool.Snapshot(t.Context(), source)
	require.NoError(t, err)

	live, err := tool.Snapshot(t.Context(), &opaqueRegistry{Registry: source})
	require.NoError(t, err)

	for name, registry := range map[string]tool.Registry{"snapshot": snapshot, "live": live} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			got, err := registry.Get(t.Context(), "picture")
			require.NoError(t, err)

			imageTool, ok := got.(tool.ImageTool)
			require.True(t, ok, "%T hides ExecuteWithImages", got)

			result, images, err := imageTool.ExecuteWithImages(t.Context(), nil)
			require.NoError(t, err)
			assert.JSONEq(t, `"with picture"`, string(result))
			assert.Equal(t, []llm.ImageData{{MIMEType: "image/png", Data: []byte("png")}}, images)

			resp, err := registry.Execute(t.Context(), &llm.ToolRequestPart{ID: "call", Name: "picture"})
			require.NoError(t, err)
			assert.Len(t, resp.Images, 1)

			plain, err := registry.Get(t.Context(), "plain")
			require.NoError(t, err)

			if plainImages, ok := plain.(tool.ImageTool); ok {
				_, images, err := plainImages.ExecuteWithImages(t.Context(), nil)
				require.NoError(t, err)
				assert.Empty(t, images)
			}
		})
	}
}

type omittingRegistry struct{ tool.Registry }

func (r *omittingRegistry) Execute(ctx context.Context, req *llm.ToolRequestPart) (*llm.ToolResponsePart, error) {
	resp, err := r.Registry.Execute(ctx, req)
	if resp != nil {
		resp.ImagesOmitted = 2
	}

	return resp, err
}

func TestWrappedToolsKeepImagesOmitted(t *testing.T) {
	t.Parallel()

	source := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, source.Register(&imageProbe{name: "picture"}))

	live, err := tool.Snapshot(t.Context(), &omittingRegistry{Registry: source})
	require.NoError(t, err)

	got, err := live.Get(t.Context(), "picture")
	require.NoError(t, err)

	reregistered := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, reregistered.Register(got))

	resp, err := reregistered.Execute(t.Context(), &llm.ToolRequestPart{ID: "call", Name: "picture"})
	require.NoError(t, err)
	assert.Len(t, resp.Images, 1)
	assert.Equal(t, 2, resp.ImagesOmitted)
}
