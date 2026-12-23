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
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

type attachmentProbe struct {
	name        string
	output      json.RawMessage
	attachments []llm.Attachment
}

func (p *attachmentProbe) Definition() llm.ToolDefinition {
	return llm.ToolDefinition{Name: p.name, Description: "Returns a picture.", Parameters: json.RawMessage(`{"type":"object"}`)}
}

func (p *attachmentProbe) Execute(context.Context, json.RawMessage) (json.RawMessage, error) {
	if len(p.output) > 0 {
		return p.output, nil
	}

	return json.RawMessage(`"text only"`), nil
}

func (p *attachmentProbe) ExecuteResult(context.Context, json.RawMessage) (tool.Result, error) {
	out := p.output
	if len(out) == 0 {
		out = json.RawMessage(`"with picture"`)
	}

	atts := p.attachments
	if atts == nil {
		atts = []llm.Attachment{{Name: "shot.png", MIMEType: "image/png", Data: []byte("png")}}
	}

	return tool.Result{Output: out, Attachments: atts}, nil
}

func TestWrappedToolsKeepAttachments(t *testing.T) {
	t.Parallel()

	source := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, source.Register(&attachmentProbe{name: "picture"}))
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

			resultTool, ok := got.(tool.ResultTool)
			require.True(t, ok, "%T hides ExecuteResult", got)

			res, err := resultTool.ExecuteResult(t.Context(), nil)
			require.NoError(t, err)
			assert.JSONEq(t, `"with picture"`, string(res.Output))
			assert.Equal(t, []llm.Attachment{{Name: "shot.png", MIMEType: "image/png", Data: []byte("png")}}, res.Attachments)

			resp, err := registry.Execute(t.Context(), &llm.ToolRequestPart{ID: "call", Name: "picture"})
			require.NoError(t, err)
			assert.Len(t, resp.Attachments, 1)

			plain, err := registry.Get(t.Context(), "plain")
			require.NoError(t, err)

			if plainResult, ok := plain.(tool.ResultTool); ok {
				res, err := plainResult.ExecuteResult(t.Context(), nil)
				require.NoError(t, err)
				assert.Empty(t, res.Attachments)
			}
		})
	}
}

type omittingRegistry struct{ tool.Registry }

func (r *omittingRegistry) Execute(ctx context.Context, req *llm.ToolRequestPart) (*llm.ToolResponsePart, error) {
	resp, err := r.Registry.Execute(ctx, req)
	if resp != nil {
		resp.Attachments = append(resp.Attachments,
			llm.Attachment{Name: "prior.png", MIMEType: "image/png", Omitted: true, OmittedReason: toolimage.ReasonCompacted},
		)
	}

	return resp, err
}

func TestWrappedToolsKeepOmittedAttachments(t *testing.T) {
	t.Parallel()

	source := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, source.Register(&attachmentProbe{name: "picture"}))

	live, err := tool.Snapshot(t.Context(), &omittingRegistry{Registry: source})
	require.NoError(t, err)

	got, err := live.Get(t.Context(), "picture")
	require.NoError(t, err)

	reregistered := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, reregistered.Register(got))

	resp, err := reregistered.Execute(t.Context(), &llm.ToolRequestPart{ID: "call", Name: "picture"})
	require.NoError(t, err)
	require.Len(t, resp.Attachments, 2)
	assert.True(t, resp.Attachments[0].HasData())
	assert.Equal(t, "prior.png", resp.Attachments[1].Name)
	assert.True(t, resp.Attachments[1].Omitted)
	assert.Equal(t, toolimage.ReasonCompacted, resp.Attachments[1].OmittedReason)
}

func TestRegistryMaxResponseTokensEnforcesAttachments(t *testing.T) {
	t.Parallel()

	t.Run("sheds attachments that exceed token limit while keeping JSON", func(t *testing.T) {
		t.Parallel()

		reg := tool.NewRegistry(tool.RegistryConfig{})
		// 2576x2576 PNG estimates at 4784 tokens — well over a 1000-token limit.
		require.NoError(t, reg.Register(&attachmentProbe{
			name:   "screenshot",
			output: json.RawMessage(`{"ok":true}`),
			attachments: []llm.Attachment{
				{Name: "big.png", MIMEType: "image/png", Data: toolimagetest.PNG(2576, 2576)},
			},
		}, tool.WithMaxResponseTokens(1000)))

		resp, err := reg.Execute(t.Context(), &llm.ToolRequestPart{ID: "c1", Name: "screenshot"})
		require.NoError(t, err)
		assert.JSONEq(t, `{"ok":true}`, string(resp.Result))
		require.Len(t, resp.Attachments, 1)
		assert.Empty(t, resp.Attachments[0].Data)
		assert.True(t, resp.Attachments[0].Omitted)
		assert.Equal(t, toolimage.ReasonResponseTooLarge, resp.Attachments[0].OmittedReason)
		assert.Equal(t, "big.png", resp.Attachments[0].Name)
	})

	t.Run("omits attachments when JSON itself triggers response_too_large", func(t *testing.T) {
		t.Parallel()

		reg := tool.NewRegistry(tool.RegistryConfig{})
		require.NoError(t, reg.Register(&attachmentProbe{
			name:   "big_json",
			output: json.RawMessage(`"` + strings.Repeat("x", 5000) + `"`),
			attachments: []llm.Attachment{
				{Name: "thumb.png", MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)},
			},
		}, tool.WithMaxResponseTokens(500)))

		resp, err := reg.Execute(t.Context(), &llm.ToolRequestPart{ID: "c2", Name: "big_json"})
		require.NoError(t, err)
		assert.Contains(t, string(resp.Result), `"response_too_large"`)
		require.Len(t, resp.Attachments, 1)
		assert.Empty(t, resp.Attachments[0].Data)
		assert.True(t, resp.Attachments[0].Omitted)
		assert.Equal(t, toolimage.ReasonResponseTooLarge, resp.Attachments[0].OmittedReason)
	})
}
