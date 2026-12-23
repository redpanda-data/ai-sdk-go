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

package openaicompat

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

func mapToolTurnJSON(t *testing.T, mapper *RequestMapper, responses ...*llm.ToolResponsePart) string {
	t.Helper()

	requests := make([]llm.Part, 0, len(responses))
	results := make([]llm.Part, 0, len(responses))

	for _, resp := range responses {
		requests = append(requests, llm.NewToolRequestPart(resp.ID, resp.Name, json.RawMessage(`{}`)))
		results = append(results, resp)
	}

	messages, err := mapper.mapMessages([]llm.Message{
		{Role: llm.RoleAssistant, Content: requests},
		{Role: llm.RoleUser, Content: results},
	})
	require.NoError(t, err)

	body, err := json.Marshal(messages[1:])
	require.NoError(t, err)

	return string(body)
}

func TestToolResultImages(t *testing.T) {
	t.Parallel()

	first := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"page":1}`), false)
	png := llm.Attachment{Name: "p1.png", MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}
	jpeg := llm.Attachment{Name: "p2.jpg", MIMEType: "image/jpeg", Data: toolimagetest.JPEG(1, 1)}
	first.Attachments = []llm.Attachment{png, {Name: "old.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted}}
	second := llm.NewToolResponsePart("call_2", "lookup", json.RawMessage(`{"ok":true}`), false)
	third := llm.NewToolResponsePart("call_3", "read_page", json.RawMessage(`{"page":2}`), false)
	third.Attachments = []llm.Attachment{jpeg, {Name: "broken.jpg", MIMEType: "image/jpeg", Data: []byte("not a jpeg")}}

	assert.JSONEq(t, `[
		{"role": "tool", "tool_call_id": "call_1", "content": "{\"page\":1}\n[image 1: \"p1.png\"]\n[attachment \"old.png\" (image/png) was not persisted]"},
		{"role": "tool", "tool_call_id": "call_2", "content": "{\"ok\":true}"},
		{"role": "tool", "tool_call_id": "call_3", "content": "{\"page\":2}\n[image 1: \"p2.jpg\"]\n[attachment \"broken.jpg\" (image/jpeg) could not be shown to this model]"},
		{"role": "user", "content": [
			{"type": "text", "text": "Images from the result of tool call call_1 (read_page):"},
			{"type": "image_url", "image_url": {"url": "`+toolimage.DataURL(png)+`"}},
			{"type": "text", "text": "Images from the result of tool call call_3 (read_page):"},
			{"type": "image_url", "image_url": {"url": "`+toolimage.DataURL(jpeg)+`"}}
		]}
	]`, mapToolTurnJSON(t, NewRequestMapper(&Config{}), first, second, third))
}

func TestToolResultImagesWithoutVision(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"page":1}`), false)
	resp.Attachments = []llm.Attachment{{Name: "page.png", MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}}

	textOnly := NewRequestMapper(&Config{})
	textOnly.noImageInput = true

	assert.JSONEq(t, `[
		{"role": "tool", "tool_call_id": "call_1", "content": "{\"page\":1}\n[attachment \"page.png\" (image/png) could not be shown to this model]"}
	]`, mapToolTurnJSON(t, textOnly, resp))

	provider, err := NewProvider("test-key", WithBaseURL("http://localhost"))
	require.NoError(t, err)

	for name, opts := range map[string][]Option{
		"text-only": {WithCapabilities(llm.ModelCapabilities{Tools: true})},
		"default":   nil,
	} {
		model, err := provider.NewModel(name, opts...)
		require.NoError(t, err)

		compatModel, ok := model.(*Model)
		require.True(t, ok)
		assert.Equal(t, name == "text-only", compatModel.requestMapper.noImageInput, name)
	}
}

func TestToolResultImagesFollowSplitReplies(t *testing.T) {
	t.Parallel()

	png := llm.Attachment{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}
	first := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"page":1}`), false)
	first.Attachments = []llm.Attachment{png}
	second := llm.NewToolResponsePart("call_2", "read_page", json.RawMessage(`{"page":2}`), false)
	second.Attachments = []llm.Attachment{png}

	messages, err := NewRequestMapper(&Config{}).mapMessages([]llm.Message{
		{Role: llm.RoleAssistant, Content: []llm.Part{
			llm.NewToolRequestPart("call_1", "read_page", json.RawMessage(`{}`)),
			llm.NewToolRequestPart("call_2", "read_page", json.RawMessage(`{}`)),
		}},
		{Role: llm.RoleUser, Content: []llm.Part{first}},
		{Role: llm.RoleUser, Content: []llm.Part{second}},
		{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("thanks")}},
	})
	require.NoError(t, err)

	body, err := json.Marshal(messages[1:])
	require.NoError(t, err)

	assert.JSONEq(t, `[
		{"role": "tool", "tool_call_id": "call_1", "content": "{\"page\":1}"},
		{"role": "tool", "tool_call_id": "call_2", "content": "{\"page\":2}"},
		{"role": "user", "content": [
			{"type": "text", "text": "Images from the result of tool call call_1 (read_page):"},
			{"type": "image_url", "image_url": {"url": "`+toolimage.DataURL(png)+`"}},
			{"type": "text", "text": "Images from the result of tool call call_2 (read_page):"},
			{"type": "image_url", "image_url": {"url": "`+toolimage.DataURL(png)+`"}}
		]},
		{"role": "user", "content": "thanks"}
	]`, string(body))
}
