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

package openai

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

func functionCallOutputJSON(t *testing.T, mapper *RequestMapper, resp *llm.ToolResponsePart) string {
	t.Helper()

	items, err := mapper.mapMessagesToInputItems([]llm.Message{
		{Role: llm.RoleAssistant, Content: []llm.Part{llm.NewToolRequestPart(resp.ID, resp.Name, json.RawMessage(`{}`))}},
		{Role: llm.RoleUser, Content: []llm.Part{resp}},
	})
	require.NoError(t, err)
	require.Len(t, items, 2)
	require.NotNil(t, items[1].OfFunctionCallOutput)

	body, err := json.Marshal(items[1])
	require.NoError(t, err)

	return string(body)
}

func TestToolResultImages(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	png := llm.ImageData{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}
	resp.Images = []llm.ImageData{png, {MIMEType: "image/tiff", Data: []byte("tiff")}}
	resp.ImagesOmitted = 1

	assert.JSONEq(t, `{
		"type": "function_call_output",
		"call_id": "call_1",
		"output": [
			{"type": "input_text", "text": "{\"text\":\"page\"}"},
			{"type": "input_text", "text": "[1 image(s) this tool result says are attached could not be shown to this model]"},
			{"type": "input_text", "text": "[1 image(s) this tool result says are attached are no longer available]"},
			{"type": "input_image", "image_url": "`+toolimage.DataURL(png)+`"}
		]
	}`, functionCallOutputJSON(t, NewRequestMapper(&Config{}), resp))
}

func TestToolResultImageNotes(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	resp.Images = []llm.ImageData{{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}}

	textOnly := NewRequestMapper(&Config{})
	textOnly.noImageInput = true

	assert.JSONEq(t, `{
		"type": "function_call_output",
		"call_id": "call_1",
		"output": "{\"text\":\"page\"}\n[1 image(s) this tool result says are attached could not be shown to this model]"
	}`, functionCallOutputJSON(t, textOnly, resp))

	plain := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	assert.JSONEq(t, `{"type":"function_call_output","call_id":"call_1","output":"{\"text\":\"page\"}"}`,
		functionCallOutputJSON(t, NewRequestMapper(&Config{}), plain))
}

func TestToolResultImagesFollowVision(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("test-key")
	require.NoError(t, err)

	for modelName, wantNoImages := range map[string]bool{ModelGPT4O: false, ModelGPT35Turbo: true} {
		model, err := provider.NewModel(modelName)
		require.NoError(t, err)

		openaiModel, ok := model.(*Model)
		require.True(t, ok)
		assert.Equal(t, wantNoImages, openaiModel.requestMapper.noImageInput, modelName)
	}
}
