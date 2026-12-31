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

package google

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genai"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

var (
	testPNG  = toolimagetest.PNG(1, 1)
	testJPEG = toolimagetest.JPEG(1, 1)
	testWebP = toolimagetest.WebP()
)

func newGeminiMapper(t *testing.T, modelName string) *RequestMapper {
	t.Helper()

	provider, err := NewProvider(t.Context(), "test-key")
	require.NoError(t, err)

	model, err := provider.NewModel(modelName)
	require.NoError(t, err)

	geminiModel, ok := model.(*Model)
	require.True(t, ok)

	return geminiModel.requestMapper
}

func toolTurnParts(t *testing.T, mapper *RequestMapper, responses ...llm.Part) []*genai.Part {
	t.Helper()

	contents, _, err := mapper.mapMessages([]llm.Message{{Role: llm.RoleUser, Content: responses}})
	require.NoError(t, err)
	require.Len(t, contents, 1)

	return contents[0].Parts
}

func TestToolResultImagesNative(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"page":1}`), false)
	resp.Attachments = []llm.Attachment{{Name: "page1.png", MIMEType: "image/png", Data: testPNG}}
	plain := llm.NewToolResponsePart("call_2", "lookup", json.RawMessage(`{"ok":true}`), false)

	parts := toolTurnParts(t, newGeminiMapper(t, ModelGemini3FlashPreview), resp, plain)

	require.Len(t, parts, 2)
	require.NotNil(t, parts[0].FunctionResponse)
	assert.Equal(t, map[string]any{"page": float64(1), "image_notes": []string{`[image 1: "page1.png"]`}}, parts[0].FunctionResponse.Response)
	assert.Equal(t, []*genai.FunctionResponsePart{{InlineData: &genai.FunctionResponseBlob{MIMEType: "image/png", Data: testPNG}}},
		parts[0].FunctionResponse.Parts)
	assert.Empty(t, parts[1].FunctionResponse.Parts)
}

func TestToolResultImagesInlineForGemini2(t *testing.T) {
	t.Parallel()

	first := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"page":1}`), false)
	first.Attachments = []llm.Attachment{{MIMEType: "image/png", Data: testPNG}}
	second := llm.NewToolResponsePart("call_2", "read_page", json.RawMessage(`{"page":2}`), false)
	second.Attachments = []llm.Attachment{{MIMEType: "image/jpeg", Data: testJPEG}}

	parts := toolTurnParts(t, newGeminiMapper(t, ModelGemini25Flash), first, second)

	require.Len(t, parts, 6)
	assert.Empty(t, parts[0].FunctionResponse.Parts)
	assert.Empty(t, parts[1].FunctionResponse.Parts)
	assert.Equal(t, "Images from the result of tool call call_1 (read_page):", parts[2].Text)
	assert.Equal(t, &genai.Blob{MIMEType: "image/png", Data: testPNG}, parts[3].InlineData)
	assert.Equal(t, "Images from the result of tool call call_2 (read_page):", parts[4].Text)
	assert.Equal(t, &genai.Blob{MIMEType: "image/jpeg", Data: testJPEG}, parts[5].InlineData)
}

func TestToolResultImagesOmitted(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`null`), false)
	resp.Attachments = []llm.Attachment{
		{Name: "p1.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
		{Name: "p2.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
	}

	parts := toolTurnParts(t, newGeminiMapper(t, ModelGemini3FlashPreview), resp)

	require.Len(t, parts, 1)
	assert.Equal(t, map[string]any{"image_notes": []string{
		`[attachment "p1.png" (image/png) was not persisted]`,
		`[attachment "p2.png" (image/png) was not persisted]`,
	}}, parts[0].FunctionResponse.Response)
}

func TestToolResultGIFNotShown(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"page":1}`), false)
	resp.Attachments = []llm.Attachment{
		{Name: "before.gif", MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
		{Name: "after.webp", MIMEType: "image/webp", Data: testWebP},
	}

	parts := toolTurnParts(t, newGeminiMapper(t, ModelGemini3FlashPreview), resp)

	require.Len(t, parts, 1)
	assert.Equal(t, []string{`[attachment "before.gif" (image/gif) could not be shown to this model]`, `[image 1: "after.webp"]`},
		parts[0].FunctionResponse.Response["image_notes"])
	assert.Equal(t, []*genai.FunctionResponsePart{{InlineData: &genai.FunctionResponseBlob{MIMEType: "image/webp", Data: testWebP}}},
		parts[0].FunctionResponse.Parts)
}

func TestToolResultImageNotesKeepToolField(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"image_notes":"the tool's own","page":1}`), false)
	resp.Attachments = []llm.Attachment{{Name: "page.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted}}

	parts := toolTurnParts(t, newGeminiMapper(t, ModelGemini3FlashPreview), resp)

	require.Len(t, parts, 1)
	assert.Equal(t, map[string]any{
		"result":      map[string]any{"image_notes": "the tool's own", "page": float64(1)},
		"image_notes": []string{`[attachment "page.png" (image/png) was not persisted]`},
	}, parts[0].FunctionResponse.Response)
}
