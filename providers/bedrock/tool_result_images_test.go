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

package bedrock

import (
	"encoding/json"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

// historyTool declares a tool the history calls, which keeps its blocks structured.
func historyTool(name string) []llm.ToolDefinition {
	return []llm.ToolDefinition{{Name: name, Description: "d", Parameters: json.RawMessage(`{"type":"object"}`)}}
}

func toolResultContent(t *testing.T, mapper *RequestMapper, resp *llm.ToolResponsePart) []types.ToolResultContentBlock {
	t.Helper()

	input, err := mapper.ToConverseInput(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("read it")}},
		{Role: llm.RoleAssistant, Content: []llm.Part{llm.NewToolRequestPart(resp.ID, resp.Name, json.RawMessage(`{}`))}},
		{Role: llm.RoleUser, Content: []llm.Part{resp}},
	}, Tools: historyTool(resp.Name)})
	require.NoError(t, err)

	last := input.Messages[len(input.Messages)-1]
	require.NotEmpty(t, last.Content)

	block, ok := last.Content[0].(*types.ContentBlockMemberToolResult)
	require.True(t, ok, "%T", last.Content[0])

	return block.Value.Content
}

func textOf(t *testing.T, block types.ToolResultContentBlock) string {
	t.Helper()

	text, ok := block.(*types.ToolResultContentBlockMemberText)
	require.True(t, ok, "%T", block)

	return text.Value
}

func TestToolResultImages(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	resp.Attachments = []llm.Attachment{
		{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)},
		{MIMEType: "image/jpeg", Data: toolimagetest.JPEG(1, 1)},
		{MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
		{MIMEType: "image/webp", Data: toolimagetest.WebP()},
	}

	content := toolResultContent(t, newMapper(t), resp)

	require.Len(t, content, 5)
	assert.JSONEq(t, `{"text":"page"}`, textOf(t, content[0]))

	for i, format := range []types.ImageFormat{types.ImageFormatPng, types.ImageFormatJpeg, types.ImageFormatGif, types.ImageFormatWebp} {
		img, ok := content[i+1].(*types.ToolResultContentBlockMemberImage)
		require.True(t, ok, "%T", content[i+1])
		assert.Equal(t, format, img.Value.Format)
		assert.Equal(t, &types.ImageSourceMemberBytes{Value: resp.Attachments[i].Data}, img.Value.Source)
	}
}

func TestToolResultImageNotes(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	resp.Attachments = []llm.Attachment{
		{Name: "kept.png", MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)},
		{Name: "bad.bmp", MIMEType: "image/bmp", Data: []byte("bmp")},
		{Name: "gone.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
	}

	content := toolResultContent(t, newMapper(t), resp)

	require.Len(t, content, 5)
	assert.Equal(t, `[image 1: "kept.png"]`, textOf(t, content[1]))
	assert.Equal(t, `[attachment "bad.bmp" (image/bmp) could not be shown to this model]`, textOf(t, content[2]))
	assert.Equal(t, `[attachment "gone.png" (image/png) was not persisted]`, textOf(t, content[3]))
	assert.IsType(t, &types.ToolResultContentBlockMemberImage{}, content[4])

	textOnly := newMapper(t)
	textOnly.noImageInput = true

	content = toolResultContent(t, textOnly, resp)

	require.Len(t, content, 4)
	assert.Equal(t, `[attachment "kept.png" (image/png) could not be shown to this model]`, textOf(t, content[1]))
	assert.Equal(t, `[attachment "bad.bmp" (image/bmp) could not be shown to this model]`, textOf(t, content[2]))
	assert.Equal(t, `[attachment "gone.png" (image/png) was not persisted]`, textOf(t, content[3]))
}

func TestToolResultImagesPerRequestLimit(t *testing.T) {
	t.Parallel()

	older := llm.NewToolResponsePart("call_1", "screenshot", json.RawMessage(`{}`), false)
	newer := llm.NewToolResponsePart("call_2", "screenshot", json.RawMessage(`{}`), false)

	for range 15 {
		older.Attachments = append(older.Attachments, llm.Attachment{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)})
		newer.Attachments = append(newer.Attachments, llm.Attachment{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)})
	}

	input, err := newMapper(t).ToConverseInput(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("look")}},
		{Role: llm.RoleAssistant, Content: []llm.Part{
			llm.NewToolRequestPart("call_1", "screenshot", json.RawMessage(`{}`)),
			llm.NewToolRequestPart("call_2", "screenshot", json.RawMessage(`{}`)),
		}},
		{Role: llm.RoleUser, Content: []llm.Part{older, newer}},
	}, Tools: historyTool("screenshot")})
	require.NoError(t, err)

	last := input.Messages[len(input.Messages)-1]
	require.Len(t, last.Content, 3)
	assert.IsType(t, &types.ContentBlockMemberCachePoint{}, last.Content[2])

	countImages := func(block types.ContentBlock) (int, []string) {
		result, ok := block.(*types.ContentBlockMemberToolResult)
		require.True(t, ok, "%T", block)

		images := 0

		var texts []string

		for _, content := range result.Value.Content {
			switch c := content.(type) {
			case *types.ToolResultContentBlockMemberImage:
				images++
			case *types.ToolResultContentBlockMemberText:
				texts = append(texts, c.Value)
			}
		}

		return images, texts
	}

	olderImages, olderTexts := countImages(last.Content[0])
	newerImages, newerTexts := countImages(last.Content[1])

	assert.Equal(t, 5, olderImages)
	assert.Equal(t, 15, newerImages)
	// JSON, six individual notes and a summary.
	assert.Len(t, olderTexts, 8)
	assert.Contains(t, olderTexts, `[attachment 6 (image/png) could not be shown to this model]`)
	assert.Contains(t, olderTexts, `[4 more attachments omitted]`)
	assert.Equal(t, []string{"{}"}, newerTexts)
}

func TestToolResultWithoutImagesIsUnchanged(t *testing.T) {
	t.Parallel()

	content := toolResultContent(t, newMapper(t), llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false))

	require.Len(t, content, 1)
	assert.JSONEq(t, `{"text":"page"}`, textOf(t, content[0]))
}

func TestToolResultImagesFollowModelSupport(t *testing.T) {
	t.Parallel()

	for modelName, wantNoImages := range map[string]bool{
		ModelClaudeSonnet55Global: false,
		ModelNova2LiteUS:          false,
		ModelMistralLarge3:        true,
	} {
		model, ok := newTestModel(t, modelName, WithAWSConfig(aws.Config{Region: "us-east-1"})).(*Model)
		require.True(t, ok, modelName)
		assert.Equal(t, wantNoImages, model.requestMapper.noImageInput, modelName)
	}
}
