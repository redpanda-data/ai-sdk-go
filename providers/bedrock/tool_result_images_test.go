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

	"github.com/redpanda-data/ai-sdk-go/llm"
)

func toolResultContent(t *testing.T, mapper *RequestMapper, resp *llm.ToolResponsePart) []types.ToolResultContentBlock {
	t.Helper()

	input, err := mapper.ToConverseInput(&llm.Request{Messages: []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("read it")}},
		{Role: llm.RoleAssistant, Content: []llm.Part{llm.NewToolRequestPart(resp.ID, resp.Name, json.RawMessage(`{}`))}},
		{Role: llm.RoleUser, Content: []llm.Part{resp}},
	}})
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
	resp.Images = []llm.ImageData{
		{MIMEType: "image/png", Data: []byte("png")},
		{MIMEType: "image/jpeg", Data: []byte("jpeg")},
		{MIMEType: "image/gif", Data: []byte("gif")},
		{MIMEType: "image/webp", Data: []byte("webp")},
	}

	content := toolResultContent(t, newMapper(t), resp)

	require.Len(t, content, 5)
	assert.JSONEq(t, `{"text":"page"}`, textOf(t, content[0]))

	for i, want := range []struct {
		format types.ImageFormat
		data   string
	}{{types.ImageFormatPng, "png"}, {types.ImageFormatJpeg, "jpeg"}, {types.ImageFormatGif, "gif"}, {types.ImageFormatWebp, "webp"}} {
		img, ok := content[i+1].(*types.ToolResultContentBlockMemberImage)
		require.True(t, ok, "%T", content[i+1])
		assert.Equal(t, want.format, img.Value.Format)
		assert.Equal(t, &types.ImageSourceMemberBytes{Value: []byte(want.data)}, img.Value.Source)
	}
}

func TestToolResultImageNotes(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	resp.Images = []llm.ImageData{{MIMEType: "image/png", Data: []byte("png")}, {MIMEType: "image/bmp", Data: []byte("bmp")}}
	resp.ImagesOmitted = 3

	content := toolResultContent(t, newMapper(t), resp)

	require.Len(t, content, 4)
	assert.Equal(t, "[3 image(s) from this tool result are no longer available]", textOf(t, content[1]))
	assert.IsType(t, &types.ToolResultContentBlockMemberImage{}, content[2])
	assert.Equal(t, "[1 image(s) from this tool result could not be shown to this model]", textOf(t, content[3]))

	textOnly := newMapper(t)
	textOnly.noImageInput = true

	content = toolResultContent(t, textOnly, resp)

	require.Len(t, content, 3)
	assert.Equal(t, "[2 image(s) from this tool result could not be shown to this model]", textOf(t, content[1]))
	assert.Equal(t, "[3 image(s) from this tool result are no longer available]", textOf(t, content[2]))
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
