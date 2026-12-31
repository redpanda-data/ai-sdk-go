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

package llmagent

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/agent/llmagent/internal/tokens"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/llm/fakellm"
	"github.com/redpanda-data/ai-sdk-go/providers/anthropic"
	"github.com/redpanda-data/ai-sdk-go/providers/bedrock"
	"github.com/redpanda-data/ai-sdk-go/providers/google"
	"github.com/redpanda-data/ai-sdk-go/store/session"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

type batchPictureTool struct {
	pictureTool

	data []llm.Attachment
}

func (p *batchPictureTool) Execute(context.Context, json.RawMessage) (tool.Result, error) {
	return tool.Result{Output: json.RawMessage("{}"), Attachments: p.data}, nil
}

func executePictureBatch(t *testing.T, data []llm.Attachment, maxTokens int) *llm.ToolResponsePart {
	t.Helper()

	r := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, r.Register(&batchPictureTool{data: data}, tool.WithMaxResponseTokens(maxTokens)))
	result, err := r.Execute(t.Context(), llm.NewToolRequestPart("page", "page", json.RawMessage("{}")))
	require.NoError(t, err)

	return result
}

func newVisionAgent(t *testing.T) *LLMAgent {
	t.Helper()

	a, err := New("pictures", "test", fakellm.NewFakeModel(fakellm.WithCapabilities(visionCaps())))
	require.NoError(t, err)

	return a
}

func TestAttachmentBudgetIncludesModelNotes(t *testing.T) {
	t.Parallel()

	png := toolimagetest.PNG(2, 2)

	data := make([]llm.Attachment, 1000)
	for i := range data {
		data[i] = llm.Attachment{Name: fmt.Sprintf("page-%d", i), MIMEType: "image/png", Data: png}
	}

	res := executePictureBatch(t, data, 100)
	require.LessOrEqual(t, toolimage.EstimateTokens(res.Attachments), 99)

	a := newVisionAgent(t)
	res = capToolResult(a.collectAttachments(res), 100)
	ms := a.sentHistory([]llm.Message{llm.NewMessage(llm.RoleUser, res)})
	req, err := anthropic.NewRequestMapper(&anthropic.Config{ModelName: anthropic.ModelClaudeSonnet55, MaxTokens: 1024}).ToProvider(&llm.Request{Messages: ms})
	require.NoError(t, err)

	blocks := req.Messages[0].Content[0].OfToolResult.Content
	textBytes := 0

	for _, block := range blocks {
		if block.OfText != nil {
			textBytes += len(block.OfText.Text)
		}
	}

	require.LessOrEqual(t, tokens.Part(res), 100)
	require.LessOrEqual(t, textBytes, 100*4)
	require.Positive(t, toolimage.CountLive(res.Attachments))
}

func TestGeminiFiltersBeforeAttachmentLimit(t *testing.T) {
	t.Parallel()

	prov, err := google.NewProvider(t.Context(), "fake")
	require.NoError(t, err)
	model, err := prov.NewModel(google.ModelGemini3FlashPreview)
	require.NoError(t, err)
	a, err := New("test", "test", model, WithToolAttachments(ToolAttachmentsConfig{MaxPerRequest: 1}))
	require.NoError(t, err)
	res := attachmentResult(t, "test", 1)
	res.Attachments = append([]llm.Attachment{{Name: "first.gif", MIMEType: "image/gif", Data: toolimagetest.GIF(2, 2)}}, res.Attachments...)
	p := a.collectAttachments(res)
	ms := a.sentHistory([]llm.Message{llm.NewMessage(llm.RoleUser, p)})
	wire, _, err := google.NewRequestMapper(&google.Config{ModelName: google.ModelGemini3FlashPreview}).ToProvider(&llm.Request{Messages: ms})
	require.NoError(t, err)

	fr := wire[0].Parts[0].FunctionResponse

	require.Len(t, fr.Parts, 1, "the eligible PNG should occupy the one slot")
	require.Equal(t, "image/png", fr.Parts[0].InlineData.MIMEType)
}

func TestRegistryValidatesBeforeSheddingImages(t *testing.T) {
	t.Parallel()

	data := []llm.Attachment{{Name: "damaged", MIMEType: "image/png", Data: []byte("\x89PNG\r\n\x1a\n")}, testPNG(t, "ok.png", 100, 100)}
	a := newVisionAgent(t)
	res := a.collectAttachments(executePictureBatch(t, data, 1000))

	require.Len(t, res.Attachments, 2)
	require.Equal(t, llm.OmissionDamaged, res.Attachments[0].Omitted)
	require.True(t, res.Attachments[1].HasData())
}

func TestBedrockReplayAfterAttachmentEviction(t *testing.T) {
	t.Parallel()

	prov, err := bedrock.NewProvider(t.Context(), bedrock.WithAWSConfig(aws.Config{Region: "us-east-1"}))
	require.NoError(t, err)
	model, err := prov.NewModel(bedrock.ModelClaudeFable52Global)
	require.NoError(t, err)
	a, err := New("test", "test", model)
	require.NoError(t, err)

	msgs := []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("check page"))}
	b := bedrock.NewRequestMapper(&bedrock.Config{APIModelID: bedrock.ModelClaudeFable52Global})
	tools := []llm.ToolDefinition{{Name: "page", Description: "d", Parameters: json.RawMessage(`{"type":"object"}`)}}

	for i := range 21 {
		id := strconv.Itoa(i)
		msgs = append(msgs,
			llm.NewMessage(llm.RoleAssistant,
				&llm.ReasoningPart{Text: "reasoning", Signature: "sig" + id},
				llm.NewToolRequestPart(id, "page", json.RawMessage("{}"))),
			llm.NewMessage(llm.RoleUser, attachmentResult(t, id, 1)),
		)

		if i < 19 {
			continue
		}

		input, err := b.ToConverseInput(&llm.Request{Messages: a.sentHistory(msgs), Tools: tools})
		require.NoError(t, err)
		require.IsType(t, &types.ContentBlockMemberReasoningContent{}, input.Messages[1].Content[0])

		if i == 19 {
			require.IsType(t, &types.ContentBlockMemberReasoningContent{}, input.Messages[3].Content[0])
		} else {
			require.IsType(t, &types.ContentBlockMemberToolUse{}, input.Messages[3].Content[0])
			require.Len(t, msgs[3].Content, 2)
		}
	}
}

func TestNormalizeEmptyAndOmittedAttachments(t *testing.T) {
	t.Parallel()

	a := &LLMAgent{config: &config{toolAttachments: ToolAttachmentsConfig{Disabled: true}}}
	for _, att := range []llm.Attachment{{Name: "no data"}, {Name: "omitted with data", Omitted: llm.OmissionNotPersisted, Data: []byte("image")}} {
		res := a.collectAttachments(&llm.ToolResponsePart{Attachments: []llm.Attachment{att}})

		require.NotEmpty(t, res.Attachments[0].Omitted)
		require.Empty(t, res.Attachments[0].Data)
	}
}

func TestNamedAttachmentsReachModel(t *testing.T) {
	t.Parallel()

	p := attachmentResult(t, "test", 2)
	p.Attachments[0].Name = "before.png"
	p.Attachments[1].Name = "after.png"
	req, err := anthropic.NewRequestMapper(&anthropic.Config{ModelName: anthropic.ModelClaudeSonnet55, MaxTokens: 1024}).ToProvider(&llm.Request{Messages: []llm.Message{llm.NewMessage(llm.RoleUser, p)}})
	require.NoError(t, err)
	body, err := json.Marshal(req.Messages)
	require.NoError(t, err)

	require.Contains(t, string(body), "before.png")
	require.Contains(t, string(body), "after.png")
}

func TestBedrockVisionWithoutToolImageSupport(t *testing.T) {
	t.Parallel()
	prov, err := bedrock.NewProvider(t.Context(), bedrock.WithAWSConfig(aws.Config{Region: "us-east-1"}))
	require.NoError(t, err)
	model, err := prov.NewModel(bedrock.ModelMistralLarge3)
	require.NoError(t, err)
	require.True(t, model.Capabilities().Vision)
	a, err := New("pictures", "test", model)
	require.NoError(t, err)
	part := attachmentResult(t, "call", 1)
	require.Empty(t, a.collectAttachments(part).Attachments[0].Data)
	msgs := []llm.Message{llm.NewMessage(llm.RoleUser, part)}
	require.Zero(t, countToolAttachments(a.sentHistory(msgs)))
	require.Equal(t, 1, countToolAttachments(msgs))
}

func TestSignedReasoningOnSessionReloadAndCompaction(t *testing.T) {
	t.Parallel()
	prov, err := bedrock.NewProvider(t.Context(), bedrock.WithAWSConfig(aws.Config{Region: "us-east-1"}))
	require.NoError(t, err)
	model, err := prov.NewModel(bedrock.ModelClaudeFable52Global)
	require.NoError(t, err)
	a, err := New("pictures", "test", model, WithCompaction(CompactionConfig{}))
	require.NoError(t, err)
	p := attachmentResult(t, "1", 1)
	p.Attachments[0] = testPNG(t, "large", 1000, 750)
	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("check page")),
		llm.NewMessage(llm.RoleAssistant, &llm.ReasoningPart{Signature: "before"}, llm.NewToolRequestPart("1", "page", json.RawMessage("{}"))),
		llm.NewMessage(llm.RoleUser, p),
		llm.NewMessage(llm.RoleAssistant, &llm.ReasoningPart{Signature: "after"}, llm.NewTextPart("done")),
	}
	b, err := json.Marshal(msgs)
	require.NoError(t, err)
	var restored []llm.Message
	require.NoError(t, json.Unmarshal(b, &restored))
	resumed := a.resumeHistory(restored)
	require.Len(t, resumed[1].Content, 2)
	require.Len(t, resumed[3].Content, 1)
	require.IsType(t, &llm.TextPart{}, resumed[3].Content[0])

	// Reasoning generated against the restored history survives later reloads.
	b, err = json.Marshal(append(resumed,
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("and now?")),
		llm.NewMessage(llm.RoleAssistant, &llm.ReasoningPart{Signature: "after reload"}, llm.NewTextPart("same"))))
	require.NoError(t, err)

	var again []llm.Message
	require.NoError(t, json.Unmarshal(b, &again))
	require.Equal(t, again, a.resumeHistory(again))
	require.Len(t, again[5].Content, 2)

	sess := &session.State{Messages: msgs}
	stats, reduced := a.reduceAfterOverflow(sess, 0)
	require.True(t, reduced)
	require.Equal(t, 1, stats.droppedAttachments)
	require.Len(t, sess.Messages[1].Content, 2)
	require.Len(t, sess.Messages[3].Content, 1)
	require.Equal(t, tokens.History(sess.Messages), stats.afterTokens)
	require.Len(t, msgs[3].Content, 2)
}
