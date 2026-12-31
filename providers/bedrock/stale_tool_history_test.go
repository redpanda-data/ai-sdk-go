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
	"context"
	"encoding/json"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/agent"
	"github.com/redpanda-data/ai-sdk-go/agent/llmagent"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/store/session"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

// TestToConverseInput_StaleToolHistoryWithoutToolConfig is the Bedrock parity
// regression for the toolConfig-vs-history mismatch: Bedrock's Converse API
// rejects a request whose messages contain toolUse/toolResult blocks unless
// toolConfig is set on that same request, even when the current turn has no
// tools to offer — e.g. a tool used earlier in the conversation has since
// been removed from the agent. The mapper must flatten those blocks to text
// instead of sending a request Bedrock will reject, mirroring langchain-aws's
// fix for the same constraint (PR #595).
func TestToConverseInput_StaleToolHistoryWithoutToolConfig(t *testing.T) {
	t.Parallel()

	p, err := NewProvider(context.Background(), WithAWSConfig(aws.Config{Region: "us-east-1"}), WithCachingDisabled())
	require.NoError(t, err)

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok, "NewModel must return *Model")

	req := &llm.Request{
		Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("what's the weather in Berlin?")}},
			{Role: llm.RoleAssistant, Content: []llm.Part{
				llm.NewToolRequestPart("call_1", "get_weather", json.RawMessage(`{"city":"Berlin"}`)),
			}},
			{Role: llm.RoleUser, Content: []llm.Part{
				llm.NewToolResponsePart("call_1", "get_weather", json.RawMessage(`{"tempC":18}`), false),
			}},
		},
		// No Tools: get_weather has since been removed from the agent.
	}

	input, err := m.requestMapper.ToConverseInput(req)
	require.NoError(t, err)

	assert.Nil(t, input.ToolConfig, "toolConfig must stay unset when the current turn has no tools")

	for _, msg := range input.Messages {
		for _, block := range msg.Content {
			_, isToolUse := block.(*types.ContentBlockMemberToolUse)
			_, isToolResult := block.(*types.ContentBlockMemberToolResult)
			assert.False(t, isToolUse || isToolResult, "tool blocks must be flattened to text when toolConfig is absent")
		}
	}

	assistant := input.Messages[1]
	require.Len(t, assistant.Content, 1)
	toolUseText, ok := assistant.Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, `[Called get_weather with parameters: {"city":"Berlin"}]`, toolUseText.Value)

	toolResultMsg := input.Messages[2]
	require.Len(t, toolResultMsg.Content, 1)
	toolResultText, ok := toolResultMsg.Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, `[Tool output: {"tempC":18}]`, toolResultText.Value)
}

// TestToConverseInput_StaleToolHistoryWithCachingEnabled proves the
// flattening still works under Bedrock's default configuration (prompt
// caching on): the CachePointBlock a caching provider appends to the last
// message must survive alongside the flattened text, not get lost or choke
// the conversion.
func TestToConverseInput_StaleToolHistoryWithCachingEnabled(t *testing.T) {
	t.Parallel()

	p, err := NewProvider(context.Background(), WithAWSConfig(aws.Config{Region: "us-east-1"}))
	require.NoError(t, err)
	require.True(t, p.enableCaching, "test relies on default caching to exercise cache-point interaction")

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok, "NewModel must return *Model")

	req := &llm.Request{
		Messages: []llm.Message{
			{Role: llm.RoleAssistant, Content: []llm.Part{
				llm.NewToolRequestPart("call_1", "get_weather", json.RawMessage(`{"city":"Berlin"}`)),
			}},
			{Role: llm.RoleUser, Content: []llm.Part{
				llm.NewToolResponsePart("call_1", "get_weather", json.RawMessage(`{"tempC":18}`), false),
			}},
		},
		// No Tools: get_weather has since been removed from the agent.
	}

	input, err := m.requestMapper.ToConverseInput(req)
	require.NoError(t, err)
	assert.Nil(t, input.ToolConfig)

	last := input.Messages[len(input.Messages)-1]
	require.Len(t, last.Content, 2, "flattened text block plus the cache point")

	toolResultText, ok := last.Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok, "first block must be the flattened text, not the cache point")
	assert.Equal(t, `[Tool output: {"tempC":18}]`, toolResultText.Value)

	_, ok = last.Content[1].(*types.ContentBlockMemberCachePoint)
	assert.True(t, ok, "cache point must still be appended after flattening")
}

// TestConvertToolBlocksToText_MixedContentInSameMessage proves flattening
// only touches ToolUse blocks: a text block and a reasoning block sharing a
// message with a stale ToolRequestPart must pass through untouched, in
// their original order.
func TestConvertToolBlocksToText_MixedContentInSameMessage(t *testing.T) {
	t.Parallel()

	p, err := NewProvider(context.Background(), WithAWSConfig(aws.Config{Region: "us-east-1"}), WithCachingDisabled())
	require.NoError(t, err)

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok, "NewModel must return *Model")

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleAssistant,
				&llm.ReasoningPart{Text: "thinking about the weather", Signature: "sig"},
				llm.NewTextPart("Let me check that."),
				llm.NewToolRequestPart("call_1", "get_weather", json.RawMessage(`{"city":"Berlin"}`)),
			),
		},
		// No Tools: get_weather has since been removed from the agent.
	}

	input, err := m.requestMapper.ToConverseInput(req)
	require.NoError(t, err)
	require.Len(t, input.Messages, 1)
	require.Len(t, input.Messages[0].Content, 3)

	_, ok = input.Messages[0].Content[0].(*types.ContentBlockMemberReasoningContent)
	assert.True(t, ok, "reasoning block must pass through untouched")

	textBlock, ok := input.Messages[0].Content[1].(*types.ContentBlockMemberText)
	require.True(t, ok, "existing text block must pass through untouched")
	assert.Equal(t, "Let me check that.", textBlock.Value)

	flattened, ok := input.Messages[0].Content[2].(*types.ContentBlockMemberText)
	require.True(t, ok, "tool_use block must be flattened to text")
	assert.Equal(t, `[Called get_weather with parameters: {"city":"Berlin"}]`, flattened.Value)
}

// TestConvertToolBlocksToText_ToolResultJSONContent covers the JSON-content
// branch of a ToolResult block, which llm.ToolResponsePart never produces
// itself but the Bedrock content-block union still allows.
func TestConvertToolBlocksToText_ToolResultJSONContent(t *testing.T) {
	t.Parallel()

	messages := []types.Message{
		{
			Role: types.ConversationRoleUser,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberToolResult{
					Value: types.ToolResultBlock{
						ToolUseId: aws.String("call_1"),
						Content: []types.ToolResultContentBlock{
							&types.ToolResultContentBlockMemberJson{
								Value: document.NewLazyDocument(map[string]any{"tempC": 18}),
							},
						},
					},
				},
			},
		},
	}

	converted := convertToolBlocksToText(messages)

	require.Len(t, converted, 1)
	require.Len(t, converted[0].Content, 1)
	text, ok := converted[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, `[Tool output: {"tempC":18}]`, text.Value)
}

// TestToConverseInput_ToolHistoryPreservedWithToolConfig proves the
// flattening only kicks in when toolConfig would otherwise be absent: with a
// live tool list, historical tool blocks must round-trip untouched.
func TestToConverseInput_ToolHistoryPreservedWithToolConfig(t *testing.T) {
	t.Parallel()

	p, err := NewProvider(context.Background(), WithAWSConfig(aws.Config{Region: "us-east-1"}), WithCachingDisabled())
	require.NoError(t, err)

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok, "NewModel must return *Model")

	req := &llm.Request{
		Messages: []llm.Message{
			{Role: llm.RoleAssistant, Content: []llm.Part{
				llm.NewToolRequestPart("call_1", "get_weather", json.RawMessage(`{"city":"Berlin"}`)),
			}},
			{Role: llm.RoleUser, Content: []llm.Part{
				llm.NewToolResponsePart("call_1", "get_weather", json.RawMessage(`{"tempC":18}`), false),
			}},
		},
		Tools: []llm.ToolDefinition{
			{Name: "get_weather", Description: "Get the weather", Parameters: json.RawMessage(`{"type":"object"}`)},
		},
	}

	input, err := m.requestMapper.ToConverseInput(req)
	require.NoError(t, err)
	require.NotNil(t, input.ToolConfig)

	assistant := input.Messages[0]
	require.Len(t, assistant.Content, 1)
	_, ok = assistant.Content[0].(*types.ContentBlockMemberToolUse)
	assert.True(t, ok, "tool blocks must stay structured when toolConfig is present")

	toolResultMsg := input.Messages[1]
	require.Len(t, toolResultMsg.Content, 1)
	_, ok = toolResultMsg.Content[0].(*types.ContentBlockMemberToolResult)
	assert.True(t, ok, "tool blocks must stay structured when toolConfig is present")
}

// TestConvertToolBlocksToText_NoParameters covers the falsy-parameters branch:
// a ToolUse block with an empty input map renders without a "with
// parameters" clause.
func TestConvertToolBlocksToText_NoParameters(t *testing.T) {
	t.Parallel()

	messages := []types.Message{
		{
			Role: types.ConversationRoleAssistant,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberToolUse{
					Value: types.ToolUseBlock{
						ToolUseId: aws.String("call_1"),
						Name:      aws.String("ping"),
						Input:     document.NewLazyDocument(map[string]any{}),
					},
				},
			},
		},
	}

	converted := convertToolBlocksToText(messages)

	require.Len(t, converted, 1)
	require.Len(t, converted[0].Content, 1)
	text, ok := converted[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, "[Called ping]", text.Value)
}

// TestConvertToolBlocksToText_EmptyToolResultBecomesPlaceholder covers the
// empty-result branch: a ToolResult block with no representable content
// must still render as a block, not be dropped. A void tool result is a
// message's only content in practice (mapUserMessage never mixes a
// ToolResponsePart with anything else), so dropping it would leave the
// message with zero content blocks — exactly what Bedrock rejects.
func TestConvertToolBlocksToText_EmptyToolResultBecomesPlaceholder(t *testing.T) {
	t.Parallel()

	messages := []types.Message{
		{
			Role: types.ConversationRoleUser,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberToolResult{
					Value: types.ToolResultBlock{
						ToolUseId: aws.String("call_1"),
						Content:   []types.ToolResultContentBlock{},
					},
				},
			},
		},
	}

	converted := convertToolBlocksToText(messages)

	require.Len(t, converted, 1)
	require.Len(t, converted[0].Content, 1)
	text, ok := converted[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, "[Tool output: (empty)]", text.Value)
}

// TestConvertToolBlocksToText_ErrorStatusIsMarked proves a failed tool call
// renders distinguishably from a successful one, rather than both flattening
// to an identical "[Tool output: ...]" string.
func TestConvertToolBlocksToText_ErrorStatusIsMarked(t *testing.T) {
	t.Parallel()

	messages := []types.Message{
		{
			Role: types.ConversationRoleUser,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberToolResult{
					Value: types.ToolResultBlock{
						ToolUseId: aws.String("call_1"),
						Status:    types.ToolResultStatusError,
						Content: []types.ToolResultContentBlock{
							&types.ToolResultContentBlockMemberText{Value: `{"error":"rate limited"}`},
						},
					},
				},
			},
		},
	}

	converted := convertToolBlocksToText(messages)

	require.Len(t, converted, 1)
	require.Len(t, converted[0].Content, 1)
	text, ok := converted[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, `[Tool error: {"error":"rate limited"}]`, text.Value)
}

// TestToConverseInput_EmptyToolResultWithCachingDoesNotProduceInvalidMessage
// is the regression for a real bug found in review: dropping an empty
// ToolResult left a content-less message when it was a turn's only block,
// and with caching on (the Bedrock default) the last message flattened down
// to a cachePoint-only block — both forms Bedrock rejects. A void tool
// result (Result == nil, e.g. from a tool with no return value) must still
// produce a real block.
func TestToConverseInput_EmptyToolResultWithCachingDoesNotProduceInvalidMessage(t *testing.T) {
	t.Parallel()

	p, err := NewProvider(context.Background(), WithAWSConfig(aws.Config{Region: "us-east-1"}))
	require.NoError(t, err)
	require.True(t, p.enableCaching, "test relies on default caching to exercise cache-point interaction")

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok, "NewModel must return *Model")

	req := &llm.Request{
		Messages: []llm.Message{
			{Role: llm.RoleAssistant, Content: []llm.Part{
				llm.NewToolRequestPart("call_1", "ping", json.RawMessage(`{}`)),
			}},
			{Role: llm.RoleUser, Content: []llm.Part{
				llm.NewToolResponsePart("call_1", "ping", nil, false),
			}},
		},
		// No Tools: ping has since been removed from the agent.
	}

	input, err := m.requestMapper.ToConverseInput(req)
	require.NoError(t, err)
	assert.Nil(t, input.ToolConfig)

	last := input.Messages[len(input.Messages)-1]
	require.Len(t, last.Content, 2, "placeholder text block plus the cache point")

	text, ok := last.Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok, "first block must be real text, not the cache point")
	assert.Equal(t, "[Tool output: (empty)]", text.Value)

	_, ok = last.Content[1].(*types.ContentBlockMemberCachePoint)
	assert.True(t, ok, "cache point must still be appended after flattening")
}

// An agent loses its only tools between two messages of one chat and later gets
// them back, as in INC-3127: the MCP server refused the user until they signed
// in again.
func TestAgent_ChatContinuesWhileToolsComeAndGo(t *testing.T) {
	t.Parallel()

	const toolName = "servicenow__get_incident"

	dropBlock := `{"thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}},` +
		`"anthropic_beta":["thinking-binding-controls-2026-08-01"]}`

	for modelName, wantFields := range map[string]string{
		ModelClaudeSonnet5Global:  "",
		ModelClaudeSonnet55Global: dropBlock,
	} {
		t.Run(modelName, func(t *testing.T) {
			t.Parallel()

			toolCall := encodeStream(t,
				streamEvent{"messageStart", `{"role":"assistant"}`},
				streamEvent{"contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"I should look it up."}}}`},
				streamEvent{"contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"sig"}}}`},
				streamEvent{"contentBlockStop", `{"contentBlockIndex":0}`},
				streamEvent{"contentBlockStart", `{"contentBlockIndex":1,"start":{"toolUse":{"toolUseId":"call-0001","name":"` + toolName + `"}}}`},
				streamEvent{"contentBlockDelta", `{"contentBlockIndex":1,"delta":{"toolUse":{"input":"{\"number\":\"INC1\"}"}}}`},
				streamEvent{"contentBlockStop", `{"contentBlockIndex":1}`},
				streamEvent{"messageStop", `{"stopReason":"tool_use"}`},
				streamEvent{"metadata", usageEvent},
			)
			peer := newBedrockPeer(t, toolCall, textReply(t))

			registry := tool.NewRegistry(tool.RegistryConfig{})
			require.NoError(t, registry.Register(&echoTool{name: toolName}))

			model := newTestModel(t, modelName, WithAWSConfig(testAWSConfig(peer.srv.URL)))
			ag, err := llmagent.New("it-assist", "You are IT Assist.", model, llmagent.WithTools(registry))
			require.NoError(t, err)

			sess := &session.State{
				ID:       "sess-1",
				Messages: []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("Look up INC1."))},
			}
			require.Equal(t, agent.FinishReasonStop, runAgent(t, ag, sess).FinishReason)

			require.NoError(t, registry.Unregister(toolName))

			sess.Messages = append(sess.Messages, llm.NewMessage(llm.RoleUser, llm.NewTextPart("Any update?")))
			require.Equal(t, agent.FinishReasonStop, runAgent(t, ag, sess).FinishReason)

			require.NoError(t, registry.Register(&echoTool{name: toolName}))

			sess.Messages = append(sess.Messages, llm.NewMessage(llm.RoleUser, llm.NewTextPart("And now?")))
			require.Equal(t, agent.FinishReasonStop, runAgent(t, ag, sess).FinishReason)

			peer.mu.Lock()
			defer peer.mu.Unlock()

			require.Zero(t, peer.rejected)
			require.Len(t, peer.requests, 4)

			withoutTools := peer.requests[2]

			for _, withTools := range []converseRequest{peer.requests[1], peer.requests[3]} {
				assert.NotNil(t, withTools.Messages[1].Content[1].ToolUse, "blocks stay structured while the agent has the tool")
				assert.NotNil(t, withTools.Messages[2].Content[0].ToolResult)

				for _, block := range withTools.System {
					assert.NotEqual(t, toolsUnavailableNote, block.Text)
				}
			}

			assert.Equal(t, toolsUnavailableNote, withoutTools.System[len(withoutTools.System)-1].Text)
			assert.Equal(t, `[Called servicenow__get_incident with parameters: {"number":"INC1"}]`, withoutTools.Messages[1].Content[1].Text)
			assert.Equal(t, `[Tool output: {"ok":true}]`, withoutTools.Messages[2].Content[0].Text)

			for _, req := range peer.requests {
				if wantFields == "" {
					assert.Empty(t, req.AdditionalModelRequestFields)
				} else {
					assert.JSONEq(t, wantFields, string(req.AdditionalModelRequestFields))
				}
			}
		})
	}
}

// The binding joins the configured thinking fields instead of replacing them.
func TestThinkingBlockBinding_KeepsConfiguredThinking(t *testing.T) {
	t.Parallel()

	p, err := NewProvider(context.Background(), WithAWSConfig(aws.Config{Region: "us-east-1"}))
	require.NoError(t, err)

	model, err := p.NewModel(ModelClaudeSonnet55Global, WithReasoningEffort(ReasoningEffortHigh))
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok)

	input, err := m.requestMapper.ToConverseInput(&llm.Request{Messages: []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("hi")),
	}})
	require.NoError(t, err)

	assert.JSONEq(t, `{
		"thinking":{"type":"adaptive","display":"summarized","block_binding":{"prefix_mismatch_behavior":"drop_block"}},
		"output_config":{"effort":"high"},
		"anthropic_beta":["thinking-binding-controls-2026-08-01"]
	}`, string(marshalDocument(input.AdditionalModelRequestFields)))
}

func TestStaleToolHistory_KeepsImages(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	resp.Attachments = []llm.Attachment{
		{Name: "kept.png", MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)},
		{Name: "bad.bmp", MIMEType: "image/bmp", Data: []byte("bmp")},
	}

	input, err := newMapper(t).ToConverseInput(&llm.Request{Messages: []llm.Message{
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("call_1", "read_page", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, resp),
	}})
	require.NoError(t, err)

	content := input.Messages[1].Content
	require.Len(t, content, 3)

	text, ok := content[0].(*types.ContentBlockMemberText)
	require.True(t, ok, "%T", content[0])
	assert.Equal(t, `[Tool output: {"text":"page"}
[image 1: "kept.png"]
[attachment "bad.bmp" (image/bmp) could not be shown to this model]]`, text.Value)

	img, ok := content[1].(*types.ContentBlockMemberImage)
	require.True(t, ok, "%T", content[1])
	assert.Equal(t, types.ImageFormatPng, img.Value.Format)
	assert.Equal(t, &types.ImageSourceMemberBytes{Value: resp.Attachments[0].Data}, img.Value.Source)

	assert.IsType(t, &types.ContentBlockMemberCachePoint{}, content[2])
}
