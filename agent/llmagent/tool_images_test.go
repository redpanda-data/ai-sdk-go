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
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/agent"
	"github.com/redpanda-data/ai-sdk-go/agent/llmagent/internal/tokens"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/llm/fakellm"
	"github.com/redpanda-data/ai-sdk-go/store/session"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

func visionCaps() llm.ModelCapabilities {
	return llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}
}

func testPNG(t *testing.T, name string, width, height int) llm.Attachment {
	t.Helper()

	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, image.NewGray(image.Rect(0, 0, width, height))))

	return llm.Attachment{Name: name, MIMEType: "image/png", Data: buf.Bytes()}
}

func attachmentResult(t *testing.T, id string, count int) *llm.ToolResponsePart {
	t.Helper()

	part := &llm.ToolResponsePart{ID: id, Name: "page", Result: json.RawMessage(`{"page":"` + id + `"}`)}
	for i := range count {
		part.Attachments = append(part.Attachments, testPNG(t, fmt.Sprintf("%s-%d.png", id, i+1), 10, 10))
	}

	return part
}

type pictureTool struct{ calls int }

func (*pictureTool) Definition() llm.ToolDefinition {
	return llm.ToolDefinition{Name: "page", Description: "Reads a page.", Parameters: json.RawMessage(`{"type":"object"}`)}
}

func (*pictureTool) Execute(context.Context, json.RawMessage) (json.RawMessage, error) {
	return json.RawMessage(`{}`), nil
}

func (p *pictureTool) ExecuteResult(context.Context, json.RawMessage) (tool.Result, error) {
	p.calls++

	return tool.Result{
		Output: json.RawMessage(`{"page":` + strings.Repeat("1", p.calls) + `}`),
		Attachments: []llm.Attachment{
			{Name: fmt.Sprintf("page-%d.png", p.calls), MIMEType: "image/png", Data: toolimagetest.PNG(10, 10)},
		},
	}, nil
}

func TestToolAttachmentsConfigValidate(t *testing.T) {
	t.Parallel()

	assert.NoError(t, ToolAttachmentsConfig{}.Validate())
	assert.NoError(t, ToolAttachmentsConfig{Disabled: true}.Validate())
	assert.NoError(t, ToolAttachmentsConfig{MaxPerRequest: 5}.Validate())
	require.Error(t, ToolAttachmentsConfig{MaxPerRequest: -1}.Validate())

	model := fakellm.NewFakeModel(fakellm.WithCapabilities(visionCaps()))
	_, err := New("bad", "Prompt.", model, WithToolAttachments(ToolAttachmentsConfig{MaxPerRequest: -1}))
	require.Error(t, err)
}

func TestToolAttachmentsPreservePromptPrefixAcrossTurnsWithSignedReasoning(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	model := fakellm.NewFakeModel(fakellm.WithCapabilities(visionCaps()))

	for call := 1; call <= 4; call++ {
		turn := call
		model.When(fakellm.CallNumber(turn)).ThenRespondWith(func(*llm.Request, *fakellm.CallContext) (*llm.Response, error) {
			return &llm.Response{
				Message: llm.NewMessage(
					llm.RoleAssistant,
					&llm.ReasoningPart{Text: fmt.Sprintf("thinking turn %d", turn), Signature: fmt.Sprintf("sig-%d", turn)},
					llm.NewToolRequestPart(fmt.Sprintf("call_%d", turn), "page", json.RawMessage(`{}`)),
				),
				FinishReason: llm.FinishReasonToolCalls,
			}, nil
		})
	}

	model.When(fakellm.CallNumber(5)).ThenRespondText("done")

	ag, err := New("pictures", "Read pages.", model, WithTools(registry), WithMaxTurns(6))
	require.NoError(t, err)

	sess := &session.State{ID: "pictures", Messages: []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("read four pages"))}}
	for _, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)
	}

	calls := model.Calls()
	require.Len(t, calls, 5)

	// Every earlier message (including earlier screenshots and signed reasoning
	// blocks) must stay byte-identical as a prefix of each subsequent request so
	// prompt caching grows uninterrupted and signed thinking stays valid.
	for i := 1; i < len(calls); i++ {
		prev := calls[i-1].Request.Messages
		curr := calls[i].Request.Messages
		require.Greater(t, len(curr), len(prev))
		assert.Equal(t, prev, curr[:len(prev)], "request %d mutated prefix of request %d", i+1, i)
	}

	// All four screenshots survive in the final request.
	assert.Equal(t, 4, countToolAttachments(calls[4].Request.Messages))
}

func TestToolAttachmentsMaxPerRequestLimitsRequests(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	model := fakellm.NewFakeModel(fakellm.WithCapabilities(visionCaps()))
	model.When(fakellm.CallNumber(4)).ThenRespondText("done")
	model.When(fakellm.Any()).ThenRespondWithToolCall("page", map[string]any{})

	ag, err := New("pictures", "Read pages.", model,
		WithTools(registry),
		WithToolAttachments(ToolAttachmentsConfig{MaxPerRequest: 2}),
		WithMaxTurns(5),
	)
	require.NoError(t, err)

	sess := &session.State{ID: "pictures", Messages: []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("read three pages"))}}
	evicted := 0

	for evt, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)

		if status, ok := evt.(agent.StatusEvent); ok {
			evicted += status.EvictedAttachments
		}
	}

	calls := model.Calls()
	require.Len(t, calls, 4)

	var sentLive, sentOmitted []int

	for _, msg := range calls[3].Request.Messages {
		for _, resp := range msg.ToolResponses() {
			sentLive = append(sentLive, toolimage.CountLive(resp.Attachments))
			sentOmitted = append(sentOmitted, toolimage.CountOmitted(resp.Attachments))
		}
	}

	// The third image does not fit, so the older ones shrink to half the limit.
	assert.Equal(t, []int{0, 0, 1}, sentLive)
	assert.Equal(t, []int{1, 1, 0}, sentOmitted)

	// The same budget bounds retained bytes even with compaction off.
	assert.Equal(t, 1, countToolAttachments(sess.Messages))
	assert.Equal(t, 2, evicted, "evictions are reported")
}

func TestToolAttachmentLimitKeepsPromptPrefixOnMostTurns(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	model := fakellm.NewFakeModel(fakellm.WithCapabilities(visionCaps()))
	model.When(fakellm.CallNumber(31)).ThenRespondText("done")
	model.When(fakellm.Any()).ThenRespondWithToolCall("page", map[string]any{})

	ag, err := New("pictures", "Read pages.", model,
		WithTools(registry),
		WithToolAttachments(ToolAttachmentsConfig{MaxPerRequest: 10}),
		WithMaxTurns(40),
	)
	require.NoError(t, err)

	sess := &session.State{ID: "pictures", Messages: []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("read thirty pages"))}}
	for _, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)
	}

	calls := model.Calls()
	require.Len(t, calls, 31)

	var rewrites []int

	for i := 1; i < len(calls); i++ {
		prev, curr := calls[i-1].Request.Messages, calls[i].Request.Messages
		assert.LessOrEqual(t, countToolAttachments(curr), 10)

		if !assert.ObjectsAreEqual(prev, curr[:len(prev)]) {
			rewrites = append(rewrites, i)
		}
	}

	// Results 11, 17, 23 and 29 overflow ten images and leave five.
	assert.Equal(t, []int{11, 17, 23, 29}, rewrites)
}

func TestToolAttachmentLimitKeepsUnreadImages(t *testing.T) {
	t.Parallel()

	a := newVisionAgent(t)
	a.config.toolAttachments.MaxPerRequest = 4

	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("compare")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("a", "page", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, attachmentResult(t, "a", 2)),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("b", "page", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, attachmentResult(t, "b", 4)),
	}

	stored := a.storedHistory(msgs)

	assert.Zero(t, countToolAttachments(stored[2:3]))
	assert.Equal(t, 4, countToolAttachments(stored[4:]), "the batch must not take images the model has not seen")
	assert.Equal(t, 6, countToolAttachments(msgs), "the input is not modified")
	assert.Equal(t, stored, a.storedHistory(stored), "a second pass changes nothing")
}

func TestTextOnlyModelKeepsStoredImages(t *testing.T) {
	t.Parallel()

	model := fakellm.NewFakeModel()
	model.When(fakellm.Any()).ThenRespondText("ok")

	ag, err := New("text-only", "Answer.", model)
	require.NoError(t, err)

	sess := &session.State{ID: "shared", Messages: []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("read")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("a", "page", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, attachmentResult(t, "a", 1)),
		llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("done")),
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("summarize")),
	}}
	for _, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)
	}

	calls := model.Calls()
	require.Len(t, calls, 1)
	assert.Zero(t, countToolAttachments(calls[0].Request.Messages))
	assert.Equal(t, 1, countToolAttachments(sess.Messages), "a vision model can still continue the session")
}

func TestNonVisionModelDropsAttachmentsAndDoesNotOvercountTokens(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	// Default fake model has Vision: false.
	model := fakellm.NewFakeModel(fakellm.WithContextWindow(12_000))
	model.When(fakellm.CallNumber(2)).ThenRespondText("done")
	model.When(fakellm.Any()).ThenRespondWithToolCall("page", map[string]any{})

	ag, err := New("text-only", "Read pages.", model,
		WithTools(registry),
		WithCompaction(CompactionConfig{}),
		WithMaxTurns(4),
	)
	require.NoError(t, err)

	// Pre-populate history with large screenshots that would trigger compaction
	// (5 * 4784 = 23,920 tokens > 12,000 window) if counted on a non-vision model.
	msgs := make([]llm.Message, 0, 11)
	msgs = append(msgs, llm.NewMessage(llm.RoleUser, llm.NewTextPart("analyze")))

	for i := range 5 {
		id := fmt.Sprintf("old_%d", i)
		part := &llm.ToolResponsePart{
			ID:          id,
			Name:        "page",
			Result:      json.RawMessage(`{"summary":"small text"}`),
			Attachments: []llm.Attachment{testPNG(t, fmt.Sprintf("shot-%d.png", i), 2576, 2576)},
		}
		msgs = append(msgs,
			llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart(id, "page", json.RawMessage(`{}`))),
			llm.NewMessage(llm.RoleUser, part),
		)
	}

	sess := &session.State{ID: "text-only", Messages: msgs}
	compacted := false

	for evt, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)

		if _, ok := evt.(agent.CompactionEvent); ok {
			compacted = true
		}
	}

	assert.False(t, compacted, "non-vision model must not count dropped image tokens toward compaction")

	// The freshly collected result had its image omitted immediately with ReasonNoVision.
	lastToolMsg := sess.Messages[len(sess.Messages)-2]
	resps := lastToolMsg.ToolResponses()
	require.Len(t, resps, 1)
	require.Len(t, resps[0].Attachments, 1)
	assert.NotEmpty(t, resps[0].Attachments[0].Omitted)
	assert.Equal(t, llm.OmissionNoVision, resps[0].Attachments[0].Omitted)
	assert.Empty(t, resps[0].Attachments[0].Data)

	// No request ever carried live image bytes.
	for _, call := range model.Calls() {
		assert.Zero(t, countToolAttachments(call.Request.Messages))
	}
}

func TestAttachmentTokens(t *testing.T) {
	t.Parallel()

	assert.Equal(t, 36*27, tokens.Attachment(testPNG(t, "a.png", 1000, 750)))
	assert.Equal(t, 92*36, tokens.Attachment(testPNG(t, "b.png", 5152, 2000)), "scaled to a 2576-pixel long edge")
	assert.Equal(t, 4784, tokens.Attachment(testPNG(t, "c.png", 2576, 2576)), "capped")
	assert.Equal(t, 1, tokens.Attachment(llm.Attachment{MIMEType: "image/webp", Data: toolimagetest.WebP()}))
	assert.Equal(t, tokens.UndecodableImage, tokens.Attachment(llm.Attachment{MIMEType: "image/webp", Data: []byte("RIFF")}))
	assert.Zero(t, tokens.Attachment(llm.Attachment{Name: "omitted.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted}))

	part := &llm.ToolResponsePart{
		Name:   "page",
		Result: json.RawMessage(`{}`),
		Attachments: []llm.Attachment{
			testPNG(t, "a.png", 1000, 750),
			testPNG(t, "b.png", 1000, 750),
		},
	}
	assert.Greater(t, tokens.Part(part), tokens.Text("page")+tokens.Text("{}")+2*36*27, "include image labels")
}

func TestCapToolResultShedsAttachmentsFirstAndPreservesIdentity(t *testing.T) {
	t.Parallel()

	part := &llm.ToolResponsePart{
		ID:     "c1",
		Name:   "page",
		Result: json.RawMessage(`{"page":1}`),
		Attachments: []llm.Attachment{
			testPNG(t, "first.png", 1000, 750),
			testPNG(t, "second.png", 1000, 750),
			testPNG(t, "third.png", 1000, 750),
			{Name: "prior.png", MIMEType: "image/png", Omitted: llm.OmissionCompacted},
		},
	}

	capped := capToolResult(part, 2_100)

	require.NotSame(t, part, capped)
	assert.JSONEq(t, `{"page":1}`, string(capped.Result), "text that fits is kept")
	require.Len(t, capped.Attachments, 4)
	assert.True(t, capped.Attachments[0].HasData())
	assert.True(t, capped.Attachments[1].HasData())
	assert.NotEmpty(t, capped.Attachments[2].Omitted)
	assert.Equal(t, "third.png", capped.Attachments[2].Name)
	assert.Equal(t, llm.OmissionTruncated, capped.Attachments[2].Omitted)
	assert.NotEmpty(t, capped.Attachments[3].Omitted)
	assert.Equal(t, llm.OmissionCompacted, capped.Attachments[3].Omitted)
	assert.Equal(t, 3, toolimage.CountLive(part.Attachments), "the input is not modified")

	large := bigResult("c2", 5_000)
	large.Attachments = []llm.Attachment{testPNG(t, "shot.png", 100, 100)}
	truncated := capToolResult(large, 1_000)

	assert.Equal(t, 0, toolimage.CountLive(truncated.Attachments))
	assert.Equal(t, 1, toolimage.CountOmitted(truncated.Attachments))
	assert.Equal(t, "shot.png", truncated.Attachments[0].Name)

	tight := capToolResult(large, 1)
	assert.Empty(t, tight.Attachments, "no room for notes alongside the minimal marker")
}

func TestCompactionEvictsAttachmentsBeforePruningText(t *testing.T) {
	t.Parallel()

	first := &llm.ToolResponsePart{
		ID:          "c1",
		Name:        "screenshot",
		Result:      json.RawMessage(`{"step":"before"}`),
		Attachments: []llm.Attachment{testPNG(t, "before.png", 2576, 2576)},
	}
	second := &llm.ToolResponsePart{
		ID:          "c2",
		Name:        "screenshot",
		Result:      json.RawMessage(`{"step":"after"}`),
		Attachments: []llm.Attachment{testPNG(t, "after.png", 2576, 2576)},
	}

	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("c1", "screenshot", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, first),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("c2", "screenshot", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, second),
		llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("reviewed both")),
	}

	// Target fits one screenshot plus all text, so only the oldest attachment
	// should be evicted — zero text results pruned, zero turns dropped.
	compacted, stats := compactMessages(msgs, 0, 5_500, keepRecentResults, minTailTurns)

	require.True(t, stats.changed())
	assert.Equal(t, 1, stats.droppedAttachments)
	assert.Zero(t, stats.prunedResults)
	assert.Zero(t, stats.droppedMessages)

	gotFirst := compacted[2].ToolResponses()[0]
	gotSecond := compacted[4].ToolResponses()[0]

	assert.JSONEq(t, `{"step":"before"}`, string(gotFirst.Result))
	require.Len(t, gotFirst.Attachments, 1)
	assert.NotEmpty(t, gotFirst.Attachments[0].Omitted)
	assert.Equal(t, "before.png", gotFirst.Attachments[0].Name)
	assert.Equal(t, llm.OmissionCompacted, gotFirst.Attachments[0].Omitted)

	assert.JSONEq(t, `{"step":"after"}`, string(gotSecond.Result))
	require.Len(t, gotSecond.Attachments, 1)
	assert.True(t, gotSecond.Attachments[0].HasData())
	assert.Equal(t, "after.png", gotSecond.Attachments[0].Name)

	// Input history is never mutated.
	assert.True(t, first.Attachments[0].HasData())
}

func TestCompactionPruneOmitsAttachments(t *testing.T) {
	t.Parallel()

	old := bigResult("c1", 5_000)
	old.Attachments = []llm.Attachment{testPNG(t, "a.png", 100, 100), testPNG(t, "b.png", 100, 100)}

	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("c1", "big", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, old),
		llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("read")),
	}

	compacted, stats := compactMessages(msgs, 0, 1_000, 0, 0)

	require.Equal(t, 1, stats.prunedResults)
	assert.Equal(t, 2, stats.droppedAttachments)

	pruned, ok := compacted[2].Content[0].(*llm.ToolResponsePart)
	require.True(t, ok)
	assert.Equal(t, 0, toolimage.CountLive(pruned.Attachments))
	assert.Equal(t, 2, toolimage.CountOmitted(pruned.Attachments))
}

func TestCompactionNeverResendsWithdrawnAttachments(t *testing.T) {
	t.Parallel()

	model := fakellm.NewFakeModel(
		fakellm.WithCapabilities(visionCaps()),
		fakellm.WithContextWindow(12_000),
	)
	ag, err := New("pictures", "Prompt.", model,
		WithCompaction(CompactionConfig{}),
		WithToolAttachments(ToolAttachmentsConfig{MaxPerRequest: 2}),
	)
	require.NoError(t, err)

	small := attachmentResult(t, "a", 1)
	bPart := bigResult("b", 5_000)
	bPart.Attachments = []llm.Attachment{testPNG(t, "b.png", 10, 10)}
	cPart := bigResult("c", 5_000)
	cPart.Attachments = []llm.Attachment{testPNG(t, "c.png", 10, 10)}

	sess := &session.State{
		ID: "s",
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")),
			llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("a", "page", json.RawMessage(`{}`))),
			llm.NewMessage(llm.RoleUser, small),
			llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("b", "big", json.RawMessage(`{}`))),
			llm.NewMessage(llm.RoleUser, bPart),
			llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("c", "big", json.RawMessage(`{}`))),
			llm.NewMessage(llm.RoleUser, cPart),
			llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("read them")),
		},
	}

	stats, fitErr := ag.ensureFits(sess, 0)
	require.NoError(t, fitErr)
	require.True(t, stats.changed())

	// After compaction runs on sentHistory (where "a" was already withdrawn by
	// MaxPerRequest: 2), "a" must remain omitted and never be resurrected.
	firstResp := sess.Messages[2].ToolResponses()[0]
	require.Len(t, firstResp.Attachments, 1)
	assert.NotEmpty(t, firstResp.Attachments[0].Omitted)
	assert.True(t, small.Attachments[0].HasData(), "input part is not modified")
}

func TestCapToolResultShedsManyAttachments(t *testing.T) {
	t.Parallel()

	part := &llm.ToolResponsePart{ID: "c1", Name: "page", Result: json.RawMessage(`{}`)}
	for i := range 50 {
		part.Attachments = append(part.Attachments, testPNG(t, fmt.Sprintf("img-%d.png", i+1), 1000, 750))
	}

	capCount := tokens.Text("page") + tokens.Text("{}") + 10*tokens.Attachment(testPNG(t, "img.png", 1000, 750))
	capped := capToolResult(part, capCount)

	assert.Equal(t, 9, toolimage.CountLive(capped.Attachments))
	assert.Equal(t, 41, toolimage.CountOmitted(capped.Attachments))
	assert.LessOrEqual(t, tokens.Part(capped), capCount)
	assert.Equal(t, 50, toolimage.CountLive(part.Attachments), "the input is not modified")
}

func TestToolAttachmentsDisabledSendsNoAttachments(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	model := fakellm.NewFakeModel(fakellm.WithCapabilities(visionCaps()))
	model.When(fakellm.CallNumber(2)).ThenRespondText("done")
	model.When(fakellm.Any()).ThenRespondWithToolCall("page", map[string]any{})

	ag, err := New("pictures", "Read pages.", model,
		WithTools(registry),
		WithToolAttachments(ToolAttachmentsConfig{Disabled: true}),
	)
	require.NoError(t, err)

	stored := attachmentResult(t, "old", 1)
	sess := &session.State{ID: "pictures", Messages: []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("read a page")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("old", "page", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, stored),
	}}

	var events []*llm.ToolResponsePart

	for evt, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)

		if resp, ok := evt.(agent.ToolResponseEvent); ok {
			events = append(events, &resp.Response)
		}
	}

	require.Len(t, events, 1)
	assert.Equal(t, 0, toolimage.CountLive(events[0].Attachments))
	assert.Equal(t, 1, toolimage.CountOmitted(events[0].Attachments))
	assert.Equal(t, llm.OmissionDisabled, events[0].Attachments[0].Omitted)

	calls := model.Calls()
	require.Len(t, calls, 2)

	for i, call := range calls {
		assert.Zero(t, countToolAttachments(call.Request.Messages), "request %d must carry no live attachments", i+1)
	}

	assert.Zero(t, countToolAttachments(sess.Messages))
}

func TestToolAttachmentsDisabledLeavesTheCapToText(t *testing.T) {
	t.Parallel()

	part := &llm.ToolResponsePart{
		ID:          "a",
		Name:        "page",
		Result:      json.RawMessage(`{"text":"short"}`),
		Attachments: []llm.Attachment{testPNG(t, "shot.png", 1000, 750)},
	}
	off := &LLMAgent{config: &config{toolAttachments: ToolAttachmentsConfig{Disabled: true}}}
	on := &LLMAgent{config: &config{}}

	capped := capToolResult(off.collectAttachments(part), tokens.Part(withoutAttachments(part, llm.OmissionDisabled)))

	assert.Equal(t, part.Result, capped.Result)
	assert.Equal(t, 1, toolimage.CountOmitted(capped.Attachments))
	assert.Equal(t, 1, toolimage.CountLive(part.Attachments), "the tool's own part is not modified")
	assert.Same(t, part, on.collectAttachments(part))
}

func TestCollectAttachmentsDropsUnsendableAndPreservesPositions(t *testing.T) {
	t.Parallel()

	good := testPNG(t, "good.png", 10, 10)
	part := &llm.ToolResponsePart{
		ID:   "a",
		Name: "page",
		Attachments: []llm.Attachment{
			testPNG(t, "wide.png", 9000, 1),
			good,
			{Name: "huge.png", MIMEType: "image/png", Data: append(testPNG(t, "", 1, 1).Data, make([]byte, 4_000_000)...)},
			{Name: "corrupt.png", MIMEType: "image/png", Data: testPNG(t, "", 10, 10).Data[:33]},
			{Name: "prior.png", MIMEType: "image/png", Omitted: llm.OmissionCompacted},
		},
	}

	got := (&LLMAgent{config: &config{}}).collectAttachments(part)

	require.Len(t, got.Attachments, 5)
	assert.Equal(t, llm.OmissionTooLarge, got.Attachments[0].Omitted)
	assert.Equal(t, good, got.Attachments[1])
	assert.Equal(t, llm.OmissionTooLarge, got.Attachments[2].Omitted)
	assert.Equal(t, llm.OmissionDamaged, got.Attachments[3].Omitted)
	assert.Equal(t, llm.OmissionCompacted, got.Attachments[4].Omitted)
	assert.Equal(t, 1, toolimage.CountLive(got.Attachments))
	assert.Equal(t, 4, toolimage.CountOmitted(got.Attachments))
	assert.Equal(t, 4, toolimage.CountLive(part.Attachments), "the tool's own part is not modified")
}
