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
	"image"
	"image/png"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/agent"
	"github.com/redpanda-data/ai-sdk-go/agent/llmagent/internal/tokens"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/llm/fakellm"
	"github.com/redpanda-data/ai-sdk-go/store/session"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

func testPNG(t *testing.T, width, height int) llm.ImageData {
	t.Helper()

	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, image.NewGray(image.Rect(0, 0, width, height))))

	return llm.ImageData{MIMEType: "image/png", Data: buf.Bytes()}
}

func imageResult(id string, images int) *llm.ToolResponsePart {
	part := &llm.ToolResponsePart{ID: id, Name: "page", Result: json.RawMessage(`{"page":"` + id + `"}`)}
	for range images {
		part.Images = append(part.Images, llm.ImageData{MIMEType: "image/png", Data: []byte(id)})
	}

	return part
}

func TestWithToolImageWindow(t *testing.T) {
	t.Parallel()

	oldest, middle, plain, newest := imageResult("a", 2), imageResult("b", 1), imageResult("c", 0), imageResult("d", 3)
	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("read")),
		llm.NewMessage(llm.RoleUser, oldest, middle),
		llm.NewMessage(llm.RoleUser, plain),
		llm.NewMessage(llm.RoleUser, newest),
		llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("read them")),
	}

	sent := withToolImageWindow(msgs, 2)

	assert.Same(t, msgs[0].Content[0], sent[0].Content[0])
	assert.Same(t, middle, sent[1].Content[1], "second newest keeps its images")
	assert.Same(t, newest, sent[3].Content[0])

	stripped, ok := sent[1].Content[0].(*llm.ToolResponsePart)
	require.True(t, ok)
	assert.Empty(t, stripped.Images)
	assert.Equal(t, 2, stripped.ImagesOmitted)
	assert.Equal(t, oldest.Result, stripped.Result)

	assert.Len(t, oldest.Images, 2, "the stored part is not modified")
	assert.Same(t, oldest, msgs[1].Content[0], "the stored message is not modified")

	none, ok := withToolImageWindow(msgs, 0)[3].Content[0].(*llm.ToolResponsePart)
	require.True(t, ok)
	assert.Empty(t, none.Images, "a zero window sends no images")
	assert.Equal(t, 3, none.ImagesOmitted)
	assert.Same(t, &msgs[0], &withToolImageWindow(msgs, keepAllToolImages)[0], "a negative window keeps everything")
	assert.Same(t, &msgs[0], &withToolImageWindow(msgs, 3)[0], "nothing to strip copies nothing")
}

type pictureTool struct{ calls int }

func (*pictureTool) Definition() llm.ToolDefinition {
	return llm.ToolDefinition{Name: "page", Description: "Reads a page.", Parameters: json.RawMessage(`{"type":"object"}`)}
}

func (*pictureTool) Execute(context.Context, json.RawMessage) (json.RawMessage, error) {
	return json.RawMessage(`{}`), nil
}

func (p *pictureTool) ExecuteWithImages(context.Context, json.RawMessage) (json.RawMessage, []llm.ImageData, error) {
	p.calls++

	return json.RawMessage(`{"page":` + strings.Repeat("1", p.calls) + `}`), []llm.ImageData{{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}}, nil
}

func TestWithToolImageWindowKeepsUnreadResults(t *testing.T) {
	t.Parallel()

	older := imageResult("a", 1)
	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("read")),
		llm.NewMessage(llm.RoleUser, older),
		llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("more")),
		llm.NewMessage(llm.RoleUser, imageResult("b", 1), imageResult("c", 1), imageResult("d", 1)),
	}

	sent := withToolImageWindow(msgs, 2)

	for _, resp := range sent[3].ToolResponses() {
		assert.Len(t, resp.Images, 1, "unread result %s keeps its images", resp.ID)
	}

	stripped := sent[1].ToolResponses()
	require.Len(t, stripped, 1)
	assert.Empty(t, stripped[0].Images, "the frontier fills the window")
	assert.Equal(t, 1, stripped[0].ImagesOmitted)
}

func TestToolImageHistoryPrunesRequests(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	model := fakellm.NewFakeModel()
	model.When(fakellm.CallNumber(4)).ThenRespondText("done")
	model.When(fakellm.Any()).ThenRespondWithToolCall("page", map[string]any{})

	ag, err := New("pictures", "Read pages.", model, WithTools(registry), WithMaxTurns(5))
	require.NoError(t, err)

	sess := &session.State{ID: "pictures", Messages: []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("read three pages"))}}
	for _, err := range ag.Run(t.Context(), agent.NewInvocationMetadata(sess, agent.Info{})) {
		require.NoError(t, err)
	}

	calls := model.Calls()
	require.Len(t, calls, 4)

	var sentImages, sentOmitted []int

	for _, msg := range calls[3].Request.Messages {
		for _, resp := range msg.ToolResponses() {
			sentImages = append(sentImages, len(resp.Images))
			sentOmitted = append(sentOmitted, resp.ImagesOmitted)
		}
	}

	assert.Equal(t, []int{0, 1, 1}, sentImages)
	assert.Equal(t, []int{1, 0, 0}, sentOmitted)

	var storedImages []int

	for _, msg := range sess.Messages {
		for _, resp := range msg.ToolResponses() {
			storedImages = append(storedImages, len(resp.Images))
			assert.Zero(t, resp.ImagesOmitted)
		}
	}

	assert.Equal(t, []int{1, 1, 1}, storedImages, "the session keeps every image")
}

func TestImageTokens(t *testing.T) {
	t.Parallel()

	assert.Equal(t, 36*27, tokens.Image(testPNG(t, 1000, 750)))
	assert.Equal(t, 92*36, tokens.Image(testPNG(t, 5152, 2000)), "scaled to a 2576-pixel long edge")
	assert.Equal(t, 4784, tokens.Image(testPNG(t, 2576, 2576)), "capped")
	assert.Equal(t, 1, tokens.Image(llm.ImageData{MIMEType: "image/webp", Data: toolimagetest.WebP()}))
	assert.Equal(t, tokens.UndecodableImage, tokens.Image(llm.ImageData{MIMEType: "image/webp", Data: []byte("RIFF")}))

	part := &llm.ToolResponsePart{Name: "page", Result: json.RawMessage(`{}`), Images: []llm.ImageData{testPNG(t, 1000, 750), testPNG(t, 1000, 750)}}
	assert.Equal(t, tokens.Text("page")+tokens.Text("{}")+2*36*27, tokens.Part(part))
}

func TestCapToolResultShedsImagesFirst(t *testing.T) {
	t.Parallel()

	part := &llm.ToolResponsePart{
		ID: "c1", Name: "page", Result: json.RawMessage(`{"page":1}`),
		Images: []llm.ImageData{testPNG(t, 1000, 750), testPNG(t, 1000, 750), testPNG(t, 1000, 750)}, ImagesOmitted: 1,
	}

	capped := capToolResult(part, 2_100)

	require.NotSame(t, part, capped)
	assert.JSONEq(t, `{"page":1}`, string(capped.Result), "text that fits is kept")
	assert.Len(t, capped.Images, 2)
	assert.Equal(t, 2, capped.ImagesOmitted)
	assert.Len(t, part.Images, 3, "the input is not modified")

	large := bigResult("c2", 5_000)
	large.Images = []llm.ImageData{testPNG(t, 100, 100)}
	truncated := capToolResult(large, 1_000)

	assert.Empty(t, truncated.Images)
	assert.Equal(t, 1, truncated.ImagesOmitted)

	tight := capToolResult(large, 1)
	assert.Equal(t, 1, tight.ImagesOmitted, "the minimal marker keeps the count")
}

func TestCompactionPruneCountsImages(t *testing.T) {
	t.Parallel()

	old := bigResult("c1", 5_000)
	old.Images = []llm.ImageData{testPNG(t, 100, 100), testPNG(t, 100, 100)}

	msgs := []llm.Message{
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("c1", "big", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, old),
		llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("read")),
	}

	compacted, stats := compactMessages(msgs, 0, 1_000, 0, 0, keepAllToolImages)

	require.Equal(t, 1, stats.prunedResults)

	pruned, ok := compacted[2].Content[0].(*llm.ToolResponsePart)
	require.True(t, ok)
	assert.Empty(t, pruned.Images)
	assert.Equal(t, 2, pruned.ImagesOmitted)
}

func TestCompactionCountsOnlySentImages(t *testing.T) {
	t.Parallel()

	msgs := make([]llm.Message, 0, 7)
	msgs = append(msgs, llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")))

	for _, id := range []string{"a", "b", "c"} {
		part := &llm.ToolResponsePart{ID: id, Name: "page", Result: json.RawMessage(`{}`), Images: []llm.ImageData{testPNG(t, 1000, 750)}}
		msgs = append(msgs,
			llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart(id, "page", json.RawMessage(`{}`))),
			llm.NewMessage(llm.RoleUser, part))
	}

	all := tokens.History(msgs)
	sent := tokens.History(withToolImageWindow(msgs, 2))
	assert.Equal(t, tokens.Image(testPNG(t, 1000, 750)), all-sent, "one image outside the window")

	_, stats := compactMessages(msgs, 0, 1_000_000, 0, 0, 2)
	assert.Equal(t, sent, stats.beforeTokens)
}

func TestCompactionNeverResendsWithdrawnImages(t *testing.T) {
	t.Parallel()

	small := &llm.ToolResponsePart{ID: "a", Name: "page", Result: json.RawMessage(`{}`), Images: []llm.ImageData{testPNG(t, 10, 10)}}
	msgs := make([]llm.Message, 0, 8)
	msgs = append(msgs, llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")))

	for _, part := range []*llm.ToolResponsePart{small, bigResult("b", 5_000), bigResult("c", 5_000)} {
		if part != small {
			part.Images = []llm.ImageData{testPNG(t, 10, 10)}
		}

		msgs = append(msgs,
			llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart(part.ID, part.Name, json.RawMessage(`{}`))),
			llm.NewMessage(llm.RoleUser, part))
	}

	msgs = append(msgs, llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("read them")))

	imageIDs := func(history []llm.Message) []string {
		var ids []string

		for _, msg := range withToolImageWindow(history, 2) {
			for _, resp := range msg.ToolResponses() {
				if len(resp.Images) > 0 {
					ids = append(ids, resp.ID)
				}
			}
		}

		return ids
	}

	require.Equal(t, []string{"b", "c"}, imageIDs(msgs))

	compacted, stats := compactMessages(msgs, 0, 500, 0, 0, 2)
	require.Equal(t, 2, stats.prunedResults)

	assert.Empty(t, imageIDs(compacted), "a pruned result must not hand its window slot to an older one")
	assert.Equal(t, tokens.History(withToolImageWindow(compacted, 2)), stats.afterTokens)

	first := compacted[2].ToolResponses()
	require.Len(t, first, 1)
	assert.Equal(t, 1, first[0].ImagesOmitted)
	assert.Len(t, small.Images, 1, "the input history is not modified")
}

func TestCapToolResultShedsManyImages(t *testing.T) {
	t.Parallel()

	part := &llm.ToolResponsePart{ID: "c1", Name: "page", Result: json.RawMessage(`{}`)}
	for range 50 {
		part.Images = append(part.Images, testPNG(t, 1000, 750))
	}

	capCount := tokens.Text("page") + tokens.Text("{}") + 10*tokens.Image(testPNG(t, 1000, 750))
	capped := capToolResult(part, capCount)

	assert.Len(t, capped.Images, 10)
	assert.Equal(t, 40, capped.ImagesOmitted)
	assert.Equal(t, capCount, tokens.Part(capped))
	assert.Len(t, part.Images, 50, "the input is not modified")
}

func TestToolImageHistoryZeroSendsNoImages(t *testing.T) {
	t.Parallel()

	registry := tool.NewRegistry(tool.RegistryConfig{})
	require.NoError(t, registry.Register(&pictureTool{}))

	model := fakellm.NewFakeModel()
	model.When(fakellm.CallNumber(2)).ThenRespondText("done")
	model.When(fakellm.Any()).ThenRespondWithToolCall("page", map[string]any{})

	ag, err := New("pictures", "Read pages.", model, WithTools(registry), WithToolImageHistory(0))
	require.NoError(t, err)

	stored := imageResult("old", 1)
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
	assert.Empty(t, events[0].Images)
	assert.Equal(t, 1, events[0].ImagesOmitted)

	calls := model.Calls()
	require.Len(t, calls, 2)

	for i, call := range calls {
		assert.Zero(t, countToolImages(call.Request.Messages), "request %d, whose newest result is unread", i+1)
	}

	assert.Equal(t, 1, countToolImages(sess.Messages), "only the image stored before the switch")
}

func TestToolImageHistoryZeroLeavesTheCapToText(t *testing.T) {
	t.Parallel()

	part := &llm.ToolResponsePart{ID: "a", Name: "page", Result: json.RawMessage(`{"text":"short"}`), Images: []llm.ImageData{testPNG(t, 1000, 750)}}
	off := &LLMAgent{config: &config{toolImageHistory: 0}}
	on := &LLMAgent{config: &config{toolImageHistory: 2}}

	capped := capToolResult(off.collectImages(part), tokens.Part(withoutImages(part)))

	assert.Equal(t, part.Result, capped.Result)
	assert.Equal(t, 1, capped.ImagesOmitted)
	assert.Len(t, part.Images, 1, "the tool's own part is not modified")
	assert.Same(t, part, on.collectImages(part))
}

func TestCollectImagesDropsUnsendableImages(t *testing.T) {
	t.Parallel()

	good := testPNG(t, 10, 10)
	part := &llm.ToolResponsePart{ID: "a", Name: "page", ImagesOmitted: 1, Images: []llm.ImageData{
		testPNG(t, 9000, 1),
		good,
		{MIMEType: "image/png", Data: append(testPNG(t, 1, 1).Data, make([]byte, 4_000_000)...)},
		{MIMEType: "image/png", Data: testPNG(t, 10, 10).Data[:33]},
	}}

	got := (&LLMAgent{config: &config{toolImageHistory: 2}}).collectImages(part)

	assert.Equal(t, []llm.ImageData{good}, got.Images)
	assert.Equal(t, 4, got.ImagesOmitted)
	assert.Len(t, part.Images, 4, "the tool's own part is not modified")
}

func TestCompactionReportsDroppedImages(t *testing.T) {
	t.Parallel()

	history := func(newest *llm.ToolResponsePart) []llm.Message {
		msgs := make([]llm.Message, 0, 8)
		msgs = append(msgs, llm.NewMessage(llm.RoleUser, llm.NewTextPart("go")))

		for _, part := range []*llm.ToolResponsePart{imageResult("a", 2), imageResult("b", 1), newest} {
			msgs = append(msgs,
				llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart(part.ID, part.Name, json.RawMessage(`{}`))),
				llm.NewMessage(llm.RoleUser, part))
		}

		return append(msgs, llm.NewMessage(llm.RoleAssistant, llm.NewTextPart("read them")))
	}

	large := bigResult("c", 5_000)
	large.Images = []llm.ImageData{testPNG(t, 10, 10)}

	msgs := history(large)
	compacted, stats := compactMessages(msgs, 0, 1_000, 0, 0, 2)

	require.True(t, stats.changed())
	assert.Equal(t, countToolImages(msgs)-countToolImages(compacted), stats.droppedImages)
	assert.GreaterOrEqual(t, stats.droppedImages, 3, "the aged-out result's two and the pruned result's one")

	msgs = history(imageResult("c", 1))
	same, stats := compactMessages(msgs, 1_000_000, 1_000, 100, 100, 2)

	require.False(t, stats.changed())
	assert.Zero(t, stats.droppedImages)
	assert.Equal(t, 4, countToolImages(same), "a pass that reports nothing removes nothing")
}
