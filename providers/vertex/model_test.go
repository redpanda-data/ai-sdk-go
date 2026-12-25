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

package vertex_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/providers/vertex"
)

type capturedRequest struct {
	Method        string
	Path          string
	RawQuery      string
	Authorization string
	APIKey        string
	AnthropicBeta string
	Body          string
}

type fakeVertex struct {
	server *httptest.Server

	mu       sync.Mutex
	requests []capturedRequest
}

func newFakeVertex(t *testing.T, contentType, body string) *fakeVertex {
	t.Helper()

	f := &fakeVertex{}
	f.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)

		f.mu.Lock()
		f.requests = append(f.requests, capturedRequest{
			Method:        r.Method,
			Path:          r.URL.Path,
			RawQuery:      r.URL.RawQuery,
			Authorization: r.Header.Get("Authorization"),
			APIKey:        r.Header.Get("X-Api-Key"),
			AnthropicBeta: r.Header.Get("Anthropic-Beta"),
			Body:          string(b),
		})
		f.mu.Unlock()

		w.Header().Set("Content-Type", contentType)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(f.server.Close)

	return f
}

func (f *fakeVertex) only(t *testing.T) capturedRequest {
	t.Helper()

	f.mu.Lock()
	defer f.mu.Unlock()

	require.Len(t, f.requests, 1)

	return f.requests[0]
}

const tenantToken = "tenant-token"

// bearerClient stands in for the AI Gateway client a managed agent holds.
func bearerClient() *http.Client {
	return &http.Client{Transport: bearerTransport{token: tenantToken}}
}

type bearerTransport struct{ token string }

func (b bearerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("Authorization", "Bearer "+b.token)

	return http.DefaultTransport.RoundTrip(r)
}

func hello() *llm.Request {
	return &llm.Request{Messages: []llm.Message{llm.NewMessage(llm.RoleUser, llm.NewTextPart("hi"))}}
}

// newGatewayProvider returns a provider that uses fake as an AI Gateway
// provider URL.
func newGatewayProvider(t *testing.T, fake *fakeVertex) *vertex.Provider {
	t.Helper()

	p, err := vertex.NewProvider(context.Background(),
		vertex.WithProject("my-project"),
		vertex.WithLocation("us-east5"),
		vertex.WithBaseURL(fake.server.URL+"/llm/v1/providers/my-vertex"),
		vertex.WithHTTPClient(bearerClient()),
	)
	require.NoError(t, err)

	return p
}

const geminiResponse = `{
  "candidates": [{"content": {"role": "model", "parts": [{"text": "hello from gemini"}]}, "finishReason": "STOP"}],
  "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4, "totalTokenCount": 7}
}`

const claudeResponse = `{
  "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
  "content": [{"type": "text", "text": "hello from claude"}],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 3, "output_tokens": 4}
}`

const claudeStream = `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-haiku-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":3,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello from claude"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}

event: message_stop
data: {"type":"message_stop"}

`

func TestNewModel_GeminiThroughGateway(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", geminiResponse)

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelGemini25Flash)
	require.NoError(t, err)
	assert.Equal(t, llm.ProviderID("gcp.vertex"), m.Provider())
	assert.Equal(t, vertex.ModelGemini25Flash, m.Name())

	resp, err := m.Generate(context.Background(), hello())
	require.NoError(t, err)
	assert.Equal(t, "hello from gemini", resp.TextContent())

	got := fake.only(t)
	assert.Equal(t, http.MethodPost, got.Method)
	assert.Equal(t, "/llm/v1/providers/my-vertex/v1/projects/my-project/locations/us-east5/publishers/google/models/gemini-2.5-flash:generateContent", got.Path)
	assert.Equal(t, "Bearer tenant-token", got.Authorization)
}

func TestNewModel_GeminiSendsCatalogID(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", geminiResponse)

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelGemini25Flash + "-001")
	require.NoError(t, err)
	assert.Equal(t, vertex.ModelGemini25Flash+"-001", m.Name())

	_, err = m.Generate(context.Background(), hello())
	require.NoError(t, err)

	got := fake.only(t)
	assert.Equal(t, "/llm/v1/providers/my-vertex/v1/projects/my-project/locations/us-east5/publishers/google/models/gemini-2.5-flash:generateContent", got.Path)
}

// TestNewModel_ClaudeSendsCatalogID checks a Claude model reached by alias
// requests the catalog's ID, as the Gemini path does.
func TestNewModel_ClaudeSendsCatalogID(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", claudeResponse)

	m, err := newGatewayProvider(t, fake).NewModel("claude-opus-4-5")
	require.NoError(t, err)
	assert.Equal(t, "claude-opus-4-5", m.Name())

	_, err = m.Generate(context.Background(), hello())
	require.NoError(t, err)

	got := fake.only(t)
	assert.Equal(t, "/llm/v1/providers/my-vertex/v1/projects/my-project/locations/us-east5/publishers/anthropic/models/"+vertex.ModelClaudeOpus45+":rawPredict", got.Path)
}

// TestNewModel_ReasoningEffortReachesRequest checks WithReasoningEffort is
// refused for an effort the offering does not list, and reaches the Gemini
// and the Claude request otherwise.
func TestNewModel_ReasoningEffortReachesRequest(t *testing.T) {
	t.Parallel()

	_, err := newGatewayProvider(t, newFakeVertex(t, "application/json", geminiResponse)).
		NewModel(vertex.ModelGemini35Flash, vertex.WithReasoningEffort("bogus"))
	require.ErrorContains(t, err, `reasoning effort "bogus"`)

	tests := []struct {
		model    string
		response string
		path     string
		want     string
	}{
		{model: vertex.ModelGemini35Flash, response: geminiResponse, path: "generationConfig.thinkingConfig.thinkingLevel", want: "HIGH"},
		{model: vertex.ModelClaudeSonnet46, response: claudeResponse, path: "output_config.effort", want: "high"},
	}

	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			t.Parallel()

			fake := newFakeVertex(t, "application/json", tt.response)

			m, err := newGatewayProvider(t, fake).NewModel(tt.model, vertex.WithReasoningEffort("high"))
			require.NoError(t, err)

			_, err = m.Generate(context.Background(), hello())
			require.NoError(t, err)
			assert.Equal(t, tt.want, gjson.Get(fake.only(t).Body, tt.path).String())
		})
	}
}

// TestNewModel_ThinkingBudget checks WithThinkingBudget reaches a Claude
// request as an enabled thinking block, and is refused for Gemini, for a
// Claude model without a budget, and below Anthropic's 1024-token minimum.
func TestNewModel_ThinkingBudget(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", claudeResponse)

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelClaudeHaiku45, vertex.WithThinkingBudget(4096))
	require.NoError(t, err)

	_, err = m.Generate(context.Background(), hello())
	require.NoError(t, err)

	body := fake.only(t).Body
	assert.Equal(t, "enabled", gjson.Get(body, "thinking.type").String())
	assert.Equal(t, int64(4096), gjson.Get(body, "thinking.budget_tokens").Int())

	for _, tc := range []struct {
		name   string
		model  string
		tokens int64
		want   string
	}{
		{name: "gemini", model: vertex.ModelGemini35Flash, tokens: 4096, want: "not a thinking budget"},
		{name: "claude without a budget", model: vertex.ModelClaudeSonnet5, tokens: 4096, want: "thinking_budget"},
		{name: "below the minimum", model: vertex.ModelClaudeHaiku45, tokens: 512, want: "at least 1024"},
		{name: "no room for an answer", model: vertex.ModelClaudeHaiku45, tokens: 64000, want: "no room for an answer"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, err := newGatewayProvider(t, newFakeVertex(t, "application/json", claudeResponse)).
				NewModel(tc.model, vertex.WithThinkingBudget(tc.tokens))
			require.ErrorContains(t, err, tc.want)
		})
	}
}

// TestNewModel_ThinkingBudgetBelowMaxTokens checks a budget at or above the
// default max_tokens still leaves max_tokens above the budget, as Claude
// requires.
func TestNewModel_ThinkingBudgetBelowMaxTokens(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		budget        int64
		wantMaxTokens int64
	}{
		{budget: 4096, wantMaxTokens: 16384},
		{budget: 16384, wantMaxTokens: 20480},
		{budget: 62000, wantMaxTokens: 64000},
	} {
		t.Run(strconv.FormatInt(tc.budget, 10), func(t *testing.T) {
			t.Parallel()

			fake := newFakeVertex(t, "text/event-stream", claudeStream)

			m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelClaudeHaiku45, vertex.WithThinkingBudget(tc.budget))
			require.NoError(t, err)

			for _, err := range m.GenerateEvents(context.Background(), hello()) {
				require.NoError(t, err)
			}

			body := fake.only(t).Body
			assert.Equal(t, tc.budget, gjson.Get(body, "thinking.budget_tokens").Int())
			assert.Equal(t, tc.wantMaxTokens, gjson.Get(body, "max_tokens").Int())
		})
	}
}

type hostRecorder struct{ origin string }

func (h *hostRecorder) RoundTrip(r *http.Request) (*http.Response, error) {
	h.origin = r.URL.Scheme + "://" + r.URL.Host

	return nil, errors.New("recorded")
}

func TestNewModel_LocationNeverLeavesGoogleAPIs(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		location string
		refused  bool
	}{
		{location: "attacker.example#", refused: true},
		{location: "evil.com/", refused: true},
		{location: "us-east5.evil", refused: true},
		{location: "us-central1@evil", refused: true},
		{location: " US-East5 "},
	} {
		t.Run(tc.location, func(t *testing.T) {
			t.Parallel()

			rec := &hostRecorder{}

			p, err := vertex.NewProvider(context.Background(),
				vertex.WithProject("my-project"),
				vertex.WithLocation(tc.location),
				vertex.WithHTTPClient(&http.Client{Transport: rec}),
			)
			if tc.refused {
				require.Error(t, err, "the location never reaches a host")

				return
			}

			require.NoError(t, err)

			m, err := p.NewModel(vertex.ModelGemini25Flash)
			require.NoError(t, err)

			_, _ = m.Generate(context.Background(), hello())

			assert.True(t, strings.HasSuffix(rec.origin, ".googleapis.com"), "request sent to %q", rec.origin)
		})
	}
}

// TestNewModel_DefaultEndpoint checks the Vertex host a model sends to when
// no base URL is set, for the global endpoint, each multi-region, and a
// region.
func TestNewModel_DefaultEndpoint(t *testing.T) {
	t.Parallel()

	tests := []struct {
		location string
		want     string
	}{
		{location: "global", want: "https://aiplatform.googleapis.com"},
		{location: "us", want: "https://aiplatform.us.rep.googleapis.com"},
		{location: "eu", want: "https://aiplatform.eu.rep.googleapis.com"},
		{location: "us-east5", want: "https://us-east5-aiplatform.googleapis.com"},
	}

	for _, tt := range tests {
		t.Run(tt.location, func(t *testing.T) {
			t.Parallel()

			rec := &hostRecorder{}

			p, err := vertex.NewProvider(context.Background(),
				vertex.WithProject("my-project"),
				vertex.WithLocation(tt.location),
				vertex.WithHTTPClient(&http.Client{Transport: rec}),
			)
			require.NoError(t, err)

			m, err := p.NewModel(vertex.ModelGemini25Flash)
			require.NoError(t, err)

			_, err = m.Generate(context.Background(), hello())
			require.Error(t, err)
			assert.Equal(t, tt.want, rec.origin)
		})
	}
}

// TestNewModel_NeverDetectsADC proves a negative: building and calling a
// model never runs Application Default Credentials detection. ADC is
// poisoned with a credentials file that does not exist, so detection would
// fail the build. The request must still go out with only the caller's
// bearer.
func TestNewModel_NeverDetectsADC(t *testing.T) {
	// Not parallel: t.Setenv refuses a parallel test.
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", t.TempDir()+"/does-not-exist.json")

	fake := newFakeVertex(t, "application/json", geminiResponse)

	p, err := vertex.NewProvider(context.Background(),
		vertex.WithProject("my-project"),
		vertex.WithLocation("global"),
		vertex.WithBaseURL(fake.server.URL),
		vertex.WithHTTPClient(bearerClient()),
	)
	require.NoError(t, err)

	m, err := p.NewModel(vertex.ModelGemini25Flash)
	require.NoError(t, err)

	_, err = m.Generate(context.Background(), hello())
	require.NoError(t, err)
	assert.Equal(t, "Bearer tenant-token", fake.only(t).Authorization)
}

func TestNewModel_RefusesIncompleteProvider(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		opts []vertex.ProviderOption
		want string
	}{
		{
			name: "no HTTP client, which would let genai detect ADC",
			opts: []vertex.ProviderOption{vertex.WithProject("my-project"), vertex.WithLocation("global")},
			want: "WithHTTPClient",
		},
		{
			name: "no project",
			opts: []vertex.ProviderOption{vertex.WithLocation("global"), vertex.WithHTTPClient(http.DefaultClient)},
			want: "WithProject",
		},
		{
			name: "no location",
			opts: []vertex.ProviderOption{vertex.WithProject("my-project"), vertex.WithHTTPClient(http.DefaultClient)},
			want: "WithLocation",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			p, err := vertex.NewProvider(context.Background(), tt.opts...)
			require.NoError(t, err)

			_, err = p.NewModel(vertex.ModelGemini25Flash)
			require.ErrorContains(t, err, tt.want)
		})
	}
}

func newGatewayClaude(t *testing.T, fake *fakeVertex) llm.Model {
	t.Helper()

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelClaudeHaiku45)
	require.NoError(t, err)

	return m
}

func TestNewModel_ClaudeThroughGateway(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", claudeResponse)
	m := newGatewayClaude(t, fake)
	assert.Equal(t, llm.ProviderID("gcp.vertex"), m.Provider())
	assert.Equal(t, vertex.ModelClaudeHaiku45, m.Name())

	resp, err := m.Generate(context.Background(), hello())
	require.NoError(t, err)
	assert.Equal(t, "hello from claude", resp.TextContent())

	got := fake.only(t)
	assert.Equal(t, http.MethodPost, got.Method)
	assert.Equal(t, "/llm/v1/providers/my-vertex/v1/projects/my-project/locations/us-east5/publishers/anthropic/models/claude-haiku-4-5:rawPredict", got.Path)
	assert.Equal(t, "Bearer tenant-token", got.Authorization)
	assert.Empty(t, got.RawQuery, "the Anthropic SDK's ?beta=true is not a Vertex parameter")
	assert.False(t, gjson.Get(got.Body, "model").Exists(), "Vertex takes the model from the path and refuses it in the body")
	assert.Equal(t, "vertex-2023-10-16", gjson.Get(got.Body, "anthropic_version").String())
}

// Vertex answers a multi-megabyte Claude body whose anthropic_version comes
// last with 404 "Publisher model ... was not found", not the 400 "prompt is
// too long" that maps to llm.ErrContextOverflow (claude-sonnet-5, global,
// 2026-12-07). With anthropic_version first it answers the 400.
func TestNewModel_ClaudeSendsAnthropicVersionFirst(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", claudeResponse)
	m := newGatewayClaude(t, fake)

	_, err := m.Generate(context.Background(), hello())
	require.NoError(t, err)

	got := fake.only(t)
	assert.True(t, strings.HasPrefix(got.Body, `{"anthropic_version":"vertex-2023-10-16",`),
		"anthropic_version must be the body's first field, got %.80s", got.Body)
	assert.Equal(t, 1, strings.Count(got.Body, `"anthropic_version"`))
	assert.True(t, gjson.Valid(got.Body))
}

func TestNewModel_ClaudeInvokedModelIDIsVertexOffering(t *testing.T) {
	t.Parallel()

	body := strings.Replace(claudeResponse, `"claude-haiku-4-5"`, `"claude-opus-4-5@20251101"`, 1)
	fake := newFakeVertex(t, "application/json", body)

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelClaudeOpus45)
	require.NoError(t, err)

	resp, err := m.Generate(context.Background(), hello())
	require.NoError(t, err)

	_, ok := vertex.Catalog().Lookup(resp.InvokedModelID)
	assert.True(t, ok, "InvokedModelID %q is not a Vertex offering ID", resp.InvokedModelID)
}

// Prefix-checked models must opt into dropping stale thinking after a
// caller compacts earlier history, on both Vertex Messages transports.
func TestNewModel_ClaudeThinkingBlockBinding(t *testing.T) {
	t.Parallel()

	models := []struct {
		id      string
		checked bool
	}{
		{id: vertex.ModelClaudeFable52, checked: true},
		{id: vertex.ModelClaudeFable51, checked: true},
		{id: vertex.ModelClaudeOpus56, checked: true},
		{id: vertex.ModelClaudeOpus55, checked: true},
		{id: vertex.ModelClaudeSonnet56, checked: true},
		{id: vertex.ModelClaudeSonnet55, checked: true},
		{id: vertex.ModelClaudeHaiku55, checked: true},
		{id: vertex.ModelClaudeSonnet5},
	}

	for _, model := range models {
		for _, stream := range []bool{false, true} {
			name := model.id + "/generate"
			contentType, response := "application/json", claudeResponse

			if stream {
				name = model.id + "/stream"
				contentType, response = "text/event-stream", claudeStream
			}

			t.Run(name, func(t *testing.T) {
				t.Parallel()

				fake := newFakeVertex(t, contentType, response)
				m, err := newGatewayProvider(t, fake).NewModel(model.id)
				require.NoError(t, err)

				req := &llm.Request{Messages: []llm.Message{
					llm.NewMessage(llm.RoleUser, llm.NewTextPart("Compacted earlier conversation")),
					llm.NewMessage(llm.RoleAssistant, &llm.ReasoningPart{Signature: "saved-signature"}),
					llm.NewMessage(llm.RoleUser, llm.NewTextPart("Continue")),
				}}

				if stream {
					var text strings.Builder

					for event, err := range m.GenerateEvents(context.Background(), req) {
						require.NoError(t, err)

						if delta, ok := event.(llm.ContentPartEvent); ok {
							text.WriteString(llm.JoinTextParts([]llm.Part{delta.Part}))
						}
					}

					assert.Equal(t, "hello from claude", text.String())
				} else {
					resp, err := m.Generate(context.Background(), req)
					require.NoError(t, err)
					assert.Equal(t, "hello from claude", resp.TextContent())
				}

				got := fake.only(t)
				assert.Equal(t, "saved-signature", gjson.Get(got.Body, "messages.1.content.0.signature").String())

				if model.checked {
					assert.JSONEq(t, `{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}}`, gjson.Get(got.Body, "thinking").Raw)
					assert.Contains(t, got.AnthropicBeta, "thinking-binding-controls-2026-08-01")
				} else {
					assert.False(t, gjson.Get(got.Body, "thinking.block_binding").Exists())
					assert.NotContains(t, got.AnthropicBeta, "thinking-binding-controls-2026-08-01")
				}
			})
		}
	}
}

// TestNewModel_GeminiInvokedModelIDIsVertexOffering checks a Vertex Gemini
// response reports a Vertex catalog offering ID, even for a modelVersion no
// catalog resolves.
func TestNewModel_GeminiInvokedModelIDIsVertexOffering(t *testing.T) {
	t.Parallel()

	body := strings.Replace(geminiResponse, `"usageMetadata"`, `"modelVersion": "gemini-2.5-flash-preview-05-20", "usageMetadata"`, 1)
	fake := newFakeVertex(t, "application/json", body)

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelGemini25Flash)
	require.NoError(t, err)

	resp, err := m.Generate(context.Background(), hello())
	require.NoError(t, err)

	_, ok := vertex.Catalog().Lookup(resp.InvokedModelID)
	assert.True(t, ok, "InvokedModelID %q is not a Vertex offering ID", resp.InvokedModelID)
}

// TestNewModel_ClaudeRewindResendsRewrittenBody checks a request net/http
// rewinds, here on a 307 redirect, still carries the rewritten body.
func TestNewModel_ClaudeRewindResendsRewrittenBody(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "application/json", claudeResponse)
	redirect := httptest.NewServer(http.RedirectHandler(fake.server.URL+"/moved", http.StatusTemporaryRedirect))
	t.Cleanup(redirect.Close)

	p, err := vertex.NewProvider(context.Background(),
		vertex.WithProject("my-project"),
		vertex.WithLocation("us-east5"),
		vertex.WithBaseURL(redirect.URL),
		vertex.WithHTTPClient(bearerClient()),
	)
	require.NoError(t, err)

	m, err := p.NewModel(vertex.ModelClaudeHaiku45)
	require.NoError(t, err)

	_, err = m.Generate(context.Background(), hello())
	require.NoError(t, err)

	got := fake.only(t)
	assert.False(t, gjson.Get(got.Body, "model").Exists())
	assert.Equal(t, "vertex-2023-10-16", gjson.Get(got.Body, "anthropic_version").String())
}

func TestNewModel_ClaudeStreamsThroughGateway(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "text/event-stream", claudeStream)
	m := newGatewayClaude(t, fake)

	var text strings.Builder

	for event, err := range m.GenerateEvents(context.Background(), hello()) {
		require.NoError(t, err)

		if delta, ok := event.(llm.ContentPartEvent); ok {
			text.WriteString(llm.JoinTextParts([]llm.Part{delta.Part}))
		}
	}

	assert.Equal(t, "hello from claude", text.String())
	assert.Equal(t, "/llm/v1/providers/my-vertex/v1/projects/my-project/locations/us-east5/publishers/anthropic/models/claude-haiku-4-5:streamRawPredict", fake.only(t).Path)
}

func TestNewModel_GeminiStreamsThroughGateway(t *testing.T) {
	t.Parallel()

	fake := newFakeVertex(t, "text/event-stream", "data: "+strings.ReplaceAll(geminiResponse, "\n", "")+"\n\n")

	m, err := newGatewayProvider(t, fake).NewModel(vertex.ModelGemini25Flash)
	require.NoError(t, err)

	var text strings.Builder

	for event, err := range m.GenerateEvents(context.Background(), hello()) {
		require.NoError(t, err)

		if delta, ok := event.(llm.ContentPartEvent); ok {
			text.WriteString(llm.JoinTextParts([]llm.Part{delta.Part}))
		}
	}

	assert.Equal(t, "hello from gemini", text.String())

	got := fake.only(t)
	assert.Equal(t, "/llm/v1/providers/my-vertex/v1/projects/my-project/locations/us-east5/publishers/google/models/gemini-2.5-flash:streamGenerateContent", got.Path)
	assert.Equal(t, "alt=sse", got.RawQuery)
}

// TestNewModel_ClaudeIgnoresAmbientAnthropicKey proves an ANTHROPIC_API_KEY
// in the environment, which the Anthropic SDK reads by default, never
// reaches Vertex or the gateway.
func TestNewModel_ClaudeIgnoresAmbientAnthropicKey(t *testing.T) {
	// Not parallel: t.Setenv refuses a parallel test.
	t.Setenv("ANTHROPIC_API_KEY", "sk-ant-ambient")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "ambient-token")

	fake := newFakeVertex(t, "application/json", claudeResponse)

	_, err := newGatewayClaude(t, fake).Generate(context.Background(), hello())
	require.NoError(t, err)

	got := fake.only(t)
	assert.Empty(t, got.APIKey)
	assert.Equal(t, "Bearer tenant-token", got.Authorization)
}

// TestNewModel_EveryListedEffortReachesRequest checks each effort a Vertex
// entry lists reaches its request: Gemini's thinkingLevel, which goes through
// providers/google's geminiThinkingLevels, or Claude's output_config.effort.
// An effort the Gemini table lacks would otherwise be left off silently.
func TestNewModel_EveryListedEffortReachesRequest(t *testing.T) {
	t.Parallel()

	for _, offering := range vertex.Catalog().All() {
		for _, effort := range offering.Reasoning.Efforts {
			t.Run(offering.ID+"/"+string(effort), func(t *testing.T) {
				t.Parallel()

				response, path, want := claudeResponse, "output_config.effort", string(effort)
				if strings.HasPrefix(offering.ID, "gemini") {
					response, path, want = geminiResponse, "generationConfig.thinkingConfig.thinkingLevel", strings.ToUpper(string(effort))
				}

				fake := newFakeVertex(t, "application/json", response)

				m, err := newGatewayProvider(t, fake).NewModel(offering.ID, vertex.WithReasoningEffort(effort))
				require.NoError(t, err)

				_, err = m.Generate(context.Background(), hello())
				require.NoError(t, err)
				assert.Equal(t, want, gjson.Get(fake.only(t).Body, path).String())
			})
		}
	}
}
