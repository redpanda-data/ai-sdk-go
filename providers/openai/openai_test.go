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
	"time"

	"github.com/openai/openai-go/v3/responses"
	"github.com/openai/openai-go/v3/shared"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

func TestWithBaseURL(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		inputURL    string
		expectedURL string
	}{
		{
			name:        "URL used as-is",
			inputURL:    "https://api.openai.com/v1",
			expectedURL: "https://api.openai.com/v1",
		},
		{
			name:        "trailing slash stripped",
			inputURL:    "https://api.openai.com/v1/",
			expectedURL: "https://api.openai.com/v1",
		},
		{
			name:        "gateway URL preserved without /v1",
			inputURL:    "https://gateway/llm/v1/providers/my-openai",
			expectedURL: "https://gateway/llm/v1/providers/my-openai",
		},
		{
			name:        "custom URL without /v1 preserved",
			inputURL:    "https://custom-api.example.com",
			expectedURL: "https://custom-api.example.com",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			provider, err := NewProvider("sk-test-key", WithBaseURL(tt.inputURL))
			require.NoError(t, err)
			assert.Equal(t, tt.expectedURL, provider.BaseURL)
		})
	}
}

func TestProviderCreation(t *testing.T) {
	t.Parallel()
	// Valid provider creation
	provider, err := NewProvider("sk-test-key-123")
	require.NoError(t, err)
	assert.NotNil(t, provider)
	assert.NotNil(t, provider.client)

	// Empty API key should fail
	_, err = NewProvider("")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "API key is required")

	// Invalid options should fail
	_, err = NewProvider("sk-test", WithTimeout(-1*time.Second))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "timeout must be positive")
}

func TestProviderModels(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	models := provider.Catalog().All()
	assert.NotEmpty(t, models, "Should return available models")

	// Collect model names for verification
	modelNames := make([]string, len(models))
	for i, model := range models {
		modelNames[i] = model.ID
		assert.NotEmpty(t, model.ID, "Model ID should not be empty")
		assert.NotEmpty(t, model.DisplayName, "Model label should not be empty")
		assert.Equal(t, llm.ProviderID("openai"), model.Provider(), "Provider should be 'openai'")
		assert.Positive(t, model.Constraints.MaxInputTokens,
			"model %s missing MaxInputTokens — set Constraints on its catalog entry", model.ID)
		assert.Positive(t, model.Constraints.MaxOutputTokens,
			"model %s missing MaxOutputTokens — set Constraints on its catalog entry", model.ID)
	}

	// Verify expected models are present
	expectedModels := []string{"gpt-4o", "gpt-4o-mini", "o3", "gpt-5", "gpt-5.2", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano"}
	for _, expected := range expectedModels {
		assert.Contains(t, modelNames, expected, "Should include %s", expected)
	}
}

func TestModelCreation(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	// Valid model creation
	model, err := provider.NewModel(ModelGPT5Mini)
	require.NoError(t, err)
	assert.NotNil(t, model)
	assert.Equal(t, ModelGPT5Mini, model.Name())

	// Valid model with options
	model, err = provider.NewModel(ModelGPT5Mini, WithTemperature(0.7), WithMaxTokens(100))
	require.NoError(t, err)
	assert.Equal(t, ModelGPT5Mini, model.Name())

	// Error cases
	_, err = provider.NewModel("nonexistent-model")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unsupported OpenAI model")

	// Conflicting options
	_, err = provider.NewModel(ModelGPT5Mini, WithTemperature(0.7), WithTopP(0.9))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "cannot use")
}

func TestGPT56Models(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	wantCapabilities := llm.ModelCapabilities{
		ToolSearchProtocol: ProviderName,
		Streaming:          true,
		Tools:              true,
		JSONMode:           true,
		StructuredOutput:   true,
		Vision:             true,
		MultiTurn:          true,
		SystemPrompts:      true,
		Reasoning:          true,
	}
	wantEfforts := []ReasoningEffort{
		ReasoningEffortNone,
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
		ReasoningEffortXHigh,
		ReasoningEffortMax,
	}
	tests := []struct {
		name  string
		model string
		label string
	}{
		{name: "Luna", model: ModelGPT5_6Luna, label: "GPT-5.6 Luna"},
		{name: "Terra", model: ModelGPT5_6Terra, label: "GPT-5.6 Terra"},
		{name: "Sol", model: ModelGPT5_6Sol, label: "GPT-5.6 Sol"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			model, err := provider.NewModel(tt.model, WithReasoningEffort(ReasoningEffortMax))
			require.NoError(t, err)
			assert.Equal(t, tt.model, model.Name())
			assert.Equal(t, wantCapabilities, model.Capabilities())
			assert.Equal(t, 922_000, model.Constraints().MaxInputTokens)
			assert.Equal(t, 128_000, model.Constraints().MaxOutputTokens)

			openAIModel, ok := model.(*Model)
			require.True(t, ok)
			assert.Equal(t, wantEfforts, openAIModel.SupportedReasoningEfforts())

			apiReq, err := openAIModel.requestMapper.ToProvider(&llm.Request{Messages: []llm.Message{{
				Role:    llm.RoleUser,
				Content: []llm.Part{llm.NewTextPart("hello")},
			}}})
			require.NoError(t, err)
			assert.Equal(t, tt.model, apiReq.Model)
			assert.Equal(t, shared.ReasoningEffortMax, apiReq.Reasoning.Effort)

			discovered, ok := provider.Catalog().Lookup(tt.model)
			require.True(t, ok, "model %q was not discoverable", tt.model)
			assert.Equal(t, tt.label, discovered.DisplayName)
			assert.Equal(t, model.Capabilities(), discovered.Capabilities)
			assert.Equal(t, model.Constraints(), discovered.Constraints)
		})
	}
}

func TestGPT56AliasResolvesToSolWithoutDuplicateDiscovery(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	aliasModel, err := provider.NewModel(ModelGPT5_6, WithReasoningEffort(ReasoningEffortMax))
	require.NoError(t, err)
	assert.Equal(t, ModelGPT5_6, aliasModel.Name())

	solModel, err := provider.NewModel(ModelGPT5_6Sol)
	require.NoError(t, err)
	assert.Equal(t, solModel.Capabilities(), aliasModel.Capabilities())
	assert.Equal(t, solModel.Constraints(), aliasModel.Constraints())

	openAIModel, ok := aliasModel.(*Model)
	require.True(t, ok)

	apiReq, err := openAIModel.requestMapper.ToProvider(&llm.Request{})
	require.NoError(t, err)
	assert.Equal(t, ModelGPT5_6, apiReq.Model)

	for _, discovered := range provider.Catalog().All() {
		assert.NotEqual(t, ModelGPT5_6, discovered.ID)
	}

	// Suffixed forms of the alias resolve to Sol through boundary-aware
	// prefix matching — deliberate: a snapshot of the alias is a snapshot
	// of the model it points at.
	for _, suffixed := range []string{"gpt-5.6-2026-07-09"} {
		m, err := provider.NewModel(suffixed)
		require.NoError(t, err)
		assert.Equal(t, solModel.Constraints(), m.Constraints())
	}
}

func TestResolveModelFamily(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		input    string
		expected string
		known    bool
	}{
		{
			name:     "exact match returns unchanged",
			input:    "o3",
			expected: "o3",
			known:    true,
		},
		{
			name:     "timestamped o3 resolves to family",
			input:    "o3-2025-04-16",
			expected: "o3",
			known:    true,
		},
		{
			name:     "timestamped gpt-4o resolves to family",
			input:    "gpt-4o-2024-11-20",
			expected: "gpt-4o",
			known:    true,
		},
		{
			name:     "gpt-4o-mini not confused with gpt-4o",
			input:    "gpt-4o-mini",
			expected: "gpt-4o-mini",
			known:    true,
		},
		{
			name:     "timestamped gpt-4o-mini resolves to gpt-4o-mini not gpt-4o",
			input:    "gpt-4o-mini-2024-07-18",
			expected: "gpt-4o-mini",
			known:    true,
		},
		{
			name:  "unknown model does not resolve",
			input: "unknown-model-2025-01-01",
			known: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			offering, ok := Catalog().Resolve(tt.input)
			require.Equal(t, tt.known, ok)

			if tt.known {
				assert.Equal(t, tt.expected, offering.ID)
			}
		})
	}
}

func TestNewModelWithTimestampedName(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	// Timestamped model should resolve and use the original name for API calls.
	model, err := provider.NewModel("o3-2025-04-16")
	require.NoError(t, err)
	assert.Equal(t, "o3-2025-04-16", model.Name(), "original timestamped name preserved")
	assert.True(t, model.Capabilities().Reasoning, "inherits o3 capabilities")

	// Timestamped gpt-4o-mini resolves correctly (not to gpt-4o).
	model, err = provider.NewModel("gpt-4o-mini-2024-07-18")
	require.NoError(t, err)
	assert.Equal(t, "gpt-4o-mini-2024-07-18", model.Name())
	assert.False(t, model.Capabilities().Audio, "gpt-4o-mini has no audio")
}

func TestModelConstraints(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	// O3 model constraints
	_, err = provider.NewModel(ModelO3, WithTemperature(1.0))
	require.NoError(t, err)

	_, err = provider.NewModel(ModelO3, WithTemperature(1.5)) // O3 max is 1.0
	require.Error(t, err)
	assert.Contains(t, err.Error(), "out of range")

	_, err = provider.NewModel(ModelO3, WithTopP(0.9)) // O3 doesn't support top_p
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not supported")
}

func TestModelCapabilities(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	// GPT-5-mini capabilities
	model, err := provider.NewModel(ModelGPT5Mini)
	require.NoError(t, err)

	caps := model.Capabilities()
	assert.True(t, caps.Streaming)
	assert.True(t, caps.Tools)
	assert.True(t, caps.Vision)
	assert.False(t, caps.Audio)

	// O3 capabilities (different from GPT models)
	model, err = provider.NewModel(ModelO3)
	require.NoError(t, err)

	caps = model.Capabilities()
	assert.True(t, caps.Vision)
	assert.False(t, caps.Audio)
	assert.True(t, caps.StructuredOutput)
	assert.False(t, caps.JSONMode)
}

func TestRequestMapping(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	model, err := provider.NewModel(ModelGPT5Mini)
	require.NoError(t, err)

	m, _ := model.(*Model) // Type assertion for testing internal methods

	// Basic request mapping
	req := &llm.Request{
		Messages: []llm.Message{
			{
				Role: llm.RoleUser,
				Content: []llm.Part{
					llm.NewTextPart("Hello!"),
				},
			},
		},
	}

	mappedReq, err := m.requestMapper.ToProvider(req)
	require.NoError(t, err)
	assert.NotNil(t, mappedReq)
}

func TestFinishReasonMapping(t *testing.T) {
	t.Parallel()

	mapper := &ResponseMapper{}

	tests := []struct {
		name              string
		status            string
		incompleteDetails responses.ResponseIncompleteDetails
		expected          llm.FinishReason
	}{
		{
			name:     "completed status",
			status:   "completed",
			expected: llm.FinishReasonStop,
		},
		{
			name:   "incomplete with max_output_tokens",
			status: "incomplete",
			incompleteDetails: responses.ResponseIncompleteDetails{
				Reason: "max_output_tokens",
			},
			expected: llm.FinishReasonLength,
		},
		{
			name:   "incomplete with content_filter",
			status: "incomplete",
			incompleteDetails: responses.ResponseIncompleteDetails{
				Reason: "content_filter",
			},
			expected: llm.FinishReasonContentFilter,
		},
		{
			name:   "incomplete with unknown reason",
			status: "incomplete",
			incompleteDetails: responses.ResponseIncompleteDetails{
				Reason: "unknown_reason",
			},
			expected: llm.FinishReasonUnknown,
		},
		{
			name:     "unknown status",
			status:   "unknown_status",
			expected: llm.FinishReasonUnknown,
		},
		{
			name:     "empty status",
			status:   "",
			expected: llm.FinishReasonUnknown,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			result := mapper.mapFinishReasonFromStatus(tt.status, tt.incompleteDetails)
			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestToolMapping(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	model, err := provider.NewModel(ModelGPT4OMini)
	require.NoError(t, err)

	m, _ := model.(*Model) // Type assertion for testing internal methods

	tests := []struct {
		name     string
		tools    []llm.ToolDefinition
		wantErr  bool
		validate func(t *testing.T, tools []responses.ToolUnionParam)
	}{
		{
			name: "single tool with parameters",
			tools: []llm.ToolDefinition{
				{
					Name:        "get_weather",
					Description: "Get current weather information for a location",
					Parameters: json.RawMessage(`{
						"type": "object",
						"properties": {
							"location": {
								"type": "string",
								"description": "The city and state/country"
							},
							"station": {"type": "integer", "maximum": 9007199254740993}
						},
						"required": ["location"]
					}`),
				},
			},
			wantErr: false,
			validate: func(t *testing.T, tools []responses.ToolUnionParam) {
				t.Helper()
				require.Len(t, tools, 1)

				tool := tools[0]
				require.NotNil(t, tool.OfFunction)
				assert.Equal(t, "get_weather", tool.OfFunction.Name)
				assert.False(t, tool.OfFunction.Strict.Value)
				assert.Equal(t, "Get current weather information for a location", tool.OfFunction.Description.Value)

				encoded, err := json.Marshal(tool)
				require.NoError(t, err)

				params := gjson.GetBytes(encoded, "parameters")
				assert.Equal(t, "object", params.Get("type").String())
				assert.Equal(t, "string", params.Get("properties.location.type").String())
				assert.Equal(t, "9007199254740993", params.Get("properties.station.maximum").Raw)
			},
		},
		{
			name: "tool without parameters",
			tools: []llm.ToolDefinition{
				{
					Name:        "get_current_time",
					Description: "Get the current time",
				},
			},
			wantErr: false,
			validate: func(t *testing.T, tools []responses.ToolUnionParam) {
				t.Helper()
				require.Len(t, tools, 1)

				tool := tools[0]
				require.NotNil(t, tool.OfFunction)
				assert.Equal(t, "get_current_time", tool.OfFunction.Name)

				// Should have default empty object schema
				params := tool.OfFunction.Parameters
				assert.Equal(t, "object", params["type"])
				properties, ok := params["properties"].(map[string]any)
				require.True(t, ok)
				assert.Empty(t, properties)
			},
		},
		{
			name: "multiple tools",
			tools: []llm.ToolDefinition{
				{
					Name:        "tool_one",
					Description: "First tool",
					Parameters:  json.RawMessage(`{"type": "object", "properties": {}}`),
				},
				{
					Name:        "tool_two",
					Description: "Second tool",
					Parameters:  json.RawMessage(`{"type": "object", "properties": {}}`),
				},
			},
			wantErr: false,
			validate: func(t *testing.T, tools []responses.ToolUnionParam) {
				t.Helper()
				require.Len(t, tools, 2)
				assert.Equal(t, "tool_one", tools[0].OfFunction.Name)
				assert.Equal(t, "tool_two", tools[1].OfFunction.Name)
			},
		},
		{
			name: "tool without description",
			tools: []llm.ToolDefinition{
				{
					Name:       "simple_tool",
					Parameters: json.RawMessage(`{"type": "object", "properties": {}}`),
				},
			},
			wantErr: false,
			validate: func(t *testing.T, tools []responses.ToolUnionParam) {
				t.Helper()
				require.Len(t, tools, 1)

				tool := tools[0]
				require.NotNil(t, tool.OfFunction)
				assert.Equal(t, "simple_tool", tool.OfFunction.Name)
				// Description should be empty string when not provided
				assert.Empty(t, tool.OfFunction.Description.Value)
			},
		},
		{
			name: "invalid JSON parameters",
			tools: []llm.ToolDefinition{
				{
					Name:       "bad_tool",
					Parameters: json.RawMessage(`{invalid json}`),
				},
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tools, err := m.requestMapper.mapToolDefinitions(tt.tools)

			if tt.wantErr {
				assert.Error(t, err)
				return
			}

			require.NoError(t, err)

			if tt.validate != nil {
				tt.validate(t, tools)
			}
		})
	}
}

func TestRequestSchemaMapping(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("test-key")
	require.NoError(t, err)
	native, err := provider.NewModel(ModelGPT4OMini)
	require.NoError(t, err)
	compat, err := provider.NewCompatModel("compat-model", CompatModelDefinition{})
	require.NoError(t, err)
	compatNonStrict, err := provider.NewCompatModel("compat-model", CompatModelDefinition{}, WithNonStrictTools())
	require.NoError(t, err)

	const note = `{"type":"object","properties":{"title":{"type":"string"},"id":{"type":"string","format":"uri"}},"required":["title"]}`
	const strictNote = `{"type":"object","properties":{"title":{"type":"string"},"id":{"type":["string","null"]}},"required":["title","id"],"additionalProperties":false}`
	const nested = `{"type":"object","properties":{"notes":{"type":"array","items":{"type":"object","properties":{
		"url":{"type":"string","format":"uri"},"metadata":{"type":"object","additionalProperties":true}
	}}}}}`

	for _, tc := range []struct {
		name                            string
		model                           llm.Model
		req                             llm.Request
		path, strict, schemaKey, schema string
	}{
		{
			name:  "required and optional tool arguments",
			model: native,
			req:   llm.Request{Tools: []llm.ToolDefinition{{Name: "write_note", Parameters: json.RawMessage(note)}}},
			path:  "tools.0", strict: "false", schemaKey: "parameters", schema: note,
		},
		{
			name:  "nested arguments in a deferred namespace tool",
			model: native,
			req:   llm.Request{ToolSearch: true, Tools: []llm.ToolDefinition{{Name: "import_notes", Parameters: json.RawMessage(nested), Deferred: true, Group: llm.ToolGroup{Name: "notes"}}}},
			path:  "tools.0.tools.0", strict: "false", schemaKey: "parameters", schema: nested,
		},
		{
			name:  "no parameters",
			model: native,
			req:   llm.Request{Tools: []llm.ToolDefinition{{Name: "ping"}}},
			path:  "tools.0", strict: "false", schemaKey: "parameters", schema: `{"type":"object","properties":{}}`,
		},
		{
			name:  "structured output",
			model: native,
			req:   llm.Request{ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatJSONSchema, JSONSchema: &llm.JSONSchema{Name: "note", Schema: json.RawMessage(note)}}},
			path:  "text.format", strict: "true", schemaKey: "schema",
			schema: strictNote,
		},
		{
			name:  "compat tool rewrites optional arguments",
			model: compat,
			req:   llm.Request{Tools: []llm.ToolDefinition{{Name: "write_note", Parameters: json.RawMessage(note)}}},
			path:  "tools.0", strict: "true", schemaKey: "parameters", schema: strictNote,
		},
		{
			name:  "compat opt-in preserves optional arguments",
			model: compatNonStrict,
			req:   llm.Request{Tools: []llm.ToolDefinition{{Name: "write_note", Parameters: json.RawMessage(note)}}},
			path:  "tools.0", strict: "false", schemaKey: "parameters", schema: note,
		},
		{
			name:  "compat opt-in keeps structured output strict",
			model: compatNonStrict,
			req:   llm.Request{ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatJSONSchema, JSONSchema: &llm.JSONSchema{Name: "note", Schema: json.RawMessage(note)}}},
			path:  "text.format", strict: "true", schemaKey: "schema", schema: strictNote,
		},
		{
			name:  "compat tool without parameters",
			model: compat,
			req:   llm.Request{Tools: []llm.ToolDefinition{{Name: "ping"}}},
			path:  "tools.0", strict: "true", schemaKey: "parameters", schema: `{"type":"object","properties":{},"additionalProperties":false}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			model, ok := tc.model.(*Model)
			require.True(t, ok)

			params, err := model.requestMapper.ToProvider(&tc.req)
			require.NoError(t, err)
			body, err := json.Marshal(params)
			require.NoError(t, err)

			obj := gjson.GetBytes(body, tc.path)
			assert.Equal(t, tc.strict, obj.Get("strict").Raw)
			assert.JSONEq(t, tc.schema, obj.Get(tc.schemaKey).Raw)
		})
	}
}

func TestRequestMappingWithTools(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	model, err := provider.NewModel(ModelGPT4OMini)
	require.NoError(t, err)

	m, _ := model.(*Model) // Type assertion for testing internal methods

	// Test request with tools
	req := &llm.Request{
		Messages: []llm.Message{
			{
				Role: llm.RoleUser,
				Content: []llm.Part{
					llm.NewTextPart("What's the weather like in Paris?"),
				},
			},
		},
		Tools: []llm.ToolDefinition{
			{
				Name:        "get_weather",
				Description: "Get current weather information for a location",
				Parameters: json.RawMessage(`{
					"type": "object",
					"properties": {
						"location": {"type": "string", "description": "The city and state/country"}
					},
					"required": ["location"]
				}`),
			},
		},
	}

	mappedReq, err := m.requestMapper.ToProvider(req)
	require.NoError(t, err)
	assert.NotNil(t, mappedReq)

	// Verify tools were mapped
	require.Len(t, mappedReq.Tools, 1)
	tool := mappedReq.Tools[0]
	require.NotNil(t, tool.OfFunction)
	assert.Equal(t, "get_weather", tool.OfFunction.Name)
	assert.Equal(t, "Get current weather information for a location", tool.OfFunction.Description.Value)
}

func TestMessageMappingWithToolParts(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	model, err := provider.NewModel(ModelGPT4OMini)
	require.NoError(t, err)

	m, _ := model.(*Model) // Type assertion for testing internal methods

	tests := []struct {
		name     string
		messages []llm.Message
		wantErr  bool
		validate func(t *testing.T, items []responses.ResponseInputItemUnionParam)
	}{
		{
			name: "text message only",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						llm.NewTextPart("Hello!"),
					},
				},
			},
			validate: func(t *testing.T, items []responses.ResponseInputItemUnionParam) {
				t.Helper()
				require.Len(t, items, 1)
				require.NotNil(t, items[0].OfMessage)
				assert.Equal(t, "Hello!", items[0].OfMessage.Content.OfString.Value)
			},
		},
		{
			name: "assistant message with tool request",
			messages: []llm.Message{
				{
					Role: llm.RoleAssistant,
					Content: []llm.Part{
						llm.NewTextPart("I'll check the weather for you."),
						&llm.ToolRequestPart{
							ID:        "call_123",
							Name:      "get_weather",
							Arguments: json.RawMessage(`{"location": "Paris, France"}`),
						},
					},
				},
			},
			validate: func(t *testing.T, items []responses.ResponseInputItemUnionParam) {
				t.Helper()
				require.Len(t, items, 2) // Text message + tool request

				// First item should be the text message
				require.NotNil(t, items[0].OfMessage)
				assert.Equal(t, "I'll check the weather for you.", items[0].OfMessage.Content.OfString.Value)

				// Second item should be the tool request
				require.NotNil(t, items[1].OfFunctionCall)
				assert.Equal(t, "call_123", items[1].OfFunctionCall.CallID)
				assert.Equal(t, "get_weather", items[1].OfFunctionCall.Name)
				assert.JSONEq(t, `{"location": "Paris, France"}`, items[1].OfFunctionCall.Arguments)
			},
		},
		{
			name: "tool response message",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						&llm.ToolResponsePart{
							ID:     "call_123",
							Name:   "get_weather",
							Result: json.RawMessage(`{"temperature": "22°C", "condition": "sunny"}`),
						},
					},
				},
			},
			validate: func(t *testing.T, items []responses.ResponseInputItemUnionParam) {
				t.Helper()
				require.Len(t, items, 1)

				require.NotNil(t, items[0].OfFunctionCallOutput)
				assert.Equal(t, "call_123", items[0].OfFunctionCallOutput.CallID)
				assert.JSONEq(t, `{"temperature": "22°C", "condition": "sunny"}`, items[0].OfFunctionCallOutput.Output.OfString.Value)
			},
		},
		{
			name: "tool response with error",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						&llm.ToolResponsePart{
							ID:      "call_123",
							Name:    "get_weather",
							IsError: true, Result: json.RawMessage(`{"error":"API rate limit exceeded"}`),
						},
					},
				},
			},
			validate: func(t *testing.T, items []responses.ResponseInputItemUnionParam) {
				t.Helper()
				require.Len(t, items, 1)

				require.NotNil(t, items[0].OfFunctionCallOutput)
				assert.Equal(t, "call_123", items[0].OfFunctionCallOutput.CallID)
				assert.Contains(t, items[0].OfFunctionCallOutput.Output.OfString.Value, "API rate limit exceeded")
			},
		},
		{
			name: "reasoning trace",
			messages: []llm.Message{
				{
					Role: llm.RoleAssistant,
					Content: []llm.Part{
						&llm.ReasoningPart{
							ID:   "reasoning_123",
							Text: "Let me think about this step by step...",
						},
					},
				},
			},
			validate: func(t *testing.T, items []responses.ResponseInputItemUnionParam) {
				t.Helper()
				require.Len(t, items, 1)

				require.NotNil(t, items[0].OfReasoning)
				require.Len(t, items[0].OfReasoning.Summary, 1)
				assert.Equal(t, "Let me think about this step by step...", items[0].OfReasoning.Summary[0].Text)
			},
		},
		{
			name: "mixed content types",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						llm.NewTextPart("Check the weather"),
					},
				},
				{
					Role: llm.RoleAssistant,
					Content: []llm.Part{
						llm.NewTextPart("I'll check that for you."),
						&llm.ToolRequestPart{
							ID:        "call_456",
							Name:      "get_weather",
							Arguments: json.RawMessage(`{"location": "London"}`),
						},
					},
				},
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						&llm.ToolResponsePart{
							ID:     "call_456",
							Name:   "get_weather",
							Result: json.RawMessage(`{"temperature": "15°C"}`),
						},
					},
				},
			},
			validate: func(t *testing.T, items []responses.ResponseInputItemUnionParam) {
				t.Helper()
				require.Len(t, items, 4) // User text + Assistant text + Tool request + Tool response

				// User message
				require.NotNil(t, items[0].OfMessage)
				assert.Equal(t, "Check the weather", items[0].OfMessage.Content.OfString.Value)

				// Assistant text
				require.NotNil(t, items[1].OfMessage)
				assert.Equal(t, "I'll check that for you.", items[1].OfMessage.Content.OfString.Value)

				// Tool request
				require.NotNil(t, items[2].OfFunctionCall)
				assert.Equal(t, "call_456", items[2].OfFunctionCall.CallID)

				// Tool response
				require.NotNil(t, items[3].OfFunctionCallOutput)
				assert.Equal(t, "call_456", items[3].OfFunctionCallOutput.CallID)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			items, err := m.requestMapper.mapMessagesToInputItems(tt.messages)

			if tt.wantErr {
				assert.Error(t, err)
				return
			}

			require.NoError(t, err)

			if tt.validate != nil {
				tt.validate(t, items)
			}
		})
	}
}

func TestReasoningEffort(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	tests := []struct {
		name          string
		model         string
		reasoningOpts []Option
		wantErr       bool
		errContains   string
	}{
		{
			name:          "gpt-5.2 with ReasoningEffortNone (supported)",
			model:         ModelGPT5_2,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortNone)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.2 with ReasoningEffortLow (supported)",
			model:         ModelGPT5_2,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortLow)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.2 with ReasoningEffortMedium (supported)",
			model:         ModelGPT5_2,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortMedium)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.2 with ReasoningEffortHigh (supported)",
			model:         ModelGPT5_2,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortHigh)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.2 with ReasoningEffortMinimal (unsupported)",
			model:         ModelGPT5_2,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortMinimal)},
			wantErr:       true,
			errContains:   "does not support reasoning effort \"minimal\"",
		},
		{
			name:          "gpt-5.2-pro with ReasoningEffortNone (unsupported)",
			model:         ModelGPT5_2Pro,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortNone)},
			wantErr:       true,
			errContains:   "does not support reasoning effort \"none\"",
		},
		{
			name:          "gpt-5.1 with ReasoningEffortNone (supported)",
			model:         ModelGPT5_1,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortNone)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.1 with ReasoningEffortMinimal (unsupported)",
			model:         ModelGPT5_1,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortMinimal)},
			wantErr:       true,
			errContains:   "does not support reasoning effort \"minimal\"",
		},
		{
			name:          "gpt-5 with ReasoningEffortMinimal (supported for older models)",
			model:         ModelGPT5,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortMinimal)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.4 with ReasoningEffortXHigh (supported)",
			model:         ModelGPT5_4,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortXHigh)},
			wantErr:       false,
		},
		{
			name:          "gpt-5.5 with ReasoningEffortMax (unsupported)",
			model:         ModelGPT5_5,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortMax)},
			wantErr:       true,
			errContains:   "does not support reasoning effort \"max\"",
		},
		{
			name:          "gpt-5.4 with ReasoningEffortMinimal (unsupported)",
			model:         ModelGPT5_4,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortMinimal)},
			wantErr:       true,
			errContains:   "does not support reasoning effort \"minimal\"",
		},
		{
			name:          "o3 with ReasoningEffortLow (supported)",
			model:         ModelO3,
			reasoningOpts: []Option{WithReasoningEffort(ReasoningEffortLow)},
			wantErr:       false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			model, err := provider.NewModel(tt.model, tt.reasoningOpts...)

			if tt.wantErr {
				require.Error(t, err)

				if tt.errContains != "" {
					assert.Contains(t, err.Error(), tt.errContains)
				}

				return
			}

			require.NoError(t, err)
			assert.NotNil(t, model)

			// Verify the model has reasoning capability
			assert.True(t, model.Capabilities().Reasoning, "Model should support reasoning")
		})
	}
}

func TestMessageRoleValidation(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("sk-test-key")
	require.NoError(t, err)

	model, err := provider.NewModel(ModelGPT4OMini)
	require.NoError(t, err)

	m, _ := model.(*Model) // Type assertion for testing internal methods

	tests := []struct {
		name        string
		messages    []llm.Message
		wantErr     bool
		errContains string
	}{
		{
			name: "tool response with wrong role (RoleAssistant)",
			messages: []llm.Message{
				{
					Role: llm.RoleAssistant,
					Content: []llm.Part{
						&llm.ToolResponsePart{
							ID:     "call_123",
							Name:   "get_weather",
							Result: json.RawMessage(`{"temp": 72}`),
						},
					},
				},
			},
			wantErr:     true,
			errContains: "tool response parts require RoleUser",
		},
		{
			name: "tool request with wrong role (RoleUser)",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						&llm.ToolRequestPart{
							ID:        "call_123",
							Name:      "get_weather",
							Arguments: json.RawMessage(`{"location": "Paris"}`),
						},
					},
				},
			},
			wantErr:     true,
			errContains: "tool request parts require RoleAssistant",
		},
		{
			name: "multiple tool responses in RoleUser message (valid)",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						&llm.ToolResponsePart{
							ID:     "call_123",
							Name:   "get_weather",
							Result: json.RawMessage(`{"temp": 72}`),
						},
						&llm.ToolResponsePart{
							ID:     "call_456",
							Name:   "get_time",
							Result: json.RawMessage(`{"time": "12:00"}`),
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "tool response in correct role (valid)",
			messages: []llm.Message{
				{
					Role: llm.RoleUser,
					Content: []llm.Part{
						&llm.ToolResponsePart{
							ID:     "call_123",
							Name:   "get_weather",
							Result: json.RawMessage(`{"temp": 72}`),
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "tool request in correct role (valid)",
			messages: []llm.Message{
				{
					Role: llm.RoleAssistant,
					Content: []llm.Part{
						&llm.ToolRequestPart{
							ID:        "call_123",
							Name:      "get_weather",
							Arguments: json.RawMessage(`{"location": "Paris"}`),
						},
					},
				},
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			_, err := m.requestMapper.mapMessagesToInputItems(tt.messages)

			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.errContains)
				assert.ErrorIs(t, err, llm.ErrRequestMapping)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

// TestEveryListedEffortPassesSetup guards WithReasoningEffort's switch: an
// effort an entry lists but the switch lacks is refused at setup with
// "invalid reasoning effort", although the catalogue says the model takes it.
func TestEveryListedEffortPassesSetup(t *testing.T) {
	t.Parallel()

	provider, err := NewProvider("test-api-key")
	require.NoError(t, err)

	for _, offering := range Catalog().All() {
		for _, effort := range offering.Reasoning.Efforts {
			_, err := provider.NewModel(offering.ID, WithReasoningEffort(effort))
			assert.NoError(t, err, "%s: %s", offering.ID, effort)
		}
	}
}
