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
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"slices"

	"github.com/google/uuid"
	"google.golang.org/genai"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/internal/shouldretry"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

var (
	_ llm.Model                 = (*Model)(nil)
	_ llm.ReasoningEffortLister = (*Model)(nil)
)

// Model implements the llm.Model interface for Google Gemini models.
type Model struct {
	config         *Config
	offering       catalog.Offering
	client         *genai.Client
	requestMapper  *RequestMapper
	responseMapper *ResponseMapper
}

// Name returns the model identifier.
func (m *Model) Name() string {
	return m.config.ModelName
}

// Provider returns the provider of the model's offering.
func (m *Model) Provider() llm.ProviderID {
	return m.offering.Provider()
}

// Capabilities returns what features this model supports.
func (m *Model) Capabilities() llm.ModelCapabilities {
	return m.offering.Capabilities
}

// Constraints returns the model's validation rules and limitations.
func (m *Model) Constraints() llm.ModelConstraints {
	return m.offering.Constraints
}

// SupportedReasoningEfforts returns the reasoning efforts this model accepts,
// in ascending order. Empty for Gemini 2.5 models, which use token budgets
// instead — see WithThinkingBudget.
func (m *Model) SupportedReasoningEfforts() []llm.ReasoningEffort {
	return slices.Clone(m.offering.Reasoning.Efforts)
}

// Generate performs a single, non-streaming request to the Google API.
func (m *Model) Generate(ctx context.Context, req *llm.Request) (*llm.Response, error) {
	// Convert our unified request to Google API format
	contents, config, err := m.requestMapper.ToProvider(req)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", llm.ErrRequestMapping, err)
	}

	// Determine which model name to use (custom override if set, otherwise the configured model)
	modelName := m.config.ModelName
	if m.config.CustomModelName != "" {
		modelName = m.config.CustomModelName
	}

	ctx, noRetry := shouldretry.Watch(ctx)

	// Make the API call
	response, err := m.client.Models.GenerateContent(ctx, modelName, contents, config)
	if err != nil {
		// Double-wrap: see anthropic/model.go Generate for rationale.
		return nil, llm.WrapAPICall(shouldretry.Apply(classifyError(err), noRetry.Load()))
	}

	// Convert Gemini response back to our format
	return m.responseMapper.FromProvider(response)
}

// GenerateEvents performs a streaming request to the Google API.
// It returns a Go 1.23+ iterator for streaming LLM responses.
func (m *Model) GenerateEvents(ctx context.Context, req *llm.Request) iter.Seq2[llm.Event, error] {
	return func(yield func(llm.Event, error) bool) {
		// Convert our unified request to Google API format
		contents, config, err := m.requestMapper.ToProvider(req)
		if err != nil {
			yield(nil, fmt.Errorf("%w: %w", llm.ErrRequestMapping, err))
			return
		}

		// Determine which model name to use (custom override if set, otherwise the configured model)
		modelName := m.config.ModelName
		if m.config.CustomModelName != "" {
			modelName = m.config.CustomModelName
		}

		ctx, noRetry := shouldretry.Watch(ctx)

		// Create streaming request
		stream := m.client.Models.GenerateContentStream(ctx, modelName, contents, config)

		// Track accumulated content for final response
		var allParts []*genai.Part
		var finalResponse *genai.GenerateContentResponse
		var finalCandidate *genai.Candidate
		var modelVersion string

		// Process streaming events
		for response, err := range stream {
			if err != nil {
				// Double-wrap: see anthropic/model.go Generate for rationale.
				yield(nil, llm.WrapAPICall(shouldretry.Apply(classifyError(err), noRetry.Load())))
				return
			}

			// Store the last response for final event
			finalResponse = response

			// Keep the last reported model version, since a chunk may leave it empty
			if response.ModelVersion != "" {
				modelVersion = response.ModelVersion
			}

			// Process each candidate (typically only one)
			if len(response.Candidates) == 0 {
				continue
			}

			candidate := response.Candidates[0]

			finalCandidate = candidate
			if candidate.Content == nil || len(candidate.Content.Parts) == 0 {
				continue
			}

			// Accumulate parts for final response
			allParts = append(allParts, candidate.Content.Parts...)

			// Process each part and emit events
			for idx, part := range candidate.Content.Parts {
				var event llm.Event

				switch {
				case part.Text != "":
					if part.Thought {
						// Thinking/reasoning part
						event = llm.ContentPartEvent{
							Index: idx,
							Part: &llm.ReasoningPart{
								Text:      part.Text,
								Signature: string(part.ThoughtSignature),
							},
						}
					} else {
						// Regular text delta
						event = llm.ContentPartEvent{
							Index: idx,
							Part:  llm.NewTextPart(part.Text),
						}
					}

				case part.FunctionCall != nil:
					// Tool call event
					// Convert arguments to JSON
					argsJSON, err := m.marshalFunctionArgs(part.FunctionCall.Args)
					if err != nil {
						yield(llm.ErrorEvent{
							Message: fmt.Sprintf("failed to marshal function call args: %v", err),
						}, nil)

						return
					}

					// Generate ID if not provided by Gemini (using cmp.Or pattern from fantasy)
					id := cmp.Or(part.FunctionCall.ID, uuid.New().String())

					toolPart := llm.NewToolRequestPart(id, part.FunctionCall.Name, argsJSON)

					// Preserve thought signature for Gemini 3 Pro multi-turn conversations
					// Gemini 3 Pro requires thought signatures to be passed back during function calling
					if len(part.ThoughtSignature) > 0 {
						toolPart.Metadata = map[string]any{
							metadataKeyThoughtSignature: part.ThoughtSignature,
						}
					}

					event = llm.ContentPartEvent{
						Index: idx,
						Part:  toolPart,
					}

				default:
					continue
				}

				if !yield(event, nil) {
					return
				}
			}
		}

		// Send final event with complete response
		if finalResponse != nil {
			// Reconstruct the final response with all accumulated parts
			reconstructed := &genai.GenerateContentResponse{
				ResponseID:    finalResponse.ResponseID,
				ModelVersion:  modelVersion,
				UsageMetadata: finalResponse.UsageMetadata,
			}

			// The last chunk may contain only usage, and a finishing candidate
			// may have no content. Rebuild from the last candidate and all parts.
			if finalCandidate != nil {
				candidate := *finalCandidate
				candidate.Content = &genai.Content{Role: genai.RoleModel, Parts: allParts}
				reconstructed.Candidates = []*genai.Candidate{&candidate}
			}

			completeResponse, err := m.responseMapper.FromProvider(reconstructed)
			if err != nil {
				yield(llm.StreamEndEvent{
					Error: fmt.Errorf("%w: %w", llm.ErrResponseMapping, err),
				}, nil)
			} else {
				yield(llm.StreamEndEvent{
					Response: completeResponse,
				}, nil)
			}
		}
	}
}

// marshalFunctionArgs is a helper to marshal function arguments/responses.
func (m *Model) marshalFunctionArgs(args map[string]any) ([]byte, error) {
	if args == nil {
		return []byte("{}"), nil
	}

	return json.Marshal(args)
}

// SupportsToolAttachment reports whether this model accepts the given tool result image.
func (m *Model) SupportsToolAttachment(mimeType string) bool {
	return m.Capabilities().Vision && slices.Contains(geminiImageTypes, mimeType)
}
