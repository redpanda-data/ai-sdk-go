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

package anthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"slices"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/internal/shouldretry"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

var (
	_ llm.Model                 = (*Model)(nil)
	_ llm.ReasoningEffortLister = (*Model)(nil)
)

// Model implements the llm.Model interface for Anthropic models.
type Model struct {
	config         *Config
	offering       catalog.Offering
	client         *anthropic.Client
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
// in ascending order. Empty for models without effort control.
func (m *Model) SupportedReasoningEfforts() []llm.ReasoningEffort {
	return slices.Clone(m.offering.Reasoning.Efforts)
}

// Generate performs a single, non-streaming request to the Anthropic Beta Messages API.
func (m *Model) Generate(ctx context.Context, req *llm.Request) (*llm.Response, error) {
	// Convert our unified request to Anthropic Beta Messages API format
	apiReq, err := m.requestMapper.ToProvider(req)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", llm.ErrRequestMapping, err)
	}

	ctx, noRetry := shouldretry.Watch(ctx)

	// Make the API call using Beta Messages API
	response, err := m.client.Beta.Messages.New(ctx, apiReq, option.WithMiddleware(shouldretry.Middleware))
	if err != nil {
		// Double-wrap: ErrAPICall (for backward compat) + classified error (e.g.
		// ErrRateLimitExceeded) so both errors.Is checks work on the same error.
		return nil, llm.WrapAPICall(shouldretry.Apply(classifyError(err), noRetry.Load()))
	}

	// Convert Beta Messages API response back to our format
	return m.responseMapper.FromProvider(response)
}

// GenerateEvents performs a streaming request to the Anthropic Beta Messages API.
// It returns a Go 1.23+ iterator for streaming LLM responses.
//
//nolint:gocyclo // Streaming event handling requires switching on multiple event types
func (m *Model) GenerateEvents(ctx context.Context, req *llm.Request) iter.Seq2[llm.Event, error] {
	return func(yield func(llm.Event, error) bool) {
		// Convert our unified request to Anthropic Beta Messages API format
		apiReq, err := m.requestMapper.ToProvider(req)
		if err != nil {
			yield(nil, fmt.Errorf("%w: %w", llm.ErrRequestMapping, err))
			return
		}

		ctx, noRetry := shouldretry.Watch(ctx)

		// Create streaming request using Beta Messages API
		stream := m.client.Beta.Messages.NewStreaming(ctx, apiReq, option.WithMiddleware(shouldretry.Middleware))
		defer stream.Close() // Automatic cleanup, even on early break

		// Track content blocks for aggregation
		contentBlocks := make(map[int]*contentBlockAccumulator)

		var finalMessage *anthropic.BetaMessage
		stopped := false

		// Process streaming events
		for stream.Next() {
			event := stream.Current()

			switch event.Type {
			case "message_start":
				// Message metadata - store for final response
				e := event.AsMessageStart()
				finalMessage = &e.Message

			case "content_block_start":
				// New content block starting
				e := event.AsContentBlockStart()
				acc := &contentBlockAccumulator{
					index: int(e.Index),
				}

				// Determine block type from Type field
				acc.blockType = e.ContentBlock.Type

				// For tool_use, save the initial data
				switch e.ContentBlock.Type {
				case blockTypeServerToolUse, blockTypeToolSearchResult:
					acc.nativeSearch = json.RawMessage(e.ContentBlock.RawJSON())

				case blockTypeToolUse:
					acc.toolUse = &toolUseData{
						ID:   e.ContentBlock.ID,
						Name: e.ContentBlock.Name,
					}
				case blockTypeThinking:
					acc.thinkingSignature = e.ContentBlock.Signature
					acc.textContent = e.ContentBlock.Thinking
				case blockTypeRedactedThinking:
					// Redacted blocks arrive whole, with no deltas.
					acc.redactedData = e.ContentBlock.Data
				case blockTypeText:
					acc.textContent = e.ContentBlock.Text
				}

				contentBlocks[int(e.Index)] = acc

			case "content_block_delta":
				// Content delta for a specific block
				e := event.AsContentBlockDelta()

				acc, ok := contentBlocks[int(e.Index)]
				if !ok {
					continue
				}

				// Handle different delta types based on Type field
				switch e.Delta.Type {
				case "text_delta":
					if e.Delta.Text != "" {
						// Text delta
						acc.textContent += e.Delta.Text
						if !yield(llm.ContentPartEvent{
							Index: int(e.Index),
							Part:  llm.NewTextPart(e.Delta.Text),
						}, nil) {
							return
						}
					}
				case "thinking_delta":
					if e.Delta.Thinking != "" {
						// Thinking delta (reasoning)
						acc.textContent += e.Delta.Thinking
						if !yield(llm.ContentPartEvent{
							Index: int(e.Index),
							Part: &llm.ReasoningPart{
								Text:      e.Delta.Thinking,
								Signature: acc.thinkingSignature,
							},
						}, nil) {
							return
						}
					}
				case "signature_delta":
					if e.Delta.Signature != "" {
						// Signature for thinking block
						acc.thinkingSignature = e.Delta.Signature
					}
				case "input_json_delta":
					// Tool use arguments delta
					acc.toolArgs += e.Delta.PartialJSON
				}

			case "content_block_stop":
				// Content block completed
				e := event.AsContentBlockStop()

				acc, ok := contentBlocks[int(e.Index)]
				if !ok {
					continue
				}

				if len(acc.nativeSearch) > 0 {
					block, err := acc.searchBlock()
					if err != nil {
						yield(nil, fmt.Errorf("%w: native search block: %w", llm.ErrResponseMapping, err))
						return
					}

					acc.completedSearch = &block
					if part := mapToolSearch(block); part != nil {
						if !yield(llm.ContentPartEvent{Index: int(e.Index), Part: part}, nil) {
							return
						}
					}
				}

				// For tool use blocks, emit the complete tool request
				if acc.blockType == blockTypeToolUse && acc.toolUse != nil {
					argsJSON, ok := llm.FinalizeToolArgs([]byte(acc.toolArgs))
					if !ok {
						// Invalid JSON means the model (or the SDK) emitted a
						// completed tool_use block whose args aren't parseable.
						// Skip rather than wedge every downstream consumer.
						continue
					}

					if !yield(llm.ContentPartEvent{
						Index: int(e.Index),
						Part:  llm.NewToolRequestPart(acc.toolUse.ID, acc.toolUse.Name, argsJSON),
					}, nil) {
						return
					}
				}

			case "message_delta":
				// Message-level metadata updates (usage, stop reason)
				e := event.AsMessageDelta()
				if finalMessage != nil {
					if e.Delta.JSON.StopReason.Valid() {
						finalMessage.StopReason = e.Delta.StopReason
					}

					mergeDeltaUsage(&finalMessage.Usage, e.Usage)
				}

			case "message_stop":
				stopped = true

			default:
				// Unknown event type - ignore.
				// Note: prior to Anthropic SDK v1.22.1, SSE "error" events were delivered
				// as discrete stream events and handled here. Since v1.22.1 the SDK
				// converts them into stream.Err(), which we handle via classifyError below.
				continue
			}
		}

		// Check for transport/cancellation errors
		if err := stream.Err(); err != nil {
			// See Generate for ErrAPICall double-wrap rationale.
			yield(nil, llm.WrapAPICall(shouldretry.Apply(classifyError(err), noRetry.Load())))
			return
		}

		if !stopped || finalMessage == nil {
			yield(nil, llm.WrapAPICall(fmt.Errorf("%w: missing message_start or message_stop", llm.ErrStreamClosed)))
			return
		}

		// Send final event with complete response
		if finalMessage != nil {
			// Build final content from accumulators
			finalContent := make([]anthropic.BetaContentBlockUnion, 0, len(contentBlocks))

			for i := range len(contentBlocks) {
				acc, ok := contentBlocks[i]
				if !ok {
					continue
				}

				switch acc.blockType {
				case blockTypeServerToolUse, blockTypeToolSearchResult:
					if acc.completedSearch != nil {
						finalContent = append(finalContent, *acc.completedSearch)
					}

				case blockTypeText:
					finalContent = append(finalContent, anthropic.BetaContentBlockUnion{
						Type: blockTypeText,
						Text: acc.textContent,
					})

				case blockTypeThinking:
					finalContent = append(finalContent, anthropic.BetaContentBlockUnion{
						Type:      blockTypeThinking,
						Thinking:  acc.textContent,
						Signature: acc.thinkingSignature,
					})

				case blockTypeRedactedThinking:
					finalContent = append(finalContent, anthropic.BetaContentBlockUnion{
						Type: blockTypeRedactedThinking,
						Data: acc.redactedData,
					})

				case blockTypeToolUse:
					if acc.toolUse != nil {
						argsJSON, ok := llm.FinalizeToolArgs([]byte(acc.toolArgs))
						if !ok {
							// Partial tool_use: the stream ended (typically
							// stop_reason=max_tokens) before input_json_delta
							// accumulation finished. Dropping the block keeps
							// invalid JSON out of session state; callers see
							// FinishReasonLength and can retry. Persisting the
							// partial arguments poisons every subsequent
							// replay with "unexpected end of JSON input".
							continue
						}

						finalContent = append(finalContent, anthropic.BetaContentBlockUnion{
							Type:  blockTypeToolUse,
							ID:    acc.toolUse.ID,
							Name:  acc.toolUse.Name,
							Input: argsJSON,
						})
					}
				}
			}

			finalMessage.Content = finalContent

			completeResponse, err := m.responseMapper.FromProvider(finalMessage)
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

// Delta counters are cumulative. Missing fields retain start usage; explicit
// zero values replace it, including providers that report all input at the end.
func mergeDeltaUsage(usage *anthropic.BetaUsage, delta anthropic.BetaMessageDeltaUsage) {
	if delta.JSON.InputTokens.Valid() {
		usage.InputTokens = delta.InputTokens
	}

	if delta.JSON.CacheReadInputTokens.Valid() {
		usage.CacheReadInputTokens = delta.CacheReadInputTokens
	}

	if delta.JSON.CacheCreationInputTokens.Valid() {
		usage.CacheCreationInputTokens = delta.CacheCreationInputTokens
		if usage.CacheCreation.Ephemeral5mInputTokens+usage.CacheCreation.Ephemeral1hInputTokens > delta.CacheCreationInputTokens {
			usage.CacheCreation = anthropic.BetaCacheCreation{}
		}
	}

	if delta.JSON.OutputTokens.Valid() {
		usage.OutputTokens = delta.OutputTokens
	}
}

// contentBlockAccumulator tracks state for a single content block during streaming.
type contentBlockAccumulator struct {
	nativeSearch      json.RawMessage
	completedSearch   *anthropic.BetaContentBlockUnion
	index             int
	blockType         string // "text", "tool_use", "thinking", "redacted_thinking"
	textContent       string
	toolArgs          string
	toolUse           *toolUseData // Store tool use data
	thinkingSignature string
	redactedData      string
}

// toolUseData stores tool use information during streaming.
type toolUseData struct {
	ID   string
	Name string
}

// Search result blocks arrive whole; server search inputs can arrive as deltas.
func (a *contentBlockAccumulator) searchBlock() (anthropic.BetaContentBlockUnion, error) {
	raw := a.nativeSearch
	var block anthropic.BetaContentBlockUnion

	if a.blockType == blockTypeServerToolUse && a.toolArgs != "" {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(raw, &fields); err != nil {
			return block, err
		}

		fields["input"] = json.RawMessage(a.toolArgs)
		var err error

		raw, err = json.Marshal(fields)
		if err != nil {
			return block, err
		}
	}

	err := json.Unmarshal(raw, &block)

	return block, err
}

// ChecksThinkingPrefix reports whether reasoning is bound to the conversation prefix.
func (m *Model) ChecksThinkingPrefix() bool {
	return m.offering.Reasoning.ThinkingPrefixCheck
}
