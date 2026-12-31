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

package llm

import (
	"context"
	"iter"
)

// ProviderID is the provider identifier: the key a provider registers its
// catalog and its pricing under ("openai", "anthropic", "aws.bedrock",
// "gcp.gemini", "gcp.vertex"). It is a named type so a model ID cannot
// reach a provider slot, and so the model catalog and the pricing catalog
// name one concept instead of two.
//
// Take it from the provider package's ProviderName constant rather than
// hand-typing it.
type ProviderID string

// ModelInfo provides metadata about a model.
//
// Use ModelInfo when you only need to query model properties without
// performing any generation. This is useful for model discovery, capability
// checking, and routing decisions.
//
// ModelInfo carries only what the request path needs. Everything else —
// modalities, pricing, lifecycle, facts (release date, knowledge cutoff)
// — lives on the provider's Catalog(): Resolve(model.Name()) returns the
// offering, offering.Facts() the facts. It is not on this interface
// because llm cannot import catalog, and adding a method would break
// every implementor.
//
// Example:
//
//	model := provider.NewModel("gpt-4o")
//	if model.Capabilities().Vision {
//		// This model supports image inputs
//	}
type ModelInfo interface {
	// Name returns the identifier this instance was constructed with —
	// the catalog's offering ID ("gpt-5.4"), possibly a timestamped
	// snapshot ("claude-sonnet-4-5-20250929"). It is invokable, not a
	// display name; resolve it with Catalog().Resolve.
	Name() string

	// Provider returns the AI provider serving this model ("openai",
	// "anthropic", "gcp.gemini"). This is useful for observability,
	// routing decisions, and provider-specific handling.
	Provider() ProviderID

	// Capabilities returns what features this model supports.
	// Use this to check if specific features are available before making requests
	// that depend on them (e.g., streaming, tool calls, vision).
	Capabilities() ModelCapabilities

	// Constraints returns the model's validation rules and limitations.
	// This includes the maximum context window size, temperature range,
	// supported parameters, and other model-specific constraints.
	Constraints() ModelConstraints
}

// Generator provides non-streaming text generation capabilities.
//
// Use Generator when you need the complete response at once, such as for
// simple question-answering, classification tasks, or when building batch
// processing systems.
//
// Generator provides LLM generation capabilities for creating responses.
type Generator interface {
	// Generate performs a single, non-streaming request and returns the complete response.
	//
	// The context can be used for cancellation and timeouts. If the context is cancelled,
	// the request will be aborted and context.Canceled will be returned.
	//
	// Error Handling:
	//
	// Provider errors return *ProviderError with categorized sentinel errors:
	//   - ErrRateLimitExceeded: Retryable with exponential backoff
	//   - ErrInvalidInput: Not retryable, caller must fix input
	//   - ErrContextOverflow: A specific ErrInvalidInput — input does not fit
	//     the context window; shorten or restart the conversation
	//   - ErrContentPolicyViolation: Not retryable, policy violation
	//   - ErrServerError: Transient provider issue, usually retryable
	//
	// Check retryability with IsRetryable, not with these sentinels. A
	// provider marks an error not retryable when the response has
	// x-should-retry: false, whatever its category.
	//
	// SDK errors return standard errors:
	//   - ErrRequestMapping: Request conversion failed
	//   - ErrResponseMapping: Response conversion failed
	//   - ErrInvalidConfig: Provider configuration is invalid
	//
	// Example with error handling:
	//
	//	response, err := model.Generate(ctx, &llm.Request{
	//		Messages: []llm.Message{{
	//			Role:    llm.RoleUser,
	//			Content: []*llm.Part{llm.NewTextPart("Hello!")},
	//		}},
	//	})
	//	if err != nil {
	//		// Check error category with errors.Is()
	//		if errors.Is(err, llm.ErrRateLimitExceeded) {
	//			// Retry with exponential backoff
	//			return retryWithBackoff(ctx, model, request)
	//		} else if errors.Is(err, llm.ErrInvalidInput) {
	//			// Don't retry - fix the input
	//			return fmt.Errorf("invalid request: %w", err)
	//		}
	//
	//		// Get provider-specific details with type assertion
	//		if perr, ok := err.(*llm.ProviderError); ok {
	//			log.Printf("Provider error [%s]: %s", perr.Code, perr.Message)
	//		}
	//		return err
	//	}
	//
	//	// Check if response is complete
	//	if response.FinishReason != llm.FinishReasonStop {
	//		log.Printf("Response incomplete: %s", response.FinishReason)
	//	}
	Generate(ctx context.Context, req *Request) (*Response, error)
}

// EventsGenerator provides streaming text generation capabilities.
//
// Use EventsGenerator when you need real-time response streaming, such as for
// interactive chat applications, live content generation, or when you want to
// display partial results to users as they become available.
type EventsGenerator interface {
	// GenerateEvents returns an iterator for streaming LLM responses.
	// Iteration ends naturally after a final StreamEndEvent, or early if the consumer
	// breaks out of the loop. Resource cleanup is automatic in both cases.
	//
	// The iterator yields (event, nil) for successful events or (nil, err) for fatal
	// transport/mapping failures. Always check err on each iteration.
	//
	// Error Handling:
	//
	// Three types of errors are communicated through the iterator:
	//
	// 1. Recoverable warnings (ErrorEvent):
	//   - Yielded as (ErrorEvent{...}, nil)
	//   - Non-terminal, streaming continues
	//   - Log or handle as appropriate for your application
	//
	// 2. Terminal provider errors (StreamEndEvent.Error):
	//   - Yielded as (StreamEndEvent{Error: err}, nil)
	//   - Final event, indicates completion with error
	//   - Check with errors.Is():
	//     * ErrRateLimitExceeded: Retryable with backoff
	//     * ErrInvalidInput: Not retryable, fix input
	//     * ErrContextOverflow: A specific ErrInvalidInput — shorten or
	//       restart the conversation
	//     * ErrContentPolicyViolation: Not retryable, policy violation
	//     * ErrServerError: Transient issue, usually retryable (check with
	//       IsRetryable)
	//
	// 3. Fatal transport/mapping errors:
	//   - Yielded as (nil, err)
	//   - Stops iteration immediately
	//   - Check with errors.Is():
	//     * ErrRequestMapping: Request conversion failed
	//     * ErrResponseMapping: Response parsing failed
	//     * ErrAPICall: Network or transport failure
	//     * context.Canceled: Context was cancelled
	//
	// Example usage:
	//
	//	for event, err := range model.GenerateEvents(ctx, request) {
	//		if err != nil {
	//			return fmt.Errorf("stream failed: %w", err)
	//		}
	//
	//		switch e := event.(type) {
	//		case llm.ContentPartEvent:
	//			// Handle streaming content (text, tool calls, reasoning)
	//			fmt.Print(e.Part.Text())
	//
	//		case llm.ErrorEvent:
	//			// Handle recoverable warnings
	//			log.Printf("warning [%s]: %s", e.Code, e.Message)
	//
	//		case llm.StreamEndEvent:
	//			// Handle completion
	//			if e.Error != nil {
	//				// Provider returned an error
	//				if errors.Is(e.Error, llm.ErrRateLimitExceeded) {
	//					return retryWithBackoff(ctx, model, request)
	//				}
	//				return e.Error
	//			}
	//			// Success - e.Response contains usage stats and finish reason
	//			log.Printf("usage: %+v", e.Response.Usage)
	//		}
	//	}
	//	// Cleanup happens automatically, even on early break/return!
	//
	// For advanced use cases requiring fine-grained control, use iter.Pull2:
	//
	//	next, stop := iter.Pull2(model.GenerateEvents(ctx, request))
	//	defer stop()
	//
	//	for {
	//		event, err, ok := next()
	//		if !ok {
	//			break
	//		}
	//		if err != nil {
	//			return err
	//		}
	//		// Handle event with fine-grained control
	//	}
	GenerateEvents(ctx context.Context, req *Request) iter.Seq2[Event, error]
}

// Model represents the complete interface for interacting with AI models.
// It combines metadata, generation, and streaming capabilities into a single interface.
//
// All provider implementations must support both streaming and non-streaming generation.
// If a provider doesn't support streaming, GenerateStream should return ErrUnsupportedFeature.
//
// Design Note: Consumer code should prefer the narrowest interface needed:
//   - Use ModelInfo when you only need metadata
//   - Use Generator when you only need non-streaming generation
//   - Use StreamGenerator when you only need streaming
//   - Use Model when you need the complete feature set
//
// Example usage patterns:
//
//	// Prefer narrow interfaces in function signatures:
//	func processText(gen llm.Generator) { ... }
//	func streamChat(sg llm.StreamGenerator) { ... }
//
//	// Use type assertions for optional streaming:
//	if sg, ok := model.(llm.StreamGenerator); ok {
//		return streamResponse(sg)
//	}
//	return batchResponse(model)
type Model interface {
	ModelInfo
	Generator
	EventsGenerator
}

// ToolAttachmentSupport optionally narrows Vision support for tool results.
// The agent passes normalized MIME types such as "image/png".
type ToolAttachmentSupport interface {
	SupportsToolAttachment(mimeType string) bool
}

// ThinkingPrefixChecker reports whether replayed reasoning depends on the
// exact preceding messages. Agents must discard affected reasoning after edits.
type ThinkingPrefixChecker interface {
	ChecksThinkingPrefix() bool
}
