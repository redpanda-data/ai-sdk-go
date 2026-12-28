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

// Package vertex is the model catalog, pricing, and location-availability
// data for Google Vertex AI, and an llm.Model for its Gemini and Claude
// models (Provider.NewModel).
package vertex

import (
	"sync"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/pricing"
)

// ProviderName is the catalog key Provider.Name() returns; see
// pricing.ProviderKey. It mirrors Bedrock's "aws.bedrock" — cloud, then surface.
const ProviderName = "gcp.vertex"

// Vertex model IDs are exactly the model segment of a Vertex resource path,
// publishers/{publisher}/models/{model}.
const (
	ModelGemini4Hydrogen = "gemini-4-hydrogen"
	ModelGemini4Argon    = "gemini-4-argon"
	ModelGemini38Flash   = "gemini-3.8-flash"
	// Deprecated: Google retires Gemini 3.7 Flash on 2027-01-28. Use
	// [ModelGemini4Hydrogen].
	ModelGemini37Flash = "gemini-3.7-flash"
	// Deprecated: Google retires Gemini 3.6 Flash on 2026-11-19. Use
	// [ModelGemini4Hydrogen].
	ModelGemini36Flash       = "gemini-3.6-flash"
	ModelGemini35Flash       = "gemini-3.5-flash"
	ModelGemini35FlashLite   = "gemini-3.5-flash-lite"
	ModelGemini31FlashLite   = "gemini-3.1-flash-lite"
	ModelGemini31ProPreview  = "gemini-3.1-pro-preview"
	ModelGemini3FlashPreview = "gemini-3-flash-preview"
	// Deprecated: Google retires Gemini 2.5 Pro on 2026-10-20. Use
	// [ModelGemini38Flash] or [ModelGemini35Flash].
	ModelGemini25Pro = "gemini-2.5-pro"
	// Deprecated: Google retires Gemini 2.5 Flash on 2026-10-20. Use
	// [ModelGemini38Flash], [ModelGemini35FlashLite] or
	// [ModelGemini31FlashLite].
	ModelGemini25Flash = "gemini-2.5-flash"
	// Deprecated: Google retires Gemini 2.5 Flash-Lite on 2026-10-20. Use
	// [ModelGemini38Flash] or [ModelGemini31FlashLite].
	ModelGemini25FlashLite = "gemini-2.5-flash-lite"
	ModelClaudeFable52     = "claude-fable-5-2"
	ModelClaudeFable51     = "claude-fable-5-1"
	ModelClaudeFable5      = "claude-fable-5"
	ModelClaudeOpus56      = "claude-opus-5-6"
	ModelClaudeOpus55      = "claude-opus-5-5"
	ModelClaudeOpus5       = "claude-opus-5"
	ModelClaudeOpus48      = "claude-opus-4-8"
	ModelClaudeOpus47      = "claude-opus-4-7"
	ModelClaudeOpus46      = "claude-opus-4-6"
	// Deprecated: Google retires Claude Opus 4.5 on 2027-01-22. Use
	// [ModelClaudeOpus56].
	ModelClaudeOpus45   = "claude-opus-4-5@20251101"
	ModelClaudeSonnet56 = "claude-sonnet-5-6"
	ModelClaudeSonnet55 = "claude-sonnet-5-5"
	ModelClaudeSonnet5  = "claude-sonnet-5"
	ModelClaudeSonnet46 = "claude-sonnet-4-6"
	// Deprecated: Google retired Claude Sonnet 4.5 on 2026-11-30. Use
	// [ModelClaudeSonnet56].
	ModelClaudeSonnet45 = "claude-sonnet-4-5@20250929"
	ModelClaudeHaiku55  = "claude-haiku-5-5"
	// Deprecated: Google retires Claude Haiku 4.5 on 2027-02-28. Use
	// [ModelClaudeHaiku55].
	ModelClaudeHaiku45 = "claude-haiku-4-5"
)

// ReasoningEffort controls how much work a model spends on reasoning before
// it answers. The constants below declare the values Vertex models accept
// and are the source of truth for Vertex. Gemini's thinking levels are
// minimal/low/medium/high, and Claude's are low/medium/high/xhigh/max. A
// model may take only some of them, or none. Catalog().Resolve(id) reports
// a model's efforts in Reasoning.Efforts. NewModel validates the subset a
// specific model supports against the model catalog.
type ReasoningEffort = llm.ReasoningEffort

const (
	// ReasoningEffortMinimal spends the least effort while keeping thinking
	// enabled. Gemini only.
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	// ReasoningEffortLow biases the model toward fast, shallow reasoning.
	// Gemini and Claude.
	ReasoningEffortLow ReasoningEffort = "low"
	// ReasoningEffortMedium is the balanced middle setting. Gemini and Claude.
	ReasoningEffortMedium ReasoningEffort = "medium"
	// ReasoningEffortHigh biases the model toward deep reasoning. Gemini and
	// Claude.
	ReasoningEffortHigh ReasoningEffort = "high"
	// ReasoningEffortXHigh spends very high effort. Gemini 4 Hydrogen and
	// Claude.
	ReasoningEffortXHigh ReasoningEffort = "xhigh"
	// ReasoningEffortMax removes all effort ceilings. Claude only.
	ReasoningEffortMax ReasoningEffort = "max"
)

// geminiReasoningEfforts is the thinking-level vocabulary shared by
// catalogued Gemini models on Vertex, matching the Gemini-API provider's
// set (providers/google/models.go).
var geminiReasoningEfforts = []llm.ReasoningEffort{
	ReasoningEffortMinimal, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh,
}

// geminiNoMinimalReasoningEfforts drops minimal: the Gemini 3.7 Flash, 3.8
// Flash, and 4 Argon model pages say an explicit MINIMAL returns an error.
var geminiNoMinimalReasoningEfforts = []llm.ReasoningEffort{
	ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh,
}

// geminiXHighReasoningEfforts adds XHIGH: the Gemini 4 Hydrogen model page
// lists LOW, MEDIUM, HIGH and XHIGH, and MINIMAL returns HTTP 400.
var geminiXHighReasoningEfforts = []llm.ReasoningEffort{
	ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh,
}

// geminiCaps is the capability set shared by every catalogued Gemini
// model on Vertex, matching the Gemini-API provider's set.
var geminiCaps = llm.ModelCapabilities{
	Streaming:        true,
	Tools:            true,
	JSONMode:         true, // via response_mime_type
	StructuredOutput: true,
	Vision:           true,
	Audio:            true,
	MultiTurn:        true,
	SystemPrompts:    true,
	Reasoning:        true,
}

var geminiModalities = catalog.Modalities{
	Input: []catalog.Modality{
		catalog.ModalityText, catalog.ModalityImage, catalog.ModalityAudio,
		catalog.ModalityVideo, catalog.ModalityDocument,
	},
	Output: []catalog.Modality{catalog.ModalityText},
}

// geminiParams is the request-parameter surface shared by catalogued
// Gemini models.
var geminiParams = []string{"temperature", "top_p", "top_k", "max_tokens", "stop", "presence_penalty", "frequency_penalty"}

// geminiNoPenaltyParams is for models that return an error on a custom
// frequency or presence penalty: Gemini 3.6 Flash and later, per the
// content-generation parameters page, and 3.5 Flash-Lite, per its model
// page (both read 2026-09-28).
var geminiNoPenaltyParams = []string{"temperature", "top_p", "top_k", "max_tokens", "stop"}

// claudeCaps is the capability set shared by catalogued Claude models on
// Vertex. JSONMode is false because Claude has no schemaless JSON mode;
// structured output is via output_config with a json_schema. Hosted tool
// search is off here and opted into per entry with claudeCapsWithToolSearch,
// so a new model fails closed to local discovery until a call on Vertex shows
// it works.
var claudeCaps = llm.ModelCapabilities{
	Streaming:        true,
	Tools:            true,
	StructuredOutput: true,
	Vision:           true,
	MultiTurn:        true,
	SystemPrompts:    true,
	Reasoning:        true,
}

// claudeCapsWithToolSearch is claudeCaps plus hosted tool search. A
// rawPredict call at global on 2026-09-29 returned a tool_search_tool_result
// for both tool types on four models, which showed that Vertex serves tool
// search. The other flags were copied from Anthropic's tool-search list. A
// model leaves tool search here when Anthropic drops it (RULES.md
// capped-at-vendor); turning it on takes a person's call on Vertex
// (TestVertexToolSearchNeedsAnthropic; the reconcile-models skill's
// hosts/vertex.md).
var claudeCapsWithToolSearch = func() llm.ModelCapabilities {
	caps := claudeCaps
	caps.ToolSearchProtocol = llm.ToolSearchProtocolAnthropic

	return caps
}()

var claudeAllEfforts = []llm.ReasoningEffort{
	ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax,
}

var claudeModalities = catalog.Modalities{
	Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityDocument},
	Output: []catalog.Modality{catalog.ModalityText},
}

var catalogOnce = sync.OnceValue(func() *catalog.Catalog {
	return catalog.MustNew(ProviderName, entries())
})

// Catalog returns the validated Vertex model catalog: every offering with
// its capabilities, constraints, modalities, reasoning controls, pricing,
// and lifecycle. It is shared and immutable, so reads return deep copies.
func Catalog() *catalog.Catalog {
	return catalogOnce()
}

var (
	geminiWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolGeminiGenerateContent, Transport: catalog.WireTransportVertex},
	}
	claudeWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportVertex},
	}
	// Vertex counts Claude tokens at publishers/anthropic/models/count-tokens:rawPredict
	// with the model named in the body. Every Claude entry here is on Google's list:
	// https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/count-tokens
	claudeTokenCounting = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportVertex},
	}
)

// entries returns the authored Vertex catalog. Rates are
// USD-per-million-tokens from Google's pricing pages, Gemini's and Claude's
// (not Anthropic's list prices):
//
//	https://cloud.google.com/model-garden/pricing
//	https://cloud.google.com/model-garden/partner-models/pricing
//
// Capabilities and constraints mirror the same models in the Gemini-API and
// Anthropic-direct catalogs, with four exceptions. Only Claude Fable 5.2
// offers speed; it is the one Claude model page that documents fast mode and
// its price. Gemini 3.7
// and 3.8 Flash take no presence or frequency penalty, which the Gemini-API
// catalog lists. Claude Opus 4.5, Sonnet 4.5 and Haiku 4.5 take a manual
// thinking budget, which the Anthropic-direct catalog does not set. Claude
// tool search can be off where Anthropic-direct has it on: a new entry
// starts with claudeCaps, and a person turns it on once a call on Vertex
// returns a tool search result (the reconcile-models skill's
// hosts/vertex.md).
// The four preserved-thinking models also enforce prefix checks on Google
// Cloud; see platform.claude.com/docs/en/build-with-claude/preserved-thinking
// (verified 2026-10-21). Their flags drive the shared Anthropic mapper.
//
// Lifecycle does not mirror them: each entry's Available is when Vertex
// began serving the model (its model page's Release date). Retires is set
// only where Google announced a shutdown date; a "not sooner than" floor
// leaves it unset.
func entries() []catalog.Entry {
	return []catalog.Entry{
		{
			ID:           ModelGemini4Hydrogen,
			Model:        catalog.ModelGemini4Hydrogen,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// The 1M window is shared by input and output. 65536 is the
			// foreground output cap, streaming or non-streaming; long decode
			// (v1beta1 only) extends it to the full window. Custom temperature,
			// top_p, and top_k are ignored (docs.cloud.google.com/gemini-
			// enterprise-agent-platform/models/gemini/4-hydrogen, read
			// 2026-11-16).
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiNoPenaltyParams,
			},
			// The model page lists LOW, MEDIUM, HIGH (default) and XHIGH;
			// thinking_budget and MINIMAL return HTTP 400
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// gemini/4-hydrogen, read 2026-11-23).
			Reasoning: catalog.ReasoningSupport{Efforts: geminiXHighReasoningEfforts},
			// Release date November 12, 2026, "No retirement date announced"
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// model-versions, read 2026-11-16).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-11-12")},
			Pricing: gemini4HydrogenPricing(),
		},
		{
			ID:           ModelGemini4Argon,
			Model:        catalog.ModelGemini4Argon,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// The 1M window is shared by input and output. 65536 is the
			// synchronous output cap; long decode (v1beta1 only) extends it
			// to the full window. Custom temperature, top_p, and top_k are
			// ignored; penalties return HTTP 400.
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiNoPenaltyParams,
			},
			// LOW, MEDIUM (default), HIGH; thinking_budget returns HTTP 400.
			Reasoning: catalog.ReasoningSupport{Efforts: geminiNoMinimalReasoningEfforts},
			// Gemini 4 Argon GA, release date 2026-10-13, on the model page
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// gemini/4-argon, read 2026-10-14). No retirement published.
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-10-13")},
			Pricing: gemini4ArgonPricing(),
		},
		{
			ID:           ModelGemini38Flash,
			Model:        catalog.ModelGemini38Flash,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiNoPenaltyParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiNoMinimalReasoningEfforts},
			// Gemini 3.8 Flash GA on the model page (docs.cloud.google.com/
			// gemini-enterprise-agent-platform/models/gemini/3-8-flash, read
			// 2026-09-22). No retirement published.
			Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-02")},
			// Same introductory rates and regional premium as 3.6 Flash, at
			// each served non-global location (locations.go).
			Pricing: geminiFlashPricing("us", "eu", "northamerica-northeast1", "asia-northeast1"),
		},
		{
			ID:           ModelGemini37Flash,
			Model:        catalog.ModelGemini37Flash,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiNoPenaltyParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiNoMinimalReasoningEfforts},
			// Gemini 3.7 Flash retires on January 28, 2027, a bare date on
			// model-versions and the model page (docs.cloud.google.com/gemini-
			// enterprise-agent-platform/models/model-versions, read 2026-11-04).
			// model-versions now names gemini-4-hydrogen as the replacement
			// (read 2026-12-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-08-13"),
				Retires:    catalog.MustDate("2027-01-28"),
				ReplacedBy: ModelGemini4Hydrogen,
			},
			Pricing: geminiFlashPricing("us", "eu"),
		},
		{
			ID:           ModelGemini36Flash,
			Model:        catalog.ModelGemini36Flash,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiNoPenaltyParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiReasoningEfforts},
			// Gemini 3.6 Flash retires on November 19, 2026, a bare date on
			// model-versions and the model page (docs.cloud.google.com/gemini-
			// enterprise-agent-platform/models/model-versions, read 2026-11-04).
			// model-versions now names gemini-4-hydrogen as the replacement
			// (read 2026-12-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-07-21"),
				Retires:    catalog.MustDate("2026-11-19"),
				ReplacedBy: ModelGemini4Hydrogen,
			},
			Pricing: geminiFlashPricing("us", "eu"),
		},
		{
			ID:           ModelGemini35Flash,
			Model:        catalog.ModelGemini35Flash,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiReasoningEfforts},
			// Gemini 3.5 Flash GA, retirement "May 19, 2027 or later" (a floor) on
			// the model page (docs.cloud.google.com/gemini-enterprise-agent-platform/
			// models/gemini/3-5-flash, read 2026-09-28).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-05-19")},
			Pricing: gemini35FlashPricing(),
		},
		{
			ID:           ModelGemini35FlashLite,
			Model:        catalog.ModelGemini35FlashLite,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiNoPenaltyParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiReasoningEfforts},
			// Gemini 3.5 Flash-Lite GA, retirement "July 21, 2027 or later" (a floor)
			// on the model page (docs.cloud.google.com/gemini-enterprise-agent-
			// platform/models/gemini/3-5-flash-lite, read 2026-09-28).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-07-21")},
			Pricing: gemini35FlashLitePricing(),
		},
		{
			ID:           ModelGemini31FlashLite,
			Model:        catalog.ModelGemini31FlashLite,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiReasoningEfforts},
			// Gemini 3.1 Flash-Lite GA, retirement "May 7, 2027 or later" (a floor)
			// on the model page (docs.cloud.google.com/gemini-enterprise-agent-
			// platform/models/gemini/3-1-flash-lite, read 2026-09-22).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-05-07")},
			Pricing: geminiFlashLitePricing(),
		},
		{
			ID:           ModelGemini31ProPreview,
			Model:        catalog.ModelGemini31ProPreview,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			// Thinking cannot be turned off; high is the default.
			Reasoning: catalog.ReasoningSupport{Efforts: []llm.ReasoningEffort{
				ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh,
			}},
			// Gemini 3.1 Pro public preview on the model page (docs.cloud.google.com/
			// gemini-enterprise-agent-platform/models/gemini/3-1-pro, read
			// 2026-09-28). No retirement published.
			Life: catalog.Lifecycle{
				Stage:     catalog.StagePreview,
				Available: catalog.MustDate("2026-02-19"),
			},
			// Served at global only. Standard rates from the pricing page, read
			// 2026-09-28.
			Pricing: pricing.TieredInfo(
				pricing.NewRates(2.00, 12.00, 0.20),
				pricing.Bracket{
					MinContextTokens: 200_001,
					Rates:            pricing.NewRates(4.00, 18.00, 0.40),
				},
			),
		},
		{
			ID:           ModelGemini3FlashPreview,
			Model:        catalog.ModelGemini3FlashPreview,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			Reasoning: catalog.ReasoningSupport{Efforts: geminiReasoningEfforts},
			// Gemini 3 Flash public preview on the model page (docs.cloud.google.com/
			// gemini-enterprise-agent-platform/models/gemini/3-flash, read
			// 2026-09-28). No retirement published.
			Life: catalog.Lifecycle{
				Stage:     catalog.StagePreview,
				Available: catalog.MustDate("2025-12-17"),
			},
			// Served at global only. The pricing page's Standard table omits this
			// model's output row (read 2026-09-28); the Cloud Billing Catalog
			// publishes all three rates for Vertex AI (service C7E2-9256-1C43,
			// region global, read 2026-09-28): input SKU 7EBE-3B46-F75C,
			// output SKU 0127-F0B7-365E, cache read SKU E5C2-A033-7712.
			Pricing: pricing.FlatInfo(0.50, 3.00, 0.05),
		},
		{
			ID:           ModelGemini25Pro,
			Model:        catalog.ModelGemini25Pro,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			// The thinking budget on 2.5 Pro is 128 to 32,768 tokens.
			Reasoning: catalog.ReasoningSupport{Adaptive: true, Budget: true},
			// Gemini 2.5 Pro GA on the model page
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// gemini/2-5-pro, read 2026-09-28). Retires is the bare retirement
			// date on that page and on model-versions, both last updated
			// 2026-09-25. Google may extend it but won't move it earlier
			// (model-versions). ReplacedBy is the first replacement
			// model-versions lists, "gemini-3.8-flash or gemini-3.5-flash"
			// (last updated 2026-10-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-06-17"),
				Retires:    catalog.MustDate("2026-10-20"),
				ReplacedBy: ModelGemini38Flash,
			},
			// Flat across locations.
			Pricing: pricing.TieredInfo(
				pricing.NewRates(1.25, 10.00, 0.125),
				pricing.Bracket{
					MinContextTokens: 200_001,
					Rates:            pricing.NewRates(2.50, 15.00, 0.25),
				},
			),
		},
		{
			ID:           ModelGemini25Flash,
			Model:        catalog.ModelGemini25Flash,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			Reasoning: catalog.ReasoningSupport{Adaptive: true, Budget: true},
			// Gemini 2.5 Flash GA on the model page
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// gemini/2-5-flash, read 2026-09-28). Retires is the bare
			// retirement date on the model page and model-versions.
			// ReplacedBy is the first replacement model-versions lists,
			// "gemini-3.8-flash or gemini-3.5-flash-lite or
			// gemini-3.1-flash-lite" (last updated 2026-10-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-06-17"),
				Retires:    catalog.MustDate("2026-10-20"),
				ReplacedBy: ModelGemini38Flash,
			},
			// Text/image/video rate only; audio input is $1.00.
			Pricing: pricing.FlatInfo(0.30, 2.50, 0.03),
		},
		{
			ID:           ModelGemini25FlashLite,
			Model:        catalog.ModelGemini25FlashLite,
			WireAPIs:     geminiWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // 64K output tokens
				SupportedParams:  geminiParams,
			},
			Reasoning: catalog.ReasoningSupport{Adaptive: true, Budget: true},
			// Gemini 2.5 Flash-Lite GA on the model page
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// gemini/2-5-flash-lite, read 2026-09-28). Retires is the bare
			// retirement date on the model page and model-versions.
			// ReplacedBy is the first replacement model-versions lists,
			// "gemini-3.8-flash or gemini-3.1-flash-lite or Gemma 4" (last
			// updated 2026-10-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-07-22"),
				Retires:    catalog.MustDate("2026-10-20"),
				ReplacedBy: ModelGemini38Flash,
			},
			// Text/image/video rate only; audio input is $0.30.
			Pricing: pricing.FlatInfo(0.10, 0.40, 0.01),
		},
		{
			ID:            ModelClaudeFable52,
			Model:         catalog.ModelClaudeFable52,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			// A new Claude entry starts without tool search until a call on
			// Vertex returns a tool search result.
			Capabilities: claudeCaps,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Thinking is always on; non-default sampling parameters
				// return 400. The model page documents fast mode
				// ("speed": "fast").
				SupportedParams: []string{"max_tokens", "reasoning_effort", "speed"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             claudeAllEfforts,
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			Speeds: []llm.Speed{llm.SpeedStandard, llm.SpeedFast},
			// Claude Fable 5.2 GA, released November 9, 2026, retirement floor
			// "No sooner than November 9, 2027" on the model page
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/fable-5-2,
			// read 2026-11-12).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-11-09")},
			Pricing: claudeFable52Pricing(),
		},
		{
			ID:            ModelClaudeFable51,
			Model:         catalog.ModelClaudeFable51,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Thinking is always on; non-default sampling parameters
				// return 400.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             claudeAllEfforts,
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			// Claude Fable 5.1 GA, retirement floor "No sooner than March 1, 2027"
			// on the model page (docs.cloud.google.com/gemini-enterprise-agent-
			// platform/models/partner-models/claude/fable-5-1, read 2026-09-28).
			Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-01")},
			// Cache hits are 0.025x input; the pricing page prints it in every
			// tab (read 2026-09-28).
			Pricing: regionalPricing(
				pricing.NewRates(10.00, 50.00, 0.25).WithCacheCreation(12.50, 20.00, 0),
				pricing.NewRates(11.00, 55.00, 0.275).WithCacheCreation(13.75, 22.00, 0),
				"us", "eu",
			),
		},
		{
			ID:            ModelClaudeFable5,
			Model:         catalog.ModelClaudeFable5,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{Efforts: claudeAllEfforts, Adaptive: true},
			// Claude Fable 5 GA, retirement floor "Not sooner than June 8, 2027"
			// on the model page (docs.cloud.google.com/gemini-enterprise-agent-
			// platform/models/partner-models/claude/fable-5, read 2026-09-28).
			Life: catalog.Lifecycle{Available: catalog.MustDate("2026-06-09")},
			Pricing: regionalPricing(
				pricing.NewRates(10.00, 50.00, 1.00).WithCacheCreation(12.50, 20.00, 0),
				pricing.NewRates(11.00, 55.00, 1.10).WithCacheCreation(13.75, 22.00, 0),
				"us", "eu",
			),
		},
		{
			ID:            ModelClaudeOpus56,
			Model:         catalog.ModelClaudeOpus56,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			// A new Claude entry starts without tool search until a call on
			// Vertex returns a tool search result.
			Capabilities: claudeCaps,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Adaptive thinking is always on; non-default sampling
				// parameters return 400. The model page documents fast mode
				// ("speed": "fast").
				SupportedParams: []string{"max_tokens", "reasoning_effort", "speed"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             claudeAllEfforts,
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			Speeds: []llm.Speed{llm.SpeedStandard, llm.SpeedFast},
			// Claude Opus 5.6 GA, release date December 21, 2026, retirement
			// floor "not sooner than: December 21, 2027" on the model page
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/opus-5-6,
			// read 2026-12-24).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-12-21")},
			Pricing: claudeOpus56Pricing(),
		},
		{
			ID:            ModelClaudeOpus55,
			Model:         catalog.ModelClaudeOpus55,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Adaptive thinking is always on; non-default sampling
				// parameters return 400 (Anthropic's model-deprecations page).
				// Vertex publishes no fast-mode rate, so speed is not offered.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			// Claude Opus 5.5 GA, retirement floor "not sooner than 2027-09-22" on
			// the model page (docs.cloud.google.com/gemini-enterprise-agent-platform/
			// models/partner-models/claude/opus-5-5, read 2026-09-22).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-09-22")},
			Pricing: claudeOpus55Pricing(),
		},
		{
			ID:            ModelClaudeOpus5,
			Model:         catalog.ModelClaudeOpus5,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{Efforts: claudeAllEfforts, Adaptive: true},
			// Claude Opus 5 GA, retirement floor "Not sooner than January 24,
			// 2027" on the model page (docs.cloud.google.com/gemini-enterprise-
			// agent-platform/models/partner-models/claude/opus-5, read 2026-09-28).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-07-24")},
			Pricing: claudeOpusPricing("us", "eu"),
		},
		{
			ID:            ModelClaudeOpus48,
			Model:         catalog.ModelClaudeOpus48,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{Efforts: claudeAllEfforts, Adaptive: true},
			// Claude Opus 4.8 GA, retirement floor "Not sooner than May 28, 2027"
			// on the model page (docs.cloud.google.com/gemini-enterprise-agent-
			// platform/models/partner-models/claude/opus-4-8, read 2026-09-28).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-05-28")},
			Pricing: claudeOpusPricing("us", "eu"),
		},
		{
			ID:            ModelClaudeOpus47,
			Model:         catalog.ModelClaudeOpus47,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{Efforts: claudeAllEfforts, Adaptive: true},
			// Claude Opus 4.7 GA, retirement floor "Not sooner than April 16,
			// 2027" on the model page (docs.cloud.google.com/gemini-enterprise-
			// agent-platform/models/partner-models/claude/opus-4-7, read 2026-09-28).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-04-15")},
			Pricing: claudeOpusPricing("us", "eu"),
		},
		{
			ID:            ModelClaudeOpus46,
			Model:         catalog.ModelClaudeOpus46,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   1000000,
				MaxOutputTokens:  128000,
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "thinking_budget"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortMax},
				Adaptive: true,
				Budget:   true,
			},
			// Claude Opus 4.6 GA, retirement floor "Not sooner than February 5,
			// 2027" on the model page (docs.cloud.google.com/gemini-enterprise-
			// agent-platform/models/partner-models/claude/opus-4-6, read 2026-09-28).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-02-05")},
			Pricing: claudeOpusPricing("us-east5", "europe-west1", "asia-southeast1"),
		},
		{
			ID:            ModelClaudeOpus45,
			Model:         catalog.ModelClaudeOpus45,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			// Vertex serves the bare ID as the same model version (rawPredict
			// at global and us-east5, 2026-09-28).
			Aliases:      []string{"claude-opus-4-5"},
			Capabilities: claudeCapsWithToolSearch,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000,
				MaxOutputTokens:  64000,
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "thinking_budget"},
			},
			// thinking.type adaptive returns 400; effort is set alongside
			// budget_tokens.
			Reasoning: catalog.ReasoningSupport{
				Efforts: []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
				Budget:  true,
			},
			// Google's partner-model deprecations page says it is "deprecated
			// as of November 23, 2026" and will "be shut down on January 22,
			// 2027", both exact dates
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deprecations/partner-models,
			// read 2026-11-30); the model page gives launch stage deprecated
			// and the same retirement date. ReplacedBy is Anthropic's pick,
			// "Move to Claude Opus 5.6", on
			// https://platform.claude.com/docs/en/about-claude/model-deprecations
			// (read 2026-12-28).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-11-24"),
				Deprecated: catalog.MustDate("2026-11-23"),
				Retires:    catalog.MustDate("2027-01-22"),
				ReplacedBy: ModelClaudeOpus56,
			},
			Pricing: claudeOpusPricing("us-east5", "europe-west1", "asia-southeast1"),
		},
		{
			ID:            ModelClaudeSonnet56,
			Model:         catalog.ModelClaudeSonnet56,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			// A new Claude entry starts without tool search until a call on
			// Vertex returns a tool search result.
			Capabilities: claudeCaps,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Adaptive thinking is always on; sampling parameters return
				// 400. The model page documents no fast mode.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             claudeAllEfforts,
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			// Claude Sonnet 5.6 GA, release date December 21, 2026, retirement
			// floor "not sooner than: December 21, 2027" on the model page
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/sonnet-5-6,
			// read 2026-12-25).
			Life: catalog.Lifecycle{Available: catalog.MustDate("2026-12-21")},
			// Global, plus global x 1.10 for us and eu, from the pricing page's
			// region tabs (https://cloud.google.com/model-garden/partner-models/pricing,
			// read 2026-12-25). Cache hits are 0.05x input.
			Pricing: regionalPricing(
				pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(2.50, 4.00, 0),
				pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(2.75, 4.40, 0),
				"us", "eu",
			),
		},
		{
			ID:            ModelClaudeSonnet55,
			Model:         catalog.ModelClaudeSonnet55,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Adaptive thinking only; sampling parameters return 400.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			// GA 2026-09-28; retirement floor 2027-09-28 is not an exact date.
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-09-28")},
			Pricing: claudeSonnet55Pricing(),
		},
		{
			ID:            ModelClaudeSonnet5,
			Model:         catalog.ModelClaudeSonnet5,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCaps,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Claude 4.7 and later return 400 for non-default sampling
				// parameters (Anthropic's model-deprecations page).
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
			},
			// Claude Sonnet 5 GA, retirement floor "not sooner than 2026-12-24" on
			// the model page (docs.cloud.google.com/gemini-enterprise-agent-platform/
			// models/partner-models/claude/sonnet-5, read 2026-09-10).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-06-30")},
			Pricing: claudeSonnet5Pricing(),
		},
		{
			ID:            ModelClaudeSonnet46,
			Model:         catalog.ModelClaudeSonnet46,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   1000000,
				MaxOutputTokens:  128000,
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "thinking_budget"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortMax},
				Adaptive: true,
				Budget:   true,
			},
			// Claude Sonnet 4.6 GA on the model page (docs.cloud.google.com/
			// gemini-enterprise-agent-platform/models/partner-models/claude/
			// sonnet-4-6, read 2026-09-28), which shows no retirement date.
			Life: catalog.Lifecycle{Available: catalog.MustDate("2026-02-17")},
			Pricing: regionalPricing(
				pricing.NewRates(3.00, 15.00, 0.30).WithCacheCreation(3.75, 6.00, 0),
				pricing.NewRates(3.30, 16.50, 0.33).WithCacheCreation(4.125, 6.60, 0),
				"us-east5", "europe-west1", "asia-southeast1",
			),
		},
		{
			ID:            ModelClaudeSonnet45,
			Model:         catalog.ModelClaudeSonnet45,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			// Vertex serves the bare ID as the same model version (rawPredict
			// at global and us-east5, 2026-09-28).
			Aliases:      []string{"claude-sonnet-4-5"},
			Capabilities: claudeCapsWithToolSearch,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				// 200K is the GA window; the 1M window is a preview.
				MaxInputTokens:  200000,
				MaxOutputTokens: 64000,
				SupportedParams: []string{"temperature", "top_p", "top_k", "max_tokens", "thinking_budget"},
			},
			// A thinking.type of adaptive returns 400.
			Reasoning: catalog.ReasoningSupport{Budget: true},
			// Google's partner-model deprecations page says it is "deprecated
			// as of September 29, 2026" and will "be shut down on November 30,
			// 2026", both exact dates
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deprecations/partner-models,
			// read 2026-11-12). The model page gives launch stage Deprecated,
			// the same retirement date and no replacement
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/sonnet-4-5,
			// read 2026-11-05). ReplacedBy is Anthropic's pick on
			// https://platform.claude.com/docs/en/about-claude/model-deprecations
			// (read 2026-12-28).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-09-29"),
				Deprecated: catalog.MustDate("2026-09-29"),
				Retires:    catalog.MustDate("2026-11-30"),
				ReplacedBy: ModelClaudeSonnet56,
			},
			Pricing: claudeSonnet45Pricing(),
		},
		{
			ID:            ModelClaudeHaiku55,
			Model:         catalog.ModelClaudeHaiku55,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000,
				MaxOutputTokens: 128000,
				// Adaptive thinking only; sampling parameters return 400.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:             []llm.ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive:            true,
				ThinkingPrefixCheck: true,
			},
			// Claude Haiku 5.5 GA, released 2026-10-07; retirement floor "not
			// sooner than: October 7, 2027" is not an exact date
			// (docs.cloud.google.com/gemini-enterprise-agent-platform/models/
			// partner-models/claude/haiku-5-5, last updated 2026-10-07).
			Life:    catalog.Lifecycle{Available: catalog.MustDate("2026-10-07")},
			Pricing: claudeHaiku55Pricing(),
		},
		{
			ID:            ModelClaudeHaiku45,
			Model:         catalog.ModelClaudeHaiku45,
			WireAPIs:      claudeWireAPIs,
			TokenCounting: claudeTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000,
				MaxOutputTokens:  64000,
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "thinking_budget"},
			},
			// A thinking.type of adaptive returns 400 (Anthropic's
			// thinking-troubleshooting page, and rawPredict at global, 2026-09-28).
			Reasoning: catalog.ReasoningSupport{Budget: true},
			// Claude Haiku 4.5 GA, with "Retirement Date: February 28, 2027", an
			// exact date that replaced the earlier "not sooner than" floor, on
			// the model page
			// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/haiku-4-5,
			// read 2026-12-07). Neither it nor the partner-model deprecations
			// page gives a deprecation date, so Deprecated stays unset.
			// ReplacedBy is the model Anthropic tells Haiku 4.5 callers to
			// migrate to on https://platform.claude.com/docs/en/models/haiku-4-5/overview
			// (read 2026-12-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-10-15"),
				Retires:    catalog.MustDate("2027-02-28"),
				ReplacedBy: ModelClaudeHaiku55,
			},
			Pricing: claudeHaiku45Pricing(),
		},
	}
}

// geminiFlashLitePricing returns the Gemini 3.1 Flash-Lite rate card, same
// shape as [geminiFlashPricing]. Standard rates from the pricing page, read
// 2026-09-22; no introductory rate. Text/image/video rates only: audio input
// ($0.50 global, $0.55 non-global) has no per-modality bucket.
func geminiFlashLitePricing() pricing.Info {
	global := pricing.NewRates(0.25, 1.50, 0.025)
	nonGlobal := pricing.NewRates(0.275, 1.65, 0.0275)

	info := pricing.FlatInfoFromRates(global)
	for _, region := range []string{"us", "eu"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// claudeFable52Pricing returns the Fable 5.2 rate card: global, plus global
// x 1.10 for us and eu, from the pricing page's region tabs
// (https://cloud.google.com/model-garden/partner-models/pricing, read
// 2026-11-12). Cache hits are 0.025x input. The pricing page prints no
// fast-mode rate; the model page says fast mode "is priced at 2x the
// standard-speed token rates across all token types", so the fast cards are
// estimated at 2x each standard card
// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/fable-5-2,
// read 2026-11-12).
func claudeFable52Pricing() pricing.Info {
	global := pricing.NewRates(8.00, 40.00, 0.20).WithCacheCreation(10.00, 16.00, 0)
	nonGlobal := pricing.NewRates(8.80, 44.00, 0.22).WithCacheCreation(11.00, 17.60, 0)
	fastGlobal := pricing.NewRates(16.00, 80.00, 0.40).WithCacheCreation(20.00, 32.00, 0)
	fastNonGlobal := pricing.NewRates(17.60, 88.00, 0.44).WithCacheCreation(22.00, 35.20, 0)

	return claudeFastPricing(global, nonGlobal, fastGlobal, fastNonGlobal, "us", "eu")
}

// claudeOpus56Pricing returns the Opus 5.6 rate card: global, plus global
// x 1.10 for us and eu, from the pricing page's region tabs
// (https://cloud.google.com/model-garden/partner-models/pricing, read
// 2026-12-24). Cache hits are 0.05x input. The pricing page prints no
// fast-mode rate; the model page says fast mode "is priced at 2x the
// standard-speed token rates across all token types", so the fast cards are
// estimated at 2x each standard card
// (https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/opus-5-6,
// read 2026-12-24).
func claudeOpus56Pricing() pricing.Info {
	global := pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(5.00, 8.00, 0)
	nonGlobal := pricing.NewRates(4.40, 22.00, 0.22).WithCacheCreation(5.50, 8.80, 0)
	fastGlobal := pricing.NewRates(8.00, 40.00, 0.40).WithCacheCreation(10.00, 16.00, 0)
	fastNonGlobal := pricing.NewRates(8.80, 44.00, 0.44).WithCacheCreation(11.00, 17.60, 0)

	return claudeFastPricing(global, nonGlobal, fastGlobal, fastNonGlobal, "us", "eu")
}

// claudeFastPricing builds a card with a fast override at global and, for
// each region, a regional and a fast regional override. Pricing accepts a
// fast and a region override side by side only with a card for both.
func claudeFastPricing(global, nonGlobal, fastGlobal, fastNonGlobal pricing.Rates, regions ...string) pricing.Info {
	info := pricing.FlatInfoFromRates(global).WithOverride(
		pricing.Selector{Speed: llm.SpeedFast},
		pricing.RateCard{Base: fastGlobal},
	)
	for _, region := range regions {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		).WithOverride(
			pricing.Selector{Speed: llm.SpeedFast, Region: region},
			pricing.RateCard{Base: fastNonGlobal},
		)
	}

	return info
}

// claudeOpus55Pricing returns the Opus 5.5 rate card, same shape as
// [claudeSonnet5Pricing]. Global, and non-global = global x 1.10, from the
// pricing page's region tabs, read 2026-09-22; flat across the =< 200K and
// > 200K input tiers. Cache hits are 0.05x input, as on Anthropic direct.
// Only the us and eu tabs list Opus 5.5.
func claudeOpus55Pricing() pricing.Info {
	global := pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(5.00, 8.00, 0)
	nonGlobal := pricing.NewRates(4.40, 22.00, 0.22).WithCacheCreation(5.50, 8.80, 0)

	info := pricing.FlatInfoFromRates(global)
	for _, region := range []string{"us", "eu"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// claudeSonnet55Pricing returns the Sonnet 5.5 rate card: global, plus
// global x 1.10 for us and eu. Standard Cache Hit rows are $0.10/$0.11
// (Batch Cache Hit rows are $0.05/$0.055), verified 2026-10-16.
// Current rates only; historical usage is not effective-dated.
// Source:
// https://cloud.google.com/model-garden/partner-models/pricing
func claudeSonnet55Pricing() pricing.Info {
	global := pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(2.50, 4.00, 0)
	nonGlobal := pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(2.75, 4.40, 0)

	info := pricing.FlatInfoFromRates(global)
	for _, region := range []string{"us", "eu"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// geminiFlashPricing returns the Gemini 3.6, 3.7 and 3.8 Flash rate card.
// gemini4ArgonPricing returns the Gemini 4 Argon rate card: the global
// rate as default and the non-global rate as a us and eu override.
// gemini4HydrogenPricing returns the Gemini 4 Hydrogen rate card: the
// Standard table's Global and Non-global rows, the latter at each served
// non-global location (https://cloud.google.com/model-garden/pricing,
// read 2026-11-16). The page's $1.875 global and $2.0625 non-global cache
// write rates take effect on 2027-01-12, so they are not set yet.
func gemini4HydrogenPricing() pricing.Info {
	return regionalPricing(
		pricing.NewRates(1.50, 7.50, 0.075),
		pricing.NewRates(1.65, 8.25, 0.0825),
		"us", "eu",
	)
}

func gemini4ArgonPricing() pricing.Info {
	// The Standard table's "Gemini 4 Argon (Starting December 1, 2026)"
	// rows, now that the promotional rate has ended
	// (https://cloud.google.com/model-garden/pricing, read 2026-12-07).
	global := pricing.NewRates(4.00, 20.00, 0.20)
	nonGlobal := pricing.NewRates(4.40, 22.00, 0.22)

	info := pricing.FlatInfoFromRates(global)
	// An empty-Region selector is a wildcard that also matches global. The
	// pricing page's one Non-global row applies at every served non-global
	// location, europe-west2 and asia-southeast1 included (read 2026-11-04).
	for _, region := range []string{"us", "eu", "europe-west2", "asia-southeast1"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

func geminiFlashPricing(regions ...string) pricing.Info {
	// Promotional net rate through 2026-12-31 (pricing page footnote, read
	// 2026-09-28): the billing SKUs stay at the standard $1.50/$7.50/$0.15
	// global and $1.65/$8.25 non-global, and Google returns 50% as credits
	// back on net spend. The standard rate applies from 2027-01-01.
	global := pricing.NewRates(0.75, 3.75, 0.075)
	// Non-global = global x 1.10 on input, output, and cache alike, from
	// Google's pricing page, verified live 2026-09-08. Its one Non-global
	// row applies at every served non-global location (read 2026-11-12).
	nonGlobal := pricing.NewRates(0.825, 4.125, 0.0825)

	info := pricing.FlatInfoFromRates(global)
	// An empty-Region selector is a wildcard that also matches global.
	for _, region := range regions {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// claudeSonnet5Pricing returns the Sonnet 5 rate card: the global rate as
// default, and Google's flat 10% non-global premium as one override per
// served non-global region. (Source rationale in entries().)
func claudeSonnet5Pricing() pricing.Info {
	// Global, and non-global = global x 1.10 on input, output, cache write,
	// and cache read alike, from the pricing page's region tabs, read
	// 2026-09-08. Flat across the page's =< 200K and > 200K input tiers.
	global := pricing.NewRates(2.00, 10.00, 0.20).WithCacheCreation(2.50, 4.00, 0)
	nonGlobal := pricing.NewRates(2.20, 11.00, 0.22).WithCacheCreation(2.75, 4.40, 0)

	info := pricing.FlatInfoFromRates(global)
	for _, region := range []string{"us", "eu"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// claudeHaiku55Pricing returns the Haiku 5.5 rate card: global, plus global
// x 1.10 for us and eu, each with a bracket above 100K input tokens that
// covers every rate. From the pricing page's region tabs, read 2026-10-08.
func claudeHaiku55Pricing() pricing.Info {
	const longContext = 100_001

	global := pricing.NewRates(0.10, 0.50, 0.01).WithCacheCreation(0.125, 0.20, 0)
	globalLong := pricing.NewRates(0.50, 2.50, 0.05).WithCacheCreation(0.625, 1.00, 0)
	nonGlobal := pricing.NewRates(0.11, 0.55, 0.011).WithCacheCreation(0.1375, 0.22, 0)
	nonGlobalLong := pricing.NewRates(0.55, 2.75, 0.055).WithCacheCreation(0.6875, 1.10, 0)

	info := pricing.TieredInfo(global, pricing.Bracket{MinContextTokens: longContext, Rates: globalLong})
	for _, region := range []string{"us", "eu"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{
				Base:     nonGlobal,
				Brackets: []pricing.Bracket{{MinContextTokens: longContext, Rates: nonGlobalLong}},
			},
		)
	}

	return info
}

// claudeHaiku45Pricing returns the Haiku 4.5 rate card, same shape as
// [claudeSonnet5Pricing].
func claudeHaiku45Pricing() pricing.Info {
	// Global, and non-global = global x 1.10, from the pricing page's region
	// tabs, read 2026-09-08. Flat across the =< 200K and > 200K input tiers.
	global := pricing.NewRates(1.00, 5.00, 0.10).WithCacheCreation(1.25, 2.00, 0)
	nonGlobal := pricing.NewRates(1.10, 5.50, 0.11).WithCacheCreation(1.375, 2.20, 0)

	info := pricing.FlatInfoFromRates(global)
	for _, region := range []string{"us-east5", "europe-west1"} {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// regionalPricing returns a rate card with the global rate as default and
// the non-global rate (global x 1.10) as one override per priced location.
// Claude rates added with it are from the pricing page's region tabs, read
// 2026-09-28, and flat across the =< 200K and > 200K input tiers.
func regionalPricing(global, nonGlobal pricing.Rates, regions ...string) pricing.Info {
	info := pricing.FlatInfoFromRates(global)
	for _, region := range regions {
		info = info.WithOverride(
			pricing.Selector{Region: region},
			pricing.RateCard{Base: nonGlobal},
		)
	}

	return info
}

// gemini35FlashPricing returns the Gemini 3.5 Flash rate card. Standard
// rates from the pricing page, read 2026-09-28; its one "Non-global" row
// applies at every served non-global location, the named regions included.
func gemini35FlashPricing() pricing.Info {
	return regionalPricing(
		pricing.NewRates(1.50, 9.00, 0.15),
		pricing.NewRates(1.65, 9.90, 0.165),
		"us", "eu",
		"northamerica-northeast1", "europe-west2", "europe-west3",
		"asia-northeast1", "asia-south1", "asia-southeast1", "australia-southeast1",
	)
}

// gemini35FlashLitePricing returns the Gemini 3.5 Flash-Lite rate card.
// Standard rates from the pricing page, read 2026-09-28; its one
// "Non-global" row applies at asia-south1 too (read 2026-11-04).
func gemini35FlashLitePricing() pricing.Info {
	return regionalPricing(
		pricing.NewRates(0.30, 2.50, 0.03),
		pricing.NewRates(0.33, 2.75, 0.033),
		"us", "eu", "asia-south1",
	)
}

// claudeOpusPricing returns the rate card Opus 4.5 through Opus 5 share on
// Vertex, priced at the given locations.
func claudeOpusPricing(regions ...string) pricing.Info {
	return regionalPricing(
		pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0),
		pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0),
		regions...,
	)
}

// claudeSonnet45Pricing returns the Sonnet 4.5 rate card, the one Claude
// model Vertex bills higher above 200K input tokens. Rates from the pricing
// page's region tabs, read 2026-09-28.
func claudeSonnet45Pricing() pricing.Info {
	info := pricing.TieredInfo(
		pricing.NewRates(3.00, 15.00, 0.30).WithCacheCreation(3.75, 6.00, 0),
		pricing.Bracket{
			MinContextTokens: 200_001,
			Rates:            pricing.NewRates(6.00, 22.50, 0.60).WithCacheCreation(7.50, 12.00, 0),
		},
	)
	regional := pricing.RateCard{
		Base: pricing.NewRates(3.30, 16.50, 0.33).WithCacheCreation(4.125, 6.60, 0),
		Brackets: []pricing.Bracket{{
			MinContextTokens: 200_001,
			Rates:            pricing.NewRates(6.60, 24.75, 0.66).WithCacheCreation(8.25, 13.20, 0),
		}},
	}

	for _, region := range []string{"us-east5", "europe-west1", "asia-southeast1"} {
		info = info.WithOverride(pricing.Selector{Region: region}, regional)
	}

	return info
}
