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
	"sync"
	"time"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/pricing"
)

// ProviderName is the catalog key Provider.Name() returns; see pricing.ProviderKey.
const ProviderName = "openai"

var catalogOnce = sync.OnceValue(func() *catalog.Catalog {
	return catalog.MustNew(ProviderName, entries())
})

// Catalog returns the validated OpenAI model catalog: every offering with
// its capabilities, constraints, modalities, reasoning controls, pricing,
// and lifecycle. The catalog is immutable and shared; all reads return
// deep copies.
func Catalog() *catalog.Catalog {
	return catalogOnce()
}

// Modality sets shared by the entries below.
var (
	textOnly = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText},
		Output: []catalog.Modality{catalog.ModalityText},
	}
	textImage = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage},
		Output: []catalog.Modality{catalog.ModalityText},
	}
	textImageAudio = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityAudio},
		Output: []catalog.Modality{catalog.ModalityText},
	}
)

// Capability sets shared by the entries below.
var (
	// flagshipCaps is the reasoning surface of the GPT-5 line: text and
	// image in, text out. No catalogued model page lists audio input.
	flagshipCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	// visionChatCaps covers multimodal-in chat models without reasoning:
	// the GPT-4.1 line, GPT-4o Mini, GPT-4 Turbo.
	visionChatCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
	}

	// textChatCaps covers text-only chat models without vision, audio, or
	// reasoning: GPT-3.5 Turbo.
	textChatCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         true,
		StructuredOutput: true,
		MultiTurn:        true,
		SystemPrompts:    true,
	}

	// oSeriesCaps covers the o-series reasoning models: vision ("thinking
	// with images") and structured outputs, but no JSON mode.
	oSeriesCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	// oSeriesProCaps covers o1-pro and o3-pro, whose model pages list no
	// streaming support.
	oSeriesProCaps = func() llm.ModelCapabilities {
		caps := oSeriesCaps
		caps.Streaming = false

		return caps
	}()
)

var (
	chatAndResponsesWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolOpenAIChatCompletions, Transport: catalog.WireTransportDirect},
		{Protocol: catalog.WireProtocolOpenAIResponses, Transport: catalog.WireTransportDirect},
	}
	responsesOnlyWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolOpenAIResponses, Transport: catalog.WireTransportDirect},
	}
)

// entries returns the authored OpenAI catalog.
//
// Lifecycle sourcing: OpenAI's deprecations page
// (https://developers.openai.com/api/docs/deprecations). OpenAI announces
// exact shutdown dates, which go to Retires; models with no announcement
// carry no dates. Available is the first-party launch date. ReplacedBy is
// set only when OpenAI's recommended replacement is itself a catalogued
// offering; recommendations pointing at models this SDK does not carry
// are omitted rather than approximated.
//
// The catalog is append-only: retired models keep their entries (with
// Retires in the past) so historical usage stays priceable and the
// failure stays explainable.
//
// Service-tier sourcing: the Batch, Flex, and Fast tables on
// developers.openai.com/api/docs/pricing, read 2026-10-03. A
// model carries a tier card only when that table lists its own row (the
// gpt-4o card uses the gpt-4o row, not gpt-4o-2024-05-13's; Batch lists
// no gpt-3.5-turbo row, only dated snapshots, so it gets none). A rate the
// table leaves "-" stays 0 (unpriced), as on the Standard cards, and rates
// are copied as printed, including rounded ones (gpt-5.4 Batch and Flex
// cached input $0.13, o4-mini Flex cached input $0.138).
func entries() []catalog.Entry {
	return []catalog.Entry{
		// GPT-5 Series (2025 Flagship)
		{
			ID:           ModelGPT5,
			Model:        catalog.ModelGPT5,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    272000, // documented max input; the 400K window reserves 128K for output
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortMinimal, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-08-07"),
				Deprecated: catalog.MustDate("2026-06-11"),
				Retires:    catalog.MustDate("2026-12-11"),
				// Recommended replacement per
				// https://developers.openai.com/api/docs/deprecations (read 2026-12-07).
				ReplacedBy: ModelGPT6_2Sol,
			},
			Pricing: pricing.FlatInfo(1.25, 10.00, 0.125).
				WithOverride(batchTier, flatCard(0.625, 5.00, 0.0625)).
				WithOverride(flexTier, flatCard(0.625, 5.00, 0.0625)).
				WithOverride(fastTier, flatCard(2.50, 20.00, 0.25)),
		},
		{
			ID:           ModelGPT5Mini,
			Model:        catalog.ModelGPT5Mini,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    272000, // documented max input; the 400K window reserves 128K for output
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortMinimal, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-08-07"),
				Deprecated: catalog.MustDate("2026-06-11"),
				Retires:    catalog.MustDate("2026-12-11"),
				// Recommended replacement per
				// https://developers.openai.com/api/docs/deprecations (read 2026-11-16).
				ReplacedBy: ModelGPT6_1Terra,
			},
			// $0.25 / $2.00 / $0.025 per M (input / output / cached input).
			Pricing: pricing.FlatInfo(0.25, 2.00, 0.025).
				WithOverride(batchTier, flatCard(0.125, 1.00, 0.0125)).
				WithOverride(flexTier, flatCard(0.125, 1.00, 0.0125)).
				WithOverride(fastTier, flatCard(0.45, 3.60, 0.045)),
		},
		{
			ID:       ModelGPT5Nano,
			Model:    catalog.ModelGPT5Nano,
			WireAPIs: chatAndResponsesWireAPIs,
			// Nano trades audio for speed but keeps image input and reasoning.
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    272000, // documented max input; the 400K window reserves 128K for output
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "reasoning_effort"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortMinimal, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-08-07"),
				Deprecated: catalog.MustDate("2026-06-11"),
				Retires:    catalog.MustDate("2026-12-11"),
				// Recommended replacement per
				// https://developers.openai.com/api/docs/deprecations (read 2026-11-16).
				ReplacedBy: ModelGPT6Luna,
			},
			Pricing: pricing.FlatInfo(0.05, 0.40, 0.005).
				WithOverride(batchTier, flatCard(0.025, 0.20, 0.0025)).
				WithOverride(flexTier, flatCard(0.025, 0.20, 0.0025)),
		},
		{
			ID:           ModelGPT5_1,
			Model:        catalog.ModelGPT5_1,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				// The model page gives only the 400K window; gpt-5.4-mini's page, with
				// the same window and 128K output, caps input at 272,000
				// (https://developers.openai.com/api/docs/models/gpt-5.4-mini, read 2026-11-16).
				MaxInputTokens:    272000,
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-11-13"),
				Deprecated: catalog.MustDate("2026-10-01"),
				Retires:    catalog.MustDate("2027-04-01"),
				// Recommended replacement per
				// https://developers.openai.com/api/docs/deprecations (read 2026-12-07).
				ReplacedBy: ModelGPT6_2Sol,
			},
			// $1.25 / $10.00 / $0.125 per M (input / output / cached input).
			Pricing: pricing.FlatInfo(1.25, 10.00, 0.125).
				WithOverride(batchTier, flatCard(0.625, 5.00, 0.0625)).
				WithOverride(flexTier, flatCard(0.625, 5.00, 0.0625)).
				WithOverride(fastTier, flatCard(2.50, 20.00, 0.25)),
		},
		{
			ID:           ModelGPT5_2,
			Model:        catalog.ModelGPT5_2,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				// The model page gives only the 400K window; gpt-5.4-mini's page, with
				// the same window and 128K output, caps input at 272,000
				// (https://developers.openai.com/api/docs/models/gpt-5.4-mini, read 2026-11-04).
				MaxInputTokens:    272000,
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh},
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2025-12-11"),
			},
			Pricing: pricing.FlatInfo(1.75, 14.00, 0.175).
				WithOverride(batchTier, flatCard(0.875, 7.00, 0.0875)).
				WithOverride(flexTier, flatCard(0.875, 7.00, 0.0875)).
				WithOverride(fastTier, flatCard(3.50, 28.00, 0.35)),
		},
		{
			// Retired 2026-08-10; entry retained (append-only catalog).
			ID:           ModelGPT5_2Instant,
			Model:        catalog.ModelGPT5_2Instant,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    128000, // 128K context window (the page's 272K input cap exceeds it)
				MaxOutputTokens:   16384,  // 16K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortMedium}, // Instant variant only supports medium
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-12-11"),
				Deprecated: catalog.MustDate("2026-05-08"),
				Retires:    catalog.MustDate("2026-08-10"),
				ReplacedBy: ModelGPT5_6Sol,
			},
			Pricing: pricing.FlatInfo(1.75, 14.00, 0.175),
		},
		{
			ID:       ModelGPT5_2Pro,
			Model:    catalog.ModelGPT5_2Pro,
			WireAPIs: responsesOnlyWireAPIs,
			// The model page lists no structured_outputs support.
			Capabilities: withoutStructuredOutput(flagshipCaps),
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				// The model page gives only the 400K window; gpt-5.4-mini's page, with
				// the same window and 128K output, caps input at 272,000
				// (https://developers.openai.com/api/docs/models/gpt-5.4-mini, read 2026-11-04).
				MaxInputTokens:    272000,
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh}, // Pro variant starts at medium
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2025-12-11"),
			},
			Pricing: pricing.FlatInfo(21.00, 168.00, 0).
				WithOverride(batchTier, flatCard(10.50, 84.00, 0)),
		},
		{
			// Retired 2026-08-10; entry retained (append-only catalog).
			ID:           ModelGPT5_3ChatLatest,
			Model:        catalog.ModelGPT5_3Instant,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    128000, // 128K context window (the page's 272K input cap exceeds it)
				MaxOutputTokens:   16384,  // 16K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortMedium}, // Chat-latest only supports medium
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-03-03"),
				Deprecated: catalog.MustDate("2026-05-08"),
				Retires:    catalog.MustDate("2026-08-10"),
				ReplacedBy: ModelGPT5_6Sol,
			},
			Pricing: pricing.FlatInfo(1.75, 14.00, 0.175),
		},

		// https://developers.openai.com/api/docs/models/gpt-6-astra
		// Parameter restrictions: /api/docs/guides/latest-model
		{
			ID:           ModelGPT6Astra,
			Model:        catalog.ModelGPT6Astra,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: llm.ModelCapabilities{Streaming: true, Tools: true, ToolSearchProtocol: llm.ToolSearchProtocolOpenAI, JSONMode: true, StructuredOutput: true, Vision: true, MultiTurn: true, SystemPrompts: true, Reasoning: true},
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  922_000, // documented max input; the 1.05M window reserves 128K for output
				MaxOutputTokens: 128_000,
				SupportedParams: []string{"max_tokens", "reasoning_effort", "reasoning_summary"},
			},
			Reasoning: catalog.ReasoningSupport{Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax}},
			Life:      catalog.Lifecycle{Available: catalog.MustDate("2026-09-03")},
			// Standard processing; above 272K, the full request uses long-context rates.
			// Ultrafast (Responses API, service_tier "ultrafast", added 2026-09-29 per
			// /api/docs/changelog) is 6x Standard with its own long-context bracket,
			// per /api/docs/pricing. OpenAI reports it in the response's service_tier,
			// so the card keys on ServiceTier, not Speed.
			Pricing: pricing.TieredInfo(
				pricing.NewRates(10, 50, 1).WithCacheCreation(0, 0, 12.50),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(20, 75, 2).WithCacheCreation(0, 0, 25)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(0, 0, 6.25),
					pricing.NewRates(10.00, 37.50, 1.00).WithCacheCreation(0, 0, 12.50),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(0, 0, 6.25),
					pricing.NewRates(10.00, 37.50, 1.00).WithCacheCreation(0, 0, 12.50),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(20.00, 100.00, 2.00).WithCacheCreation(0, 0, 25.00),
					pricing.NewRates(40.00, 150.00, 4.00).WithCacheCreation(0, 0, 50.00),
				)).
				WithOverride(ultrafastTier, tieredCard(
					pricing.NewRates(60.00, 300.00, 6.00).WithCacheCreation(0, 0, 75.00),
					pricing.NewRates(120.00, 450.00, 12.00).WithCacheCreation(0, 0, 150.00),
				)),
		},

		// https://developers.openai.com/api/docs/models/gpt-6-sol
		// Sampling: /api/docs/guides/latest-model removes temperature and
		// top_p unless reasoning effort is none; they are not advertised
		// because SupportedParams cannot express that condition.
		gpt6Entry(ModelGPT6Sol, catalog.ModelGPT6Sol,
			[]ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-09-22"),
			// Per M tokens: $2.00 input, $10.00 output, $0.20 cached input, $2.50 cache write.
			// Above 272K: $4.00 input, $15.00 output, $0.40 cached input, $5.00 cache write.
			pricing.TieredInfo(
				pricing.NewRates(2.00, 10.00, 0.20).WithCacheCreation(0, 0, 2.50),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(4.00, 15.00, 0.40).WithCacheCreation(0, 0, 5.00)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(1.00, 5.00, 0.10).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 7.50, 0.20).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(1.00, 5.00, 0.10).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 7.50, 0.20).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(4.00, 20.00, 0.40).WithCacheCreation(0, 0, 5.00),
					pricing.NewRates(8.00, 30.00, 0.80).WithCacheCreation(0, 0, 10.00),
				))),
		// https://developers.openai.com/api/docs/models/gpt-6-luna
		gpt6Entry(ModelGPT6Luna, catalog.ModelGPT6Luna,
			[]ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-09-22"),
			// Per M tokens: $0.10 input, $0.50 output, $0.01 cached input, $0.125 cache write.
			// Above 272K: $0.20 input, $0.75 output, $0.02 cached input, $0.25 cache write.
			pricing.TieredInfo(
				pricing.NewRates(0.10, 0.50, 0.01).WithCacheCreation(0, 0, 0.125),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(0.20, 0.75, 0.02).WithCacheCreation(0, 0, 0.25)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(0.05, 0.25, 0.005).WithCacheCreation(0, 0, 0.0625),
					pricing.NewRates(0.10, 0.375, 0.01).WithCacheCreation(0, 0, 0.125),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(0.05, 0.25, 0.005).WithCacheCreation(0, 0, 0.0625),
					pricing.NewRates(0.10, 0.375, 0.01).WithCacheCreation(0, 0, 0.125),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(0.20, 1.00, 0.02).WithCacheCreation(0, 0, 0.25),
					pricing.NewRates(0.40, 1.50, 0.04).WithCacheCreation(0, 0, 0.50),
				))),
		// https://developers.openai.com/api/docs/models/gpt-6.1-sol
		// Like Astra, effort none is unsupported, so
		// /api/docs/guides/latest-model's temperature and top_p removal
		// always applies.
		gpt6Entry(ModelGPT6_1Sol, catalog.ModelGPT6_1Sol,
			[]ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-09-29"),
			// Per M tokens: $2.00 input, $10.00 output, $0.10 cached input, $2.50 cache write.
			// Above 272K: $4.00 input, $15.00 output, $0.20 cached input, $5.00 cache write.
			// Ultrafast rates (6x Standard), verified 2026-10-15:
			// https://developers.openai.com/api/docs/pricing
			pricing.TieredInfo(
				pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(0, 0, 2.50),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(4.00, 15.00, 0.20).WithCacheCreation(0, 0, 5.00)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(1.00, 5.00, 0.05).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 7.50, 0.10).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(1.00, 5.00, 0.05).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 7.50, 0.10).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(0, 0, 5.00),
					pricing.NewRates(8.00, 30.00, 0.40).WithCacheCreation(0, 0, 10.00),
				)).
				WithOverride(ultrafastTier, tieredCard(
					pricing.NewRates(12.00, 60.00, 0.60).WithCacheCreation(0, 0, 15.00),
					pricing.NewRates(24.00, 90.00, 1.20).WithCacheCreation(0, 0, 30.00),
				))),
		// https://developers.openai.com/api/docs/models/gpt-6.1-terra
		//nolint:dupl // same rate-card shape as GPT-6 Sol, different published rates
		gpt6Entry(ModelGPT6_1Terra, catalog.ModelGPT6_1Terra,
			[]ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-10-26"),
			// Per M tokens: $1.00 input, $5.00 output, $0.05 cached input, $1.25 cache write.
			// Above 272K: $2.00 input, $7.50 output, $0.10 cached input, $2.50 cache write.
			// No Ultrafast tier. Rates from https://developers.openai.com/api/docs/pricing
			// (read 2026-10-27).
			pricing.TieredInfo(
				pricing.NewRates(1.00, 5.00, 0.05).WithCacheCreation(0, 0, 1.25),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(2.00, 7.50, 0.10).WithCacheCreation(0, 0, 2.50)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(0.50, 2.50, 0.025).WithCacheCreation(0, 0, 0.625),
					pricing.NewRates(1.00, 3.75, 0.05).WithCacheCreation(0, 0, 1.25),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(0.50, 2.50, 0.025).WithCacheCreation(0, 0, 0.625),
					pricing.NewRates(1.00, 3.75, 0.05).WithCacheCreation(0, 0, 1.25),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(0, 0, 2.50),
					pricing.NewRates(4.00, 15.00, 0.20).WithCacheCreation(0, 0, 5.00),
				))),

		// https://developers.openai.com/api/docs/models/gpt-6.2-astra (read 2026-11-18).
		// The API rejects effort none, and /api/docs/guides/latest-model says
		// to move none or minimal to low, so efforts run low through max as on
		// GPT-6 Astra. Available per /api/docs/changelog (Nov 17, 2026).
		//nolint:dupl // same rate-card shape as GPT-6.2 Sol, different published rates
		gpt6Entry(ModelGPT6_2Astra, catalog.ModelGPT6_2Astra,
			[]ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-11-17"),
			// Rates from https://developers.openai.com/api/docs/pricing (read 2026-11-18).
			// Per M tokens: $8.00 input, $40.00 output, $0.40 cached input, $10.00 cache write.
			// Above 272K: $16.00 input, $60.00 output, $0.80 cached input, $20.00 cache write.
			// No Flex row. Ultrafast is the promotional 3x Standard rate through
			// 2027-02-28; from 2027-03-01 it moves to 6x ($48 / $240 / $2.40 /
			// $60, above 272K $96 / $360 / $4.80 / $120).
			pricing.TieredInfo(
				pricing.NewRates(8.00, 40.00, 0.40).WithCacheCreation(0, 0, 10.00),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(16.00, 60.00, 0.80).WithCacheCreation(0, 0, 20.00)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(0, 0, 5.00),
					pricing.NewRates(8.00, 30.00, 0.40).WithCacheCreation(0, 0, 10.00),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(16.00, 80.00, 0.80).WithCacheCreation(0, 0, 20.00),
					pricing.NewRates(32.00, 120.00, 1.60).WithCacheCreation(0, 0, 40.00),
				)).
				WithOverride(ultrafastTier, tieredCard(
					pricing.NewRates(24.00, 120.00, 1.20).WithCacheCreation(0, 0, 30.00),
					pricing.NewRates(48.00, 180.00, 2.40).WithCacheCreation(0, 0, 60.00),
				))),
		// https://developers.openai.com/api/docs/models/gpt-6.2-sol (read 2026-11-18).
		// Efforts as GPT-6.2 Astra. Available per /api/docs/changelog (Nov 17, 2026).
		//nolint:dupl // same rate-card shape as GPT-6.2 Astra, different published rates
		gpt6Entry(ModelGPT6_2Sol, catalog.ModelGPT6_2Sol,
			[]ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-11-17"),
			// Rates from https://developers.openai.com/api/docs/pricing (read 2026-11-18).
			// Per M tokens: $2.00 input, $10.00 output, $0.10 cached input, $2.50 cache write.
			// Above 272K: $4.00 input, $15.00 output, $0.20 cached input, $5.00 cache write.
			// No Flex row. Ultrafast is the promotional 3x Standard rate through
			// 2027-02-28; from 2027-03-01 it moves to 6x ($12 / $60 / $0.60 /
			// $15, above 272K $24 / $90 / $1.20 / $30).
			pricing.TieredInfo(
				pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(0, 0, 2.50),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(4.00, 15.00, 0.20).WithCacheCreation(0, 0, 5.00)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(1.00, 5.00, 0.05).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 7.50, 0.10).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(0, 0, 5.00),
					pricing.NewRates(8.00, 30.00, 0.40).WithCacheCreation(0, 0, 10.00),
				)).
				WithOverride(ultrafastTier, tieredCard(
					pricing.NewRates(6.00, 30.00, 0.30).WithCacheCreation(0, 0, 7.50),
					pricing.NewRates(12.00, 45.00, 0.60).WithCacheCreation(0, 0, 15.00),
				))),
		// https://developers.openai.com/api/docs/models/gpt-6.3-astra (read 2026-12-14).
		// Efforts low through max, as on GPT-6.2 Astra; the page lists audio
		// among its input modalities, sent directly in the Responses API this
		// SDK calls (read 2026-12-28). Available per /api/docs/changelog (Dec 11, 2026).
		withAudioInput(gpt6Entry(ModelGPT6_3Astra, catalog.ModelGPT6_3Astra,
			[]ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
			catalog.MustDate("2026-12-11"),
			// Rates from https://developers.openai.com/api/docs/pricing (read 2026-12-14).
			// Per M tokens: $8.00 input, $40.00 output, $0.40 cached input, $10.00 cache write.
			// Above 272K: $16.00 input, $60.00 output, $0.80 cached input, $20.00 cache write.
			// No Flex or Ultrafast row.
			pricing.TieredInfo(
				pricing.NewRates(8.00, 40.00, 0.40).WithCacheCreation(0, 0, 10.00),
				pricing.Bracket{MinContextTokens: 272_001, Rates: pricing.NewRates(16.00, 60.00, 0.80).WithCacheCreation(0, 0, 20.00)},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(0, 0, 5.00),
					pricing.NewRates(8.00, 30.00, 0.40).WithCacheCreation(0, 0, 10.00),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(16.00, 80.00, 0.80).WithCacheCreation(0, 0, 20.00),
					pricing.NewRates(32.00, 120.00, 1.60).WithCacheCreation(0, 0, 40.00),
				)))),

		// GPT-5.6 Series
		gpt56Entry(ModelGPT5_6Luna, catalog.ModelGPT5_6Luna, nil,
			// Per M tokens: $0.20 input, $1.20 output, $0.02 cached input, $0.25 cache write.
			// Above 272K: $0.40 input, $1.80 output, $0.04 cached input, $0.50 cache write.
			pricing.TieredInfo(
				pricing.NewRates(0.20, 1.20, 0.02).WithCacheCreation(0, 0, 0.25),
				pricing.Bracket{
					MinContextTokens: 272_001,
					Rates:            pricing.NewRates(0.40, 1.80, 0.04).WithCacheCreation(0, 0, 0.50),
				},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(0.10, 0.60, 0.01).WithCacheCreation(0, 0, 0.125),
					pricing.NewRates(0.20, 0.90, 0.02).WithCacheCreation(0, 0, 0.25),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(0.10, 0.60, 0.01).WithCacheCreation(0, 0, 0.125),
					pricing.NewRates(0.20, 0.90, 0.02).WithCacheCreation(0, 0, 0.25),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(0.40, 2.40, 0.04).WithCacheCreation(0, 0, 0.50),
					pricing.NewRates(0.80, 3.60, 0.08).WithCacheCreation(0, 0, 1.00),
				))),
		gpt56Entry(ModelGPT5_6Terra, catalog.ModelGPT5_6Terra, nil,
			// Per M tokens: $2.00 input, $12.00 output, $0.20 cached input, $2.50 cache write.
			// Above 272K: $4.00 input, $18.00 output, $0.40 cached input, $5.00 cache write.
			pricing.TieredInfo(
				pricing.NewRates(2.00, 12.00, 0.20).WithCacheCreation(0, 0, 2.50),
				pricing.Bracket{
					MinContextTokens: 272_001,
					Rates:            pricing.NewRates(4.00, 18.00, 0.40).WithCacheCreation(0, 0, 5.00),
				},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(1.00, 6.00, 0.10).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 9.00, 0.20).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(1.00, 6.00, 0.10).WithCacheCreation(0, 0, 1.25),
					pricing.NewRates(2.00, 9.00, 0.20).WithCacheCreation(0, 0, 2.50),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(4.00, 24.00, 0.40).WithCacheCreation(0, 0, 5.00),
					pricing.NewRates(8.00, 36.00, 0.80).WithCacheCreation(0, 0, 10.00),
				))),
		// "gpt-5.6" is OpenAI's official alias for Sol.
		gpt56Entry(ModelGPT5_6Sol, catalog.ModelGPT5_6Sol, []string{ModelGPT5_6},
			// Rates from https://developers.openai.com/api/docs/pricing (read 2026-12-07),
			// after the promotional pricing that ran until November 30, 2026.
			// Per M tokens: $5.00 input, $30.00 output, $0.50 cached input, $6.25 cache write.
			// Above 272K: $10.00 input, $45.00 output, $1.00 cached input, $12.50 cache write.
			pricing.TieredInfo(
				pricing.NewRates(5.00, 30.00, 0.50).WithCacheCreation(0, 0, 6.25),
				pricing.Bracket{
					MinContextTokens: 272_001,
					Rates:            pricing.NewRates(10.00, 45.00, 1.00).WithCacheCreation(0, 0, 12.50),
				},
			).
				WithOverride(batchTier, tieredCard(
					pricing.NewRates(2.50, 15.00, 0.25).WithCacheCreation(0, 0, 3.125),
					pricing.NewRates(5.00, 22.50, 0.50).WithCacheCreation(0, 0, 6.25),
				)).
				WithOverride(flexTier, tieredCard(
					pricing.NewRates(2.50, 15.00, 0.25).WithCacheCreation(0, 0, 3.125),
					pricing.NewRates(5.00, 22.50, 0.50).WithCacheCreation(0, 0, 6.25),
				)).
				WithOverride(fastTier, tieredCard(
					pricing.NewRates(10.00, 60.00, 1.00).WithCacheCreation(0, 0, 12.50),
					pricing.NewRates(20.00, 90.00, 2.00).WithCacheCreation(0, 0, 25.00),
				))),

		// GPT-5.5 (May 2026 Flagship)
		{
			ID:           ModelGPT5_5,
			Model:        catalog.ModelGPT5_5,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: withToolSearch(flagshipCaps),
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				// The model page gives only the 1.05M window; gpt-5.6-sol's page, with
				// the same window and 128K output, caps input at 922,000
				// (https://developers.openai.com/api/docs/models/gpt-5.6-sol, read 2026-11-04).
				MaxInputTokens:    922_000,
				MaxOutputTokens:   128000,    // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh},
			},
			Life: catalog.Lifecycle{
				// Available per developers.openai.com/api/docs/changelog (Apr 24, 2026).
				Available: catalog.MustDate("2026-04-24"),
			},
			// Per M tokens: $5.00 input, $30.00 output, $0.50 cached input.
			// Above 272K: $10.00 input, $45.00 output, $1.00 cached input.
			Pricing: pricing.TieredInfo(
				pricing.NewRates(5.00, 30.00, 0.50),
				pricing.Bracket{
					MinContextTokens: 272_001,
					Rates:            pricing.NewRates(10.00, 45.00, 1.00),
				},
			).
				WithOverride(batchTier, tieredCard(pricing.NewRates(2.50, 15.00, 0.25), pricing.NewRates(5.00, 22.50, 0.50))).
				WithOverride(flexTier, tieredCard(pricing.NewRates(2.50, 15.00, 0.25), pricing.NewRates(5.00, 22.50, 0.50))).
				// The page publishes no long-context Fast rate (the model page prices
				// long context for Standard, Batch, and Flex only), so the Fast card
				// is flat: a Fast request above 272K bills at the published Fast
				// rate, a lower bound, instead of an all-zero bracket pricing the
				// whole request at nothing.
				WithOverride(fastTier, flatCard(12.50, 75.00, 1.25)),
		},

		// GPT-5.4 Series (March 2026 Flagship)
		{
			ID:           ModelGPT5_4,
			Model:        catalog.ModelGPT5_4,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: withToolSearch(flagshipCaps),
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				// The model page gives only the 1.05M window; gpt-5.6-sol's page, with
				// the same window and 128K output, caps input at 922,000
				// (https://developers.openai.com/api/docs/models/gpt-5.6-sol, read 2026-11-04).
				MaxInputTokens:    922_000,
				MaxOutputTokens:   128000,    // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh},
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-03-05"),
			},
			// Per M tokens: $2.50 input, $15.00 output, $0.25 cached input.
			// Above 272K: 2x input, 1.5x output, 2x cached (model page).
			Pricing: pricing.TieredInfo(
				pricing.NewRates(2.50, 15.00, 0.25),
				pricing.Bracket{
					MinContextTokens: 272_001,
					Rates:            pricing.NewRates(5.00, 22.50, 0.50),
				},
			).
				WithOverride(batchTier, tieredCard(pricing.NewRates(1.25, 7.50, 0.13), pricing.NewRates(2.50, 11.25, 0.25))).
				WithOverride(flexTier, tieredCard(pricing.NewRates(1.25, 7.50, 0.13), pricing.NewRates(2.50, 11.25, 0.25))).
				// No long-context Fast rate is published, so the Fast card is flat;
				// see GPT-5.5.
				WithOverride(fastTier, flatCard(5.00, 30.00, 0.50)),
		},
		{
			ID:           ModelGPT5_4Mini,
			Model:        catalog.ModelGPT5_4Mini,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: withToolSearch(flagshipCaps),
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    272000, // documented max input; the 400K window reserves 128K for output
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh},
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-03-17"),
			},
			Pricing: pricing.FlatInfo(0.75, 4.50, 0.075).
				WithOverride(batchTier, flatCard(0.375, 2.25, 0.0375)).
				WithOverride(flexTier, flatCard(0.375, 2.25, 0.0375)).
				WithOverride(fastTier, flatCard(1.50, 9.00, 0.15)),
		},
		{
			ID:       ModelGPT5_4Nano,
			Model:    catalog.ModelGPT5_4Nano,
			WireAPIs: chatAndResponsesWireAPIs,
			// Nano is absent from tool_search in the model page's supported tools.
			Capabilities: flagshipCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    272000, // documented max input; the 400K window reserves 128K for output
				MaxOutputTokens:   128000, // 128K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "reasoning_effort"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-03-17"),
				Deprecated: catalog.MustDate("2026-10-01"),
				Retires:    catalog.MustDate("2027-04-01"),
				ReplacedBy: ModelGPT6Luna,
			},
			Pricing: pricing.FlatInfo(0.20, 1.25, 0.02).
				WithOverride(batchTier, flatCard(0.10, 0.625, 0.01)).
				WithOverride(flexTier, flatCard(0.10, 0.625, 0.01)),
		},

		// GPT-4.1 Series (Enhanced Performance)
		{
			ID:           ModelGPT41,
			Model:        catalog.ModelGPT41,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: visionChatCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    1047576, // ~1M context window
				MaxOutputTokens:   32768,   // 32K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-04-14"),
				Deprecated: catalog.MustDate("2026-10-14"),
				Retires:    catalog.MustDate("2027-01-14"),
				ReplacedBy: ModelGPT6Luna,
			},
			Pricing: pricing.FlatInfo(2.00, 8.00, 0.50).
				WithOverride(batchTier, flatCard(1.00, 4.00, 0)).
				WithOverride(fastTier, flatCard(3.50, 14.00, 0.875)),
		},
		{
			ID:           ModelGPT41Mini,
			Model:        catalog.ModelGPT41Mini,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: visionChatCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    1047576, // ~1M context window
				MaxOutputTokens:   32768,   // 32K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-04-14"),
				Deprecated: catalog.MustDate("2026-10-14"),
				Retires:    catalog.MustDate("2027-01-14"),
				ReplacedBy: ModelGPT6Luna,
			},
			Pricing: pricing.FlatInfo(0.40, 1.60, 0.10).
				WithOverride(batchTier, flatCard(0.20, 0.80, 0)).
				WithOverride(fastTier, flatCard(0.70, 2.80, 0.175)),
		},

		// O-Series Reasoning Models
		{
			ID:           ModelO3,
			Model:        catalog.ModelO3,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: oSeriesCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0}, // Reasoning models prefer lower randomness
				MaxInputTokens:   200000,               // 200K context window
				MaxOutputTokens:  100000,               // 100K output tokens
				SupportedParams:  []string{"temperature", "max_tokens", "reasoning_effort", "reasoning_summary"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-04-16"),
				Deprecated: catalog.MustDate("2026-06-11"),
				Retires:    catalog.MustDate("2026-12-11"),
				// Recommended replacement per
				// https://developers.openai.com/api/docs/deprecations (read 2026-12-07).
				ReplacedBy: ModelGPT6_2Sol,
			},
			Pricing: pricing.FlatInfo(2.00, 8.00, 0.50).
				WithOverride(batchTier, flatCard(1.00, 4.00, 0)).
				WithOverride(flexTier, flatCard(1.00, 4.00, 0.25)).
				WithOverride(fastTier, flatCard(3.50, 14.00, 0.875)),
		},
		{
			ID:           ModelO4Mini,
			Model:        catalog.ModelO4Mini,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: oSeriesCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000, // 200K context window
				MaxOutputTokens:  100000, // 100K output tokens
				SupportedParams:  []string{"temperature", "max_tokens", "reasoning_effort", "reasoning_summary"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-04-16"),
				Deprecated: catalog.MustDate("2026-04-22"),
				Retires:    catalog.MustDate("2026-10-23"),
				ReplacedBy: ModelGPT5_6Terra,
			},
			Pricing: pricing.FlatInfo(1.10, 4.40, 0.275).
				WithOverride(batchTier, flatCard(0.55, 2.20, 0)).
				WithOverride(flexTier, flatCard(0.55, 2.20, 0.138)).
				WithOverride(fastTier, flatCard(2.00, 8.00, 0.50)),
		},

		// GPT-4o Series (Multimodal)
		{
			ID:       ModelGPT4O,
			Model:    catalog.ModelGPT4o,
			WireAPIs: chatAndResponsesWireAPIs,
			Capabilities: llm.ModelCapabilities{
				Streaming:        true,
				Tools:            true,
				JSONMode:         true,
				StructuredOutput: true,
				Vision:           true,
				MultiTurn:        true,
				SystemPrompts:    true,
			},
			Modalities: textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    128000, // 128K context window
				MaxOutputTokens:   16384,  // 16K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "logprobs", "seed", "frequency_penalty", "presence_penalty"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
				ConditionalRules: []llm.ConditionalRule{
					{
						Condition: "stream_enabled",
						Disables:  []string{"logprobs"},
						Message:   "logprobs not supported with streaming",
					},
				},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2024-05-13"),
				Deprecated: catalog.MustDate("2026-10-14"),
				Retires:    catalog.MustDate("2027-01-14"),
				ReplacedBy: ModelGPT6Luna,
			},
			Pricing: pricing.FlatInfo(2.50, 10.00, 1.25).
				WithOverride(batchTier, flatCard(1.25, 5.00, 0)).
				WithOverride(fastTier, flatCard(4.25, 17.00, 2.125)),
		},
		{
			ID:           ModelGPT4OMini,
			Model:        catalog.ModelGPT4oMini,
			WireAPIs:     chatAndResponsesWireAPIs,
			Capabilities: visionChatCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    128000, // 128K context window
				MaxOutputTokens:   16384,  // 16K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2024-07-18"),
				Deprecated: catalog.MustDate("2026-10-14"),
				Retires:    catalog.MustDate("2027-01-14"),
				ReplacedBy: ModelGPT6Luna,
			},
			Pricing: pricing.FlatInfo(0.15, 0.60, 0.075).
				WithOverride(batchTier, flatCard(0.075, 0.30, 0)).
				WithOverride(fastTier, flatCard(0.25, 1.00, 0.125)),
		},

		// Legacy but still supported (2025)
		{
			ID:       ModelGPT4Turbo,
			Model:    catalog.ModelGPT4Turbo,
			WireAPIs: chatAndResponsesWireAPIs,
			// The model page lists no structured_outputs support.
			Capabilities: withoutStructuredOutput(visionChatCaps),
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    128000, // 128K context window
				MaxOutputTokens:   4096,   // 4K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Life: catalog.Lifecycle{
				// Available per developers.openai.com/api/docs/changelog (Apr 9, 2024):
				// GPT-4 Turbo GA.
				Available:  catalog.MustDate("2024-04-09"),
				Deprecated: catalog.MustDate("2026-04-22"),
				Retires:    catalog.MustDate("2026-10-23"),
				ReplacedBy: ModelGPT5_6Sol,
			},
			// Every pricing table lists GPT-4 Turbo only as
			// gpt-4-turbo-2024-04-09, the alias's sole snapshot; Standard and
			// Batch both come from that row.
			Pricing: pricing.FlatInfo(10.00, 30.00, 0).
				WithOverride(batchTier, flatCard(5.00, 15.00, 0)),
		},
		{
			ID:       ModelGPT35Turbo,
			Model:    catalog.ModelGPT35Turbo,
			WireAPIs: chatAndResponsesWireAPIs,
			// The model page lists no structured_outputs support.
			Capabilities: withoutStructuredOutput(textChatCaps),
			Modalities:   textOnly,
			Constraints: llm.ModelConstraints{
				TemperatureRange:  [2]float64{0.0, 2.0},
				MaxInputTokens:    16385, // 16K context window
				MaxOutputTokens:   4096,  // 4K output tokens
				SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"},
				MutuallyExclusive: [][]string{{"temperature", "top_p"}},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2023-03-01"),
				Deprecated: catalog.MustDate("2026-04-22"),
				Retires:    catalog.MustDate("2026-10-23"),
				ReplacedBy: ModelGPT5_6Terra,
			},
			Pricing: pricing.FlatInfo(0.50, 1.50, 0),
		},

		// O1 Pro - Advanced reasoning model
		{
			ID:           ModelO1Pro,
			Model:        catalog.ModelO1Pro,
			WireAPIs:     responsesOnlyWireAPIs,
			Capabilities: oSeriesProCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0}, // Reasoning models prefer lower randomness
				MaxInputTokens:   200000,               // 200K context window
				MaxOutputTokens:  100000,               // 100K output tokens
				SupportedParams:  []string{"temperature", "max_tokens", "reasoning_effort", "reasoning_summary"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-03-19"),
				Deprecated: catalog.MustDate("2026-04-22"),
				Retires:    catalog.MustDate("2026-10-23"),
				ReplacedBy: ModelGPT5_6Sol,
			},
			// No cached-input rate is published for o1-pro.
			Pricing: pricing.FlatInfo(150.00, 600.00, 0).
				WithOverride(batchTier, flatCard(75.00, 300.00, 0)),
		},

		// O3 Pro - Professional-grade reasoning
		{
			ID:           ModelO3Pro,
			Model:        catalog.ModelO3Pro,
			WireAPIs:     responsesOnlyWireAPIs,
			Capabilities: oSeriesProCaps,
			Modalities:   textImage,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0}, // Reasoning models prefer lower randomness
				MaxInputTokens:   200000,               // 200K context window
				MaxOutputTokens:  100000,               // 100K output tokens
				SupportedParams:  []string{"temperature", "max_tokens", "reasoning_effort", "reasoning_summary"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-06-10"),
				Deprecated: catalog.MustDate("2026-06-11"),
				Retires:    catalog.MustDate("2026-12-11"),
				// Recommended replacement per
				// https://developers.openai.com/api/docs/deprecations (read 2026-12-07):
				// gpt-6.2-sol with reasoning.mode pro.
				ReplacedBy: ModelGPT6_2Sol,
			},
			Pricing: pricing.FlatInfo(20.00, 80.00, 0).
				WithOverride(batchTier, flatCard(10.00, 40.00, 0)),
		},
	}
}

// gpt56Entry builds one GPT-5.6 family entry. Sol, Terra, and Luna share
// every capability, constraint, and lifecycle attribute — they differ only
// in identity and rates.
func gpt56Entry(id string, model catalog.ModelID, aliases []string, rates pricing.Info) catalog.Entry {
	return catalog.Entry{
		ID:       id,
		Model:    model,
		WireAPIs: chatAndResponsesWireAPIs,
		Aliases:  aliases,
		Capabilities: llm.ModelCapabilities{
			ToolSearchProtocol: llm.ToolSearchProtocolOpenAI,
			Streaming:          true,
			Tools:              true,
			JSONMode:           true,
			StructuredOutput:   true,
			Vision:             true,
			MultiTurn:          true,
			SystemPrompts:      true,
			Reasoning:          true,
		},
		Modalities: textImage,
		Constraints: llm.ModelConstraints{
			TemperatureRange:  [2]float64{0.0, 2.0},
			MaxInputTokens:    922_000, // documented max input; the 1.05M window reserves 128K for output
			MaxOutputTokens:   128_000,
			SupportedParams:   []string{"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "reasoning_summary"},
			MutuallyExclusive: [][]string{{"temperature", "top_p"}},
		},
		Reasoning: catalog.ReasoningSupport{
			Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
		},
		Life: catalog.Lifecycle{
			Available: catalog.MustDate("2026-07-09"),
		},
		Pricing: rates,
	}
}

// gpt6Entry builds a GPT-6 Sol, GPT-6 Luna, GPT-6.1 Sol, GPT-6.1 Terra,
// GPT-6.2 Astra, GPT-6.2 Sol, or GPT-6.3 Astra entry. They share Astra's capability surface and limits and differ in
// identity, efforts, availability, and rates: GPT-6 Sol, GPT-6 Luna, and
// GPT-6.1 Terra, unlike Astra, accept reasoning effort none; GPT-6.1 Sol
// does not.
func gpt6Entry(id string, model catalog.ModelID, efforts []ReasoningEffort, available time.Time, rates pricing.Info) catalog.Entry {
	return catalog.Entry{
		ID:           id,
		Model:        model,
		WireAPIs:     chatAndResponsesWireAPIs,
		Capabilities: withToolSearch(flagshipCaps),
		Modalities:   textImage,
		Constraints: llm.ModelConstraints{
			MaxInputTokens:  922_000, // documented max input; the 1.05M window reserves 128K for output
			MaxOutputTokens: 128_000,
			SupportedParams: []string{"max_tokens", "reasoning_effort", "reasoning_summary"},
		},
		Reasoning: catalog.ReasoningSupport{Efforts: efforts},
		Life:      catalog.Lifecycle{Available: available},
		Pricing:   rates,
	}
}

// Selectors for the Batch, Flex, and Fast rate cards. Each keys on the tier
// OpenAI reports in a response's service_tier, which is what pricing
// matches: "flex" for Flex, and "priority" for Fast mode. OpenAI's
// fast-mode guide says GPT-5.6 and earlier report "priority" whether the
// request asked for "priority" or "fast"; later models may report "fast",
// which llm.NormalizeServiceTier folds into the same tier. The service_tier
// enum has no batch value, so Batch rates apply only when a caller pricing
// Batch API usage selects llm.ServiceTierBatch.
var (
	batchTier = pricing.Selector{ServiceTier: llm.ServiceTierBatch}
	flexTier  = pricing.Selector{ServiceTier: llm.ServiceTierFlex}
	fastTier  = pricing.Selector{ServiceTier: llm.ServiceTierPriority}

	ultrafastTier = pricing.Selector{ServiceTier: llm.ServiceTierUltrafast}
)

// flatCard is a tier rate card for a model priced flat across its window.
// Arguments follow pricing.NewRates: USD per million input, output, and
// cached-input tokens.
func flatCard(input, output, cached float64) pricing.RateCard {
	return pricing.RateCard{Base: pricing.NewRates(input, output, cached)}
}

// tieredCard is a tier rate card whose long rates replace the short ones
// for the full request above 272K input tokens, the threshold the Standard
// cards bracket at.
func tieredCard(short, long pricing.Rates) pricing.RateCard {
	return pricing.RateCard{
		Base:     short,
		Brackets: []pricing.Bracket{{MinContextTokens: 272_001, Rates: long}},
	}
}

func withToolSearch(caps llm.ModelCapabilities) llm.ModelCapabilities {
	caps.ToolSearchProtocol = llm.ToolSearchProtocolOpenAI
	return caps
}

// withAudioInput adds audio to an entry's input modalities and capabilities.
func withAudioInput(e catalog.Entry) catalog.Entry {
	e.Modalities = textImageAudio
	e.Capabilities.Audio = true

	return e
}

func withoutStructuredOutput(caps llm.ModelCapabilities) llm.ModelCapabilities {
	caps.StructuredOutput = false
	return caps
}
