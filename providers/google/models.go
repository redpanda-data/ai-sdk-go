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
	"sync"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/pricing"
)

// Model ID constants for Google Gemini models.
const (
	ModelGeminiHelium    = "gemini-helium"
	ModelGemini4Neon     = "gemini-4-neon"
	ModelGemini4Hydrogen = "gemini-4-hydrogen"
	ModelGemini4Carbon   = "gemini-4-carbon"
	// ModelGemini4Argon is Gemini 4 Argon.
	//
	// Deprecated: deprecated by Google on 2026-12-01; from 2026-12-15
	// requests route to gemini-4-carbon. Use [ModelGemini4Carbon].
	ModelGemini4Argon  = "gemini-4-argon"
	ModelGemini38Flash = "gemini-3.8-flash"
	// ModelGemini37Flash is Gemini 3.7 Flash.
	//
	// Deprecated: deprecated by Google on 2026-10-08; requests route to
	// gemini-3.8-flash. Use [ModelGemini38Flash].
	ModelGemini37Flash     = "gemini-3.7-flash"
	ModelGemini36Flash     = "gemini-3.6-flash"
	ModelGemini35FlashLite = "gemini-3.5-flash-lite"
	// ModelGemini35Flash is Gemini 3.5 Flash.
	//
	// Deprecated: deprecated by Google on 2026-10-08; requests route to
	// gemini-3.6-flash. Use [ModelGemini36Flash].
	ModelGemini35Flash      = "gemini-3.5-flash"
	ModelGemini31ProPreview = "gemini-3.1-pro-preview"
	ModelGemini31FlashLite  = "gemini-3.1-flash-lite"
	// ModelGemini3ProPreview is Gemini 3 Pro Preview.
	//
	// Deprecated: retired by Google on 2026-03-09 and no longer listed by
	// the models API; requests fail. Use [ModelGemini31ProPreview]. The
	// catalog entry remains so historical usage stays priceable.
	ModelGemini3ProPreview   = "gemini-3-pro-preview"
	ModelGemini3FlashPreview = "gemini-3-flash-preview"
	// ModelGemini25Pro is Gemini 2.5 Pro.
	//
	// Deprecated: deprecated by Google on 2026-11-02; from 2026-12-01
	// requests route to gemini-3.8-flash. Use [ModelGemini38Flash].
	ModelGemini25Pro = "gemini-2.5-pro"
	// ModelGemini25Flash is Gemini 2.5 Flash.
	//
	// Deprecated: deprecated by Google on 2026-11-02; from 2026-12-01
	// requests route to gemini-3.5-flash-lite. Use [ModelGemini35FlashLite].
	ModelGemini25Flash     = "gemini-2.5-flash"
	ModelGemini25FlashLite = "gemini-2.5-flash-lite"
)

// ProviderName is the catalog key Provider.Name() returns; see
// pricing.ProviderKey.
const ProviderName = "gcp.gemini"

var catalogOnce = sync.OnceValue(func() *catalog.Catalog {
	return catalog.MustNew(ProviderName, entries())
})

// Catalog returns the validated Google model catalog: every offering with
// its capabilities, constraints, modalities, reasoning controls, pricing,
// and lifecycle. The catalog is immutable and shared; all reads return
// deep copies.
func Catalog() *catalog.Catalog {
	return catalogOnce()
}

// thinkingBudgetConstraints is the wire-level validation for Gemini 2.5's
// numeric thinking budgets. The public signal that a model accepts a
// budget is catalog Reasoning.Budget; the exact numeric ranges are a
// Google wire detail that stays provider-local, keyed by offering ID in
// thinkingBudgets below.
type thinkingBudgetConstraints struct {
	min          int32
	max          int32
	allowZero    bool
	allowDynamic bool
}

func (c *thinkingBudgetConstraints) supports(budget int32) bool {
	if c == nil {
		return false
	}

	if budget == -1 {
		return c.allowDynamic
	}

	if budget == 0 {
		return c.allowZero
	}

	return budget >= c.min && budget <= c.max
}

var (
	// Gemini 3 uses discrete thinking levels, while Gemini 2.5 uses token
	// budgets with model-specific ranges:
	// https://ai.google.dev/gemini-api/docs/generate-content/thinking
	gemini3ReasoningEfforts = []ReasoningEffort{
		ReasoningEffortMinimal,
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
	}
	gemini3ProReasoningEfforts = []ReasoningEffort{
		ReasoningEffortLow,
		ReasoningEffortHigh,
	}
	gemini31ProReasoningEfforts = []ReasoningEffort{
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
	}
	// Gemini 3.7 Flash, 3.8 Flash, and 4 Argon reject "minimal" ("minimal
	// is not supported and returns an error" — model pages); 4 Carbon's
	// page lists only low, medium and high.
	gemini37FlashReasoningEfforts = []ReasoningEffort{
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
	}
	// Gemini 4 Hydrogen and 4 Neon add xhigh and reject minimal
	// (https://ai.google.dev/gemini-api/docs/thinking, read 2026-11-23).
	gemini4XHighReasoningEfforts = []ReasoningEffort{
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
		ReasoningEffortXHigh,
	}
	// Gemini Helium takes all five levels, minimal through xhigh
	// (https://ai.google.dev/gemini-api/docs/models/gemini-helium, read
	// 2026-12-21).
	geminiHeliumReasoningEfforts = []ReasoningEffort{
		ReasoningEffortMinimal,
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
		ReasoningEffortXHigh,
	}
	// Gemini 2.5 Flash-Lite takes low, medium and high thinking levels, off
	// by default (https://ai.google.dev/gemini-api/docs/thinking, read
	// 2026-12-14), beside its numeric budget.
	gemini25FlashLiteReasoningEfforts = []ReasoningEffort{
		ReasoningEffortLow,
		ReasoningEffortMedium,
		ReasoningEffortHigh,
	}
)

// thinkingBudgets holds the numeric budget ranges per offering. Every
// offering with catalog Reasoning.Budget == true must have an entry here
// and vice versa (pinned by TestThinkingBudgetTableMatchesCatalog).
var thinkingBudgets = map[string]*thinkingBudgetConstraints{
	ModelGemini25Pro: {
		min:          128,
		max:          32768,
		allowDynamic: true,
	},
	ModelGemini25Flash: {
		min:          1,
		max:          24576,
		allowZero:    true,
		allowDynamic: true,
	},
	ModelGemini25FlashLite: {
		min:          512,
		max:          24576,
		allowZero:    true,
		allowDynamic: true,
	},
}

// geminiCaps is the capability set shared by every catalogued Gemini
// model.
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

// geminiModalities is shared by every catalogued Gemini model: text,
// image, audio, video, and PDF inputs; text output.
var geminiModalities = catalog.Modalities{
	Input: []catalog.Modality{
		catalog.ModalityText, catalog.ModalityImage, catalog.ModalityAudio,
		catalog.ModalityVideo, catalog.ModalityDocument,
	},
	Output: []catalog.Modality{catalog.ModalityText},
}

// geminiParams is the request-parameter surface shared by every
// catalogued Gemini model.
var geminiParams = []string{"temperature", "top_p", "top_k", "max_tokens", "stop", "presence_penalty", "frequency_penalty"}

// geminiNoPenaltyParams is for models whose model page says custom frequency
// and presence penalty values "will throw an error" (Gemini 3.6 Flash and
// 3.5 Flash-Lite).
var geminiNoPenaltyParams = []string{"temperature", "top_p", "top_k", "max_tokens", "stop"}

var generateContentWireAPIs = []catalog.WireAPI{
	{Protocol: catalog.WireProtocolGeminiGenerateContent, Transport: catalog.WireTransportDirect},
}

// entries returns the authored Google catalog.
// Model data: https://ai.google.dev/gemini-api/docs/models
//
// Lifecycle comes from the Gemini API's deprecations page and changelog,
// never from Vertex. Their dates are floors, so Retires stays unset.
func entries() []catalog.Entry {
	return []catalog.Entry{
		{
			// https://ai.google.dev/gemini-api/docs/models/gemini-helium
			// (read 2026-12-21).
			ID:           ModelGeminiHelium,
			Model:        catalog.ModelGeminiHelium,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// The model page lists minimal, low, medium, high (default) and
			// xhigh.
			Reasoning: catalog.ReasoningSupport{
				Efforts: geminiHeliumReasoningEfforts,
			},
			// The 1M window is shared by input and output. 65536 is the
			// single-request default and cap, streaming and non-streaming;
			// longer output needs a background request. Custom temperature
			// and top_p are ignored (whats-new-gemini-helium, read
			// 2026-12-21); penalties are left out as for 4 Argon.
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			// GA on 2026-12-18 per the changelog and deprecations page
			// (https://ai.google.dev/gemini-api/docs/deprecations, read
			// 2026-12-21); no shutdown date announced.
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-12-18"),
			},
			// Standard paid tier $1.50/$7.50, implicit cache $0.075, flat across
			// the 1M window (https://ai.google.dev/gemini-api/docs/pricing, read
			// 2026-12-21). From 2027-01-12 cache writes on Gemini 4 models cost
			// 1.25x the base input rate
			// (https://ai.google.dev/gemini-api/docs/changelog, read 2026-12-21);
			// only today's rates are tracked.
			Pricing: pricing.FlatInfo(1.50, 7.50, 0.075),
		},
		{
			// https://ai.google.dev/gemini-api/docs/models/gemini-4-neon
			// (read 2026-11-23).
			ID:           ModelGemini4Neon,
			Model:        catalog.ModelGemini4Neon,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// The model page lists low, medium, high (default) and xhigh; minimal
			// returns an error (whats-new-gemini-4-neon, read 2026-11-23).
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini4XHighReasoningEfforts,
			},
			// The 1M window is shared by input and output. 65536 is the
			// synchronous output cap, streaming and non-streaming; long decode
			// up to the full window needs a background request. Custom
			// temperature, top_p, and top_k are ignored
			// (whats-new-gemini-4-neon, read 2026-11-23); penalties are left
			// out as for 4 Argon.
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			// GA on 2026-11-18 per the changelog and deprecations page
			// (https://ai.google.dev/gemini-api/docs/deprecations, read
			// 2026-11-23); no shutdown date announced.
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-11-18"),
			},
			// Standard paid tier $3.00/$15.00, implicit cache $0.15, flat across
			// the 1M window (https://ai.google.dev/gemini-api/docs/pricing, read
			// 2026-11-23). From 2027-01-12 cache writes on Gemini 4 models cost
			// 1.25x the base input rate
			// (https://ai.google.dev/gemini-api/docs/changelog, read 2026-12-14);
			// only today's rates are tracked.
			Pricing: pricing.FlatInfo(3.00, 15.00, 0.15),
		},
		{
			// https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen
			// (read 2026-11-16).
			ID:           ModelGemini4Hydrogen,
			Model:        catalog.ModelGemini4Hydrogen,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// The model page lists low, medium, high (default) and xhigh; MINIMAL
			// returns an error (model page and thinking page, read 2026-11-23).
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini4XHighReasoningEfforts,
			},
			// The 1M window is shared by input and output. 65536 is the
			// synchronous output cap, streaming and non-streaming; long decode
			// up to the full window needs a background request. Custom
			// temperature, top_p, and top_k are ignored
			// (whats-new-gemini-4-hydrogen, read 2026-11-16); penalties are left
			// out as for 4 Argon.
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			// GA on 2026-11-12 per the changelog and deprecations page
			// (https://ai.google.dev/gemini-api/docs/deprecations, read
			// 2026-11-16); no shutdown date announced.
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-11-12"),
			},
			// Standard paid tier $1.50/$7.50, implicit cache $0.075, flat across
			// the 1M window (https://ai.google.dev/gemini-api/docs/pricing, read
			// 2026-11-16). From 2027-01-12 cache writes on Gemini 4 models cost
			// 1.25x the base input rate
			// (https://ai.google.dev/gemini-api/docs/changelog, read 2026-12-14);
			// only today's rates are tracked.
			Pricing: pricing.FlatInfo(1.50, 7.50, 0.075),
		},
		{
			// https://ai.google.dev/gemini-api/docs/models/gemini-4-carbon
			// (read 2026-11-12).
			ID:           ModelGemini4Carbon,
			Model:        catalog.ModelGemini4Carbon,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// low, medium (default), high; no thinking budget.
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini37FlashReasoningEfforts,
			},
			// The 1M window is shared by input and output. 65536 is the
			// synchronous output cap; long decode up to the full window
			// needs a background request. Custom temperature, top_p, and
			// top_k are ignored (whats-new-gemini-4-carbon, read
			// 2026-11-12); penalties are left out as for 4 Argon.
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			// GA on 2026-11-10 per the changelog and deprecations page
			// (https://ai.google.dev/gemini-api/docs/deprecations, read
			// 2026-11-12); no shutdown date announced.
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-11-10"),
			},
			// Standard paid tier $4.00/$20.00, cache $0.20, since the
			// introductory period ended on 2026-11-30
			// (https://ai.google.dev/gemini-api/docs/pricing, read
			// 2026-12-07). No long-context tier is published. From 2027-01-12
			// cache writes on Gemini 4 models cost 1.25x the base input rate
			// (https://ai.google.dev/gemini-api/docs/changelog, read
			// 2026-12-14); only today's rates are tracked.
			Pricing: pricing.FlatInfo(4.00, 20.00, 0.20),
		},
		{
			// https://ai.google.dev/gemini-api/docs/models/gemini-4-argon
			ID:           ModelGemini4Argon,
			Model:        catalog.ModelGemini4Argon,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// low, medium (default), high; no thinking budget.
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini37FlashReasoningEfforts,
			},
			// The 1M window is shared by input and output. 65536 is the
			// synchronous output cap; long decode up to the full window
			// needs a background request. Custom temperature, top_p, and
			// top_k are accepted but ignored; penalties return HTTP 400.
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			// Deprecated 2026-12-01 per the Gemini API changelog
			// (https://ai.google.dev/gemini-api/docs/changelog, read
			// 2026-12-07). From 2026-12-15 requests route to gemini-4-carbon,
			// the deprecations page's replacement; that date is a floor, so
			// Retires stays unset
			// (https://ai.google.dev/gemini-api/docs/deprecations, read
			// 2026-12-07).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-10-13"),
				Deprecated: catalog.MustDate("2026-12-01"),
				ReplacedBy: ModelGemini4Carbon,
			},
			// Standard paid tier $4.00/$20.00, cache $0.20, since the
			// introductory period ended on 2026-11-30
			// (https://ai.google.dev/gemini-api/docs/pricing, read
			// 2026-12-07). No long-context tier is published.
			Pricing: pricing.FlatInfo(4.00, 20.00, 0.20),
		},
		{
			ID:           ModelGemini38Flash,
			Model:        catalog.ModelGemini38Flash,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini37FlashReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiParams,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-09-02"),
			},
			// Google lists $0.75/$3.75 (cache $0.075) through 2026-12-31,
			// rising to $1.50/$7.50/$0.15 on 2027-01-01. Only the rate in
			// effect is tracked. No long-context tier is published.
			Pricing: pricing.FlatInfo(0.75, 3.75, 0.075),
		},
		{
			ID:           ModelGemini37Flash,
			Model:        catalog.ModelGemini37Flash,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini37FlashReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiParams,
			},
			// Deprecated 2026-10-08 per the Gemini API changelog
			// (https://ai.google.dev/gemini-api/docs/changelog, read
			// 2026-11-04); the endpoint is not shutting down and routes to
			// gemini-3.8-flash (deprecations page, read 2026-11-04). The
			// pricing page no longer lists it, so the rates stay as last read.
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-08-13"),
				Deprecated: catalog.MustDate("2026-10-08"),
				ReplacedBy: ModelGemini38Flash,
			},
			// Google lists $0.75/$3.75 (cache $0.075) through 2026-12-31,
			// rising to $1.50/$7.50/$0.15 on 2027-01-01. Only the rate in
			// effect is tracked. No long-context tier is published.
			Pricing: pricing.FlatInfo(0.75, 3.75, 0.075),
		},
		{
			ID:           ModelGemini36Flash,
			Model:        catalog.ModelGemini36Flash,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// Thinking levels per ai.google.dev/gemini-api/docs/thinking.
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini3ReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-07-21"),
			},
			// Google lists $0.75/$3.75 through 2026-12-31, rising to
			// $1.50/$7.50 on 2027-01-01. Only the rate in effect is tracked.
			Pricing: pricing.FlatInfo(0.75, 3.75, 0.075),
		},
		{
			ID:           ModelGemini35FlashLite,
			Model:        catalog.ModelGemini35FlashLite,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// Thinking levels per ai.google.dev/gemini-api/docs/thinking.
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini3ReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiNoPenaltyParams,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-07-21"),
			},
			Pricing: pricing.FlatInfo(0.30, 2.50, 0.03),
		},
		{
			// https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite
			ID:           ModelGemini31FlashLite,
			Model:        catalog.ModelGemini31FlashLite,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			// minimal (default), low, medium, high per
			// ai.google.dev/gemini-api/docs/gemini-3.
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini3ReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536,
				SupportedParams:  geminiParams,
			},
			// May 7, 2027 is a floor, so Retires stays unset.
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-05-07"),
				ReplacedBy: ModelGemini35FlashLite,
			},
			// Text/image/video rates. Audio input is $0.50 (cache $0.05); the
			// pricing package has no per-modality bucket.
			Pricing: pricing.FlatInfo(0.25, 1.50, 0.025),
		},
		{
			ID:           ModelGemini35Flash,
			Model:        catalog.ModelGemini35Flash,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini3ReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576,
				MaxOutputTokens:  65536, // model page, read 2026-11-04
				SupportedParams:  geminiParams,
			},
			// Deprecated 2026-10-08 per the Gemini API changelog
			// (https://ai.google.dev/gemini-api/docs/changelog, read
			// 2026-11-04); the endpoint is not shutting down and routes to
			// gemini-3.6-flash, the deprecations page's replacement (read
			// 2026-11-04). The pricing page no longer lists it, so the rates
			// stay as last read.
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2026-05-19"),
				Deprecated: catalog.MustDate("2026-10-08"),
				ReplacedBy: ModelGemini36Flash,
			},
			Pricing: pricing.FlatInfo(1.50, 9.00, 0.15),
		},
		{
			ID:           ModelGemini31ProPreview,
			Model:        catalog.ModelGemini31ProPreview,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini31ProReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // model page, read 2026-11-04
				SupportedParams:  geminiParams,
			},
			Life: catalog.Lifecycle{
				Stage:     catalog.StagePreview,
				Available: catalog.MustDate("2026-02-19"),
			},
			Pricing: pricing.TieredInfo(
				pricing.NewRates(2.00, 12.00, 0.20),
				pricing.Bracket{
					MinContextTokens: 200_001,
					Rates:            pricing.NewRates(4.00, 18.00, 0.40),
				},
			),
		},
		{
			ID:           ModelGemini3ProPreview,
			Model:        catalog.ModelGemini3ProPreview,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini3ProReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65535,   // 65K output tokens
				SupportedParams:  geminiParams,
			},
			Life: catalog.Lifecycle{
				Stage:      catalog.StagePreview,
				Available:  catalog.MustDate("2025-11-18"),
				Retires:    catalog.MustDate("2026-03-09"),
				ReplacedBy: ModelGemini31ProPreview,
			},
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
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts: gemini3ReasoningEfforts,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // model page, read 2026-11-04
				SupportedParams:  geminiParams,
			},
			Life: catalog.Lifecycle{
				Stage:      catalog.StagePreview,
				Available:  catalog.MustDate("2025-12-17"),
				ReplacedBy: ModelGemini36Flash,
			},
			Pricing: pricing.FlatInfo(0.50, 3.00, 0.05),
		},
		{
			ID:           ModelGemini25Pro,
			Model:        catalog.ModelGemini25Pro,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				// Gemini 2.5 thinking is controlled by a numeric token budget
				// (ranges in thinkingBudgets); -1 selects dynamic thinking.
				Adaptive: true,
				Budget:   true,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // model page, read 2026-11-04
				SupportedParams:  geminiParams,
			},
			// Deprecated 2026-11-02 per the Gemini API changelog
			// (https://ai.google.dev/gemini-api/docs/changelog, read
			// 2026-11-04). From 2026-12-01 requests route to gemini-3.8-flash,
			// so Retires stays unset.
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-06-17"),
				Deprecated: catalog.MustDate("2026-11-02"),
				// Google recommends 3.8 Flash; no stable Pro successor exists.
				ReplacedBy: ModelGemini38Flash,
			},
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
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Adaptive: true,
				Budget:   true,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // model page, read 2026-11-04
				SupportedParams:  geminiParams,
			},
			// Deprecated 2026-11-02 per the Gemini API changelog
			// (https://ai.google.dev/gemini-api/docs/changelog, read
			// 2026-11-04). From 2026-12-01 requests route to
			// gemini-3.5-flash-lite, the deprecations page's replacement, so
			// Retires stays unset.
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-06-17"),
				Deprecated: catalog.MustDate("2026-11-02"),
				ReplacedBy: ModelGemini35FlashLite,
			},
			Pricing: pricing.FlatInfo(0.30, 2.50, 0.03),
		},
		{
			ID:           ModelGemini25FlashLite,
			Model:        catalog.ModelGemini25FlashLite,
			WireAPIs:     generateContentWireAPIs,
			Capabilities: geminiCaps,
			Modalities:   geminiModalities,
			Reasoning: catalog.ReasoningSupport{
				Efforts:  gemini25FlashLiteReasoningEfforts,
				Adaptive: true,
				Budget:   true,
			},
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 2.0},
				MaxInputTokens:   1048576, // 1M input tokens
				MaxOutputTokens:  65536,   // model page, read 2026-11-04
				SupportedParams:  geminiParams,
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-07-22"),
				ReplacedBy: ModelGemini35FlashLite,
			},
			Pricing: pricing.FlatInfo(0.10, 0.40, 0.01),
		},
	}
}
