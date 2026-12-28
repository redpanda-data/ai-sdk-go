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
	"sync"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/pricing"
)

// Model ID constants for Anthropic Claude models.
// These are model family identifiers (non-timestamped). The Anthropic API
// accepts them directly and resolves to the latest snapshot.
const (
	ModelClaudeFable52  = "claude-fable-5-2"
	ModelClaudeFable51  = "claude-fable-5-1"
	ModelClaudeFable5   = "claude-fable-5"
	ModelClaudeOpus56   = "claude-opus-5-6"
	ModelClaudeOpus55   = "claude-opus-5-5"
	ModelClaudeOpus5    = "claude-opus-5"
	ModelClaudeSonnet56 = "claude-sonnet-5-6"
	ModelClaudeSonnet55 = "claude-sonnet-5-5"
	ModelClaudeSonnet5  = "claude-sonnet-5"
	ModelClaudeSonnet46 = "claude-sonnet-4-6"

	// ModelClaudeSonnet45 is Claude Sonnet 4.5.
	//
	// Deprecated: Anthropic deprecated Claude Sonnet 4.5 on 2026-09-30; it
	// retired 2026-11-30. Use [ModelClaudeSonnet56].
	ModelClaudeSonnet45 = "claude-sonnet-4-5"
	ModelClaudeHaiku55  = "claude-haiku-5-5"
	ModelClaudeHaiku45  = "claude-haiku-4-5"
	ModelClaudeOpus48   = "claude-opus-4-8"
	ModelClaudeOpus47   = "claude-opus-4-7"
	ModelClaudeOpus46   = "claude-opus-4-6"

	// ModelClaudeOpus45 is Claude Opus 4.5.
	//
	// Deprecated: Anthropic deprecated Claude Opus 4.5 on 2026-11-23; it
	// retires 2027-01-22. Use [ModelClaudeOpus56].
	ModelClaudeOpus45 = "claude-opus-4-5"

	// ModelClaudeOpus41 is Claude Opus 4.1.
	//
	// Deprecated: retired by Anthropic on 2026-08-05; requests fail. Use
	// [ModelClaudeOpus48]. The catalog entry remains so historical usage
	// stays priceable.
	ModelClaudeOpus41 = "claude-opus-4-1"
)

// ReasoningEffort controls how much work a model spends on reasoning
// (sent as the "effort" field of Anthropic's output_config). It is an
// alias of [llm.ReasoningEffort] so effort values are portable across
// provider packages; the constants below declare the values Claude models
// accept. Which subset a specific model supports is validated against the
// model catalog in NewModel.
type ReasoningEffort = llm.ReasoningEffort

const (
	// ReasoningEffortLow biases the model toward fast, shallow reasoning.
	ReasoningEffortLow ReasoningEffort = "low"
	// ReasoningEffortMedium is the balanced middle setting.
	ReasoningEffortMedium ReasoningEffort = "medium"
	// ReasoningEffortHigh biases the model toward deep reasoning.
	ReasoningEffortHigh ReasoningEffort = "high"
	// ReasoningEffortXHigh spends very high effort (frontier models, Opus 4.7+).
	ReasoningEffortXHigh ReasoningEffort = "xhigh"
	// ReasoningEffortMax removes all effort ceilings (frontier models, Opus 4.6+).
	ReasoningEffortMax ReasoningEffort = "max"
)

// Speed controls the inference speed mode for supported models. It is
// an alias of llm.Speed so catalog authors can pass Speed constants
// into pricing.Selector without casting.
type Speed = llm.Speed

// Speed values Claude models accept.
const (
	SpeedStandard = llm.SpeedStandard
	SpeedFast     = llm.SpeedFast
)

// ProviderName is the catalog key Provider.Name() returns; see pricing.ProviderKey.
const ProviderName = "anthropic"

var catalogOnce = sync.OnceValue(func() *catalog.Catalog {
	return catalog.MustNew(ProviderName, entries())
})

// Catalog returns the validated Anthropic model catalog: every offering
// with its capabilities, constraints, modalities, reasoning controls,
// pricing, and lifecycle. The catalog is immutable and shared; all reads
// return deep copies.
func Catalog() *catalog.Catalog {
	return catalogOnce()
}

// claudeCaps is the shared Claude capability set. Structured outputs are
// generally available via output_config.format with a json_schema; JSONMode is
// false because Anthropic has no schemaless JSON mode. Every catalogued Claude
// is multimodal-in. Hosted tool search is off here and opted into per entry
// with claudeCapsWithToolSearch, so a new model fails closed to local discovery
// until its support is verified.
var claudeCaps = llm.ModelCapabilities{
	Streaming:        true,
	Tools:            true,
	StructuredOutput: true,
	Vision:           true,
	MultiTurn:        true,
	SystemPrompts:    true,
	Reasoning:        true,
}

// claudeCapsWithToolSearch marks the models on Anthropic's tool search
// compatibility list as of 2026-10-26 (Fable 5.2 added 2026-11-12, Opus 5.6
// 2026-12-24, Sonnet 5.6 2026-12-25): Fable 5.2, Fable 5.1, Fable 5, Opus 5.6,
// Opus 5.5, Opus 5, Opus 4.8, 4.7, 4.6 and 4.5, Sonnet 5.6, 5.5, 5, 4.6 and 4.5,
// Haiku 5.5 and 4.5. Opus 4.1 is
// explicitly unsupported, so it keeps claudeCaps and local discovery:
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool#model-compatibility
var claudeCapsWithToolSearch = func() llm.ModelCapabilities {
	caps := claudeCaps
	caps.ToolSearchProtocol = llm.ToolSearchProtocolAnthropic

	return caps
}()

// claudeModalities is shared by every catalogued Claude model: text,
// image, and PDF inputs; text output.
var claudeModalities = catalog.Modalities{
	Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityDocument},
	Output: []catalog.Modality{catalog.ModalityText},
}

var messagesWireAPIs = []catalog.WireAPI{
	{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportDirect},
}

// messagesTokenCounting is /v1/messages/count_tokens, which Anthropic
// documents for every active model:
// https://platform.claude.com/docs/en/build-with-claude/token-counting
// Retired models stay empty because the page lists only active ones.
var messagesTokenCounting = []catalog.WireAPI{
	{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportDirect},
}

// US-only inference (inference_geo "us") bills every rate of Claude 4.6 and
// later at 1.1x, brackets and fast mode included; pricing selects it from the
// response's usage.inference_geo. The pricing page prints no US rates, so the
// override cards below are estimated at 1.1x the printed ones, per
// https://platform.claude.com/docs/en/about-claude/pricing#data-residency-pricing
// (read 2026-11-02).
var (
	usInferenceGeo     = pricing.Selector{Region: "us"}
	fastUSInferenceGeo = pricing.Selector{Speed: SpeedFast, Region: "us"}
)

// entries returns the authored Anthropic catalog.
//
// Lifecycle sourcing: Anthropic's model-deprecations page
// (https://platform.claude.com/docs/en/about-claude/model-deprecations).
// Anthropic publishes tentative retirement dates as "not sooner than"
// floors — those are lower bounds, not shutdown dates, so Retires stays
// unset until an exact date is announced. Available is the first-party
// launch date (Anthropic is the launch platform, so it equals the
// model's release date).
//
// The catalog is append-only: retired models keep their entries (with
// Retires in the past) so historical usage stays priceable and the
// failure stays explainable.
func entries() []catalog.Entry {
	return []catalog.Entry{
		//nolint:dupl // same entry shape as Opus 5.5, different published rates
		{
			ID:            ModelClaudeFable52,
			Model:         catalog.ModelClaudeFable52,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			// On the tool search compatibility list at
			// https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
			// (read 2026-11-12).
			Capabilities: claudeCapsWithToolSearch,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Adaptive thinking is always on, forced tool_choice returns
				// 400, and temperature, top_p and top_k must be omitted, per
				// https://platform.claude.com/docs/en/models/fable-5-2/overview
				// (read 2026-11-12). Fast mode is offered.
				SupportedParams: []string{"max_tokens", "reasoning_effort", "speed"},
			},
			Reasoning: catalog.ReasoningSupport{
				// All five levels; the API default is high, per
				// https://platform.claude.com/docs/en/build-with-claude/effort.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Replayed thinking must keep an unchanged prefix; see
				// platform.claude.com/docs/en/build-with-claude/preserved-thinking.
				ThinkingPrefixCheck: true,
			},
			Speeds: []Speed{SpeedStandard, SpeedFast},
			// Released November 9, 2026 on the model page; retirement floor
			// "Not sooner than November 9, 2027" on the model-deprecations page
			// (read 2026-11-12).
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-11-09"),
			},
			// Rates from https://platform.claude.com/docs/en/about-claude/pricing
			// (read 2026-11-12): cache hits are 0.025x base input. Fast mode is
			// $16/$80 across the full window, with the cache multipliers applied
			// on top, as the page says.
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(8.00, 40.00, 0.20).WithCacheCreation(10.00, 16.00, 0),
			).WithOverride(
				pricing.Selector{Speed: SpeedFast},
				pricing.RateCard{
					Base: pricing.NewRates(16.00, 80.00, 0.40).
						WithCacheCreation(20.00, 32.00, 0),
				},
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(8.80, 44.00, 0.22).WithCacheCreation(11.00, 17.60, 0),
			}).WithOverride(fastUSInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(17.60, 88.00, 0.44).WithCacheCreation(22.00, 35.20, 0),
			}),
		},
		{
			ID:            ModelClaudeFable51,
			Model:         catalog.ModelClaudeFable51,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Fable 5.1 keeps Fable 5's surface: thinking is always on
				// (thinking.type.enabled is rejected) and non-default sampling
				// parameters return 400. Fast mode is not offered.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Replayed thinking must keep an unchanged prefix; see
				// platform.claude.com/docs/en/build-with-claude/preserved-thinking.
				ThinkingPrefixCheck: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-09-01"),
			},
			// Same base and cache-write rates as Fable 5. Cache reads are the
			// exception to Anthropic's 0.10x multiplier: the pricing page
			// prices Fable 5.1 hits at 0.025x base input ($0.25/MTok).
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(10.00, 50.00, 0.25).WithCacheCreation(12.50, 20.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(11.00, 55.00, 0.275).WithCacheCreation(13.75, 22.00, 0),
			}),
		},
		{
			ID:            ModelClaudeFable5,
			Model:         catalog.ModelClaudeFable5,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Fable 5 rejects thinking.type.enabled — thinking budget is not
				// user-controllable — and rejects non-default sampling parameters.
				// Use adaptive thinking + effort to bias reasoning depth.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-06-09"),
			},
			// Flat across the full 1M window: Claude 4.6 and later bill long
			// context at standard rates. Cache rates derived from Anthropic's
			// multipliers (5m-write = 1.25x input, 1h-write = 2x, read = 0.10x).
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(10.00, 50.00, 1.00).WithCacheCreation(12.50, 20.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(11.00, 55.00, 1.10).WithCacheCreation(13.75, 22.00, 0),
			}),
		},
		{
			ID:            ModelClaudeOpus56,
			Model:         catalog.ModelClaudeOpus56,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			// On the tool search compatibility list at
			// https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
			// (read 2026-12-24).
			Capabilities: claudeCapsWithToolSearch,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Adaptive thinking is always on: thinking.type disabled and
				// enabled both return 400, as do non-default sampling
				// parameters and tool_choice "any" and "tool". Fast mode is
				// not offered on the Claude API: the fast-mode page lists Opus
				// 5.6 only on Claude Models on Google Cloud, per
				// https://platform.claude.com/docs/en/build-with-claude/fast-mode
				// (read 2026-12-24).
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				// All five levels; the API default is medium, per
				// https://platform.claude.com/docs/en/build-with-claude/effort.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Listed on platform.claude.com/docs/en/build-with-claude/preserved-thinking
				// (read 2026-12-24).
				ThinkingPrefixCheck: true,
			},
			// Retirement is "Not sooner than December 21, 2027", a floor.
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-12-21"),
			},
			// platform.claude.com/docs/en/about-claude/pricing (read
			// 2026-12-24): cache hits on Opus 5.6 are 0.05x base input, as on
			// Opus 5.5; writes are 1.25x (5m) and 2x (1h).
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(5.00, 8.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(4.40, 22.00, 0.22).WithCacheCreation(5.50, 8.80, 0),
			}),
		},
		{
			ID:            ModelClaudeOpus55,
			Model:         catalog.ModelClaudeOpus55,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Opus 5.5 thinking is adaptive and always on: thinking.type
				// disabled and enabled both return 400, as do non-default
				// sampling parameters. tool_choice "any" and "tool" also return
				// 400; only "auto" and "none" are accepted.
				SupportedParams: []string{"max_tokens", "reasoning_effort", "speed"},
			},
			Reasoning: catalog.ReasoningSupport{
				// All five levels; the API default is medium.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Replayed thinking must keep an unchanged prefix; see
				// platform.claude.com/docs/en/build-with-claude/preserved-thinking.
				ThinkingPrefixCheck: true,
			},
			Speeds: []Speed{SpeedStandard, SpeedFast},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-09-22"),
			},
			// platform.claude.com/docs/en/about-claude/pricing: cache hits on
			// Opus 5.5 are 0.05x base input, not the usual 0.10x; writes keep
			// 1.25x (5m) and 2x (1h). Fast mode is $8/$40 across the full
			// window, with the same cache multipliers applied on top.
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(5.00, 8.00, 0),
			).WithOverride(
				pricing.Selector{Speed: SpeedFast},
				pricing.RateCard{
					Base: pricing.NewRates(8.00, 40.00, 0.40).
						WithCacheCreation(10.00, 16.00, 0),
				},
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(4.40, 22.00, 0.22).WithCacheCreation(5.50, 8.80, 0),
			}).WithOverride(fastUSInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(8.80, 44.00, 0.44).WithCacheCreation(11.00, 17.60, 0),
			}),
		},
		{
			ID:            ModelClaudeOpus5,
			Model:         catalog.ModelClaudeOpus5,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Opus 5 rejects thinking.type.enabled — thinking budget is not
				// user-controllable. Non-default sampling parameters are also
				// rejected. Use adaptive thinking + effort to bias reasoning depth.
				SupportedParams: []string{"max_tokens", "reasoning_effort", "speed"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
			},
			Speeds: []Speed{SpeedStandard, SpeedFast},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-07-24"),
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0),
			).WithOverride(
				pricing.Selector{Speed: SpeedFast},
				pricing.RateCard{
					Base: pricing.NewRates(10.00, 50.00, 1.00).
						WithCacheCreation(12.50, 20.00, 0),
				},
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0),
			}).WithOverride(fastUSInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(11.00, 55.00, 1.10).WithCacheCreation(13.75, 22.00, 0),
			}),
		},
		{
			ID:            ModelClaudeOpus48,
			Model:         catalog.ModelClaudeOpus48,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Opus 4.8 rejects thinking.type.enabled — thinking budget is not
				// user-controllable — and returns 400 for non-default sampling
				// parameters (Claude 4.7 and later, per the model-deprecations
				// API parameter table). Use adaptive thinking + effort to bias
				// reasoning depth. Fast mode was removed on November 30, 2026:
				// speed:"fast" now returns an error, per
				// https://platform.claude.com/docs/en/release-notes/overview and
				// https://platform.claude.com/docs/en/build-with-claude/fast-mode
				// (read 2026-12-07).
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-05-28"),
			},
			// Rates from https://platform.claude.com/docs/en/about-claude/pricing
			// (read 2026-12-07); its fast mode table no longer lists Opus 4.8.
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0),
			}),
		},
		{
			ID:            ModelClaudeOpus47,
			Model:         catalog.ModelClaudeOpus47,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Opus 4.7 rejects thinking.type.enabled — thinking budget is not
				// user-controllable — and returns 400 for non-default sampling
				// parameters (Claude 4.7 and later, per the model-deprecations
				// API parameter table). Use adaptive thinking + effort to bias
				// reasoning depth. Fast mode is not offered: the fast-mode page
				// lists only Fable 5.2, Mythos 5.2, Opus 5.5 and Opus 5, and a
				// request to any other model returns an error, per
				// https://platform.claude.com/docs/en/build-with-claude/fast-mode
				// (read 2026-12-14).
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-04-16"),
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0),
			}),
		},
		{
			ID:            ModelClaudeSonnet56,
			Model:         catalog.ModelClaudeSonnet56,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			// On the tool search compatibility list at
			// https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
			// (read 2026-12-25).
			Capabilities: claudeCapsWithToolSearch,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Adaptive thinking is always on: thinking.type disabled,
				// between_tools and enabled all return 400, as do sampling
				// parameters and tool_choice "any" and "tool", per the request
				// requirements at
				// https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide
				// (read 2026-12-25). Fast mode is not offered: the fast-mode page
				// does not list Sonnet 5.6, per
				// https://platform.claude.com/docs/en/build-with-claude/fast-mode
				// (read 2026-12-25).
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				// All five levels; the API default is medium, per
				// https://platform.claude.com/docs/en/build-with-claude/effort.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Listed on platform.claude.com/docs/en/build-with-claude/preserved-thinking
				// (read 2026-12-25).
				ThinkingPrefixCheck: true,
			},
			// Retirement is "Not sooner than December 21, 2027", a floor.
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-12-21"),
			},
			// platform.claude.com/docs/en/about-claude/pricing (read
			// 2026-12-25): cache hits on Sonnet 5.6 are 0.05x base input, as on
			// Sonnet 5.5; writes are 1.25x (5m) and 2x (1h).
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(2.50, 4.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(2.75, 4.40, 0),
			}),
		},
		{
			// Standard cache hits: $0.10/MTok (0.05x input), verified 2026-10-16.
			// Current rates only; historical usage is not effective-dated.
			// https://platform.claude.com/docs/en/about-claude/pricing
			ID:            ModelClaudeSonnet55,
			Model:         catalog.ModelClaudeSonnet55,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Adaptive thinking only; sampling parameters and forced
				// tool_choice return 400. No fast mode.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Replayed thinking must keep an unchanged prefix; see
				// platform.claude.com/docs/en/build-with-claude/preserved-thinking.
				ThinkingPrefixCheck: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-09-28"),
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(2.50, 4.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(2.75, 4.40, 0),
			}),
		},
		{
			ID:            ModelClaudeSonnet5,
			Model:         catalog.ModelClaudeSonnet5,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			// Tool search per the compatibility list at
			// https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
			// (read 2026-10-26).
			Capabilities: claudeCapsWithToolSearch,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Sonnet 5 shares Opus 4.7's request surface: manual thinking budget
				// is removed (adaptive thinking + effort instead), non-default
				// sampling parameters return 400, no fast mode.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				// First Sonnet-tier model with xhigh; supports the full effort range.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-06-30"),
			},
			// $2/$10 is Sonnet 5's standard price: announced as introductory
			// through 2026-08-31, but the increase to $3/$15 scheduled for
			// 2026-09-01 was cancelled. Cache rates from Anthropic's
			// multipliers (5m-write 1.25x, 1h-write 2x, read 0.10x). Sonnet 5.5
			// instead uses 0.05x reads; its write multipliers are unchanged.
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(2.00, 10.00, 0.20).WithCacheCreation(2.50, 4.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(2.20, 11.00, 0.22).WithCacheCreation(2.75, 4.40, 0),
			}),
		},
		{
			ID:            ModelClaudeSonnet46,
			Model:         catalog.ModelClaudeSonnet46,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   1000000, // 1M context window
				MaxOutputTokens:  128000,  // 128K output tokens
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "thinking_budget"},
			},
			Reasoning: catalog.ReasoningSupport{
				// max but not xhigh, per platform.claude.com/docs/en/build-with-claude/effort.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortMax},
				Adaptive: true,
				Budget:   true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-02-17"),
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(3.00, 15.00, 0.30).WithCacheCreation(3.75, 6.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(3.30, 16.50, 0.33).WithCacheCreation(4.125, 6.60, 0),
			}),
		},
		{
			// The model-deprecations page retires claude-sonnet-4-5-20250929,
			// the snapshot this alias resolves to, on an exact date (not a
			// "not sooner than" floor). Bedrock and Vertex keep their own
			// schedules. Its recommended replacement is now claude-sonnet-5-6
			// (https://platform.claude.com/docs/en/about-claude/model-deprecations,
			// read 2026-12-28).
			ID:            ModelClaudeSonnet45,
			Model:         catalog.ModelClaudeSonnet45,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000, // 200K context window
				MaxOutputTokens:  64000,  // 64K output tokens
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "thinking_budget"},
			},
			// Thinking "Extended", effort "Not supported", per
			// https://platform.claude.com/docs/en/models/sonnet-4-5/overview
			// (read 2026-10-26).
			Reasoning: catalog.ReasoningSupport{Budget: true},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-09-29"),
				Deprecated: catalog.MustDate("2026-09-30"),
				Retires:    catalog.MustDate("2026-11-30"),
				ReplacedBy: ModelClaudeSonnet56,
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(3.00, 15.00, 0.30).WithCacheCreation(3.75, 6.00, 0),
			),
		},
		{
			ID:            ModelClaudeHaiku55,
			Model:         catalog.ModelClaudeHaiku55,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				MaxInputTokens:  1000000, // 1M context window
				MaxOutputTokens: 128000,  // 128K output tokens
				// Adaptive thinking only, on by default; a non-default
				// temperature, top_p or top_k returns 400. No fast mode.
				SupportedParams: []string{"max_tokens", "reasoning_effort"},
			},
			Reasoning: catalog.ReasoningSupport{
				// All five levels; the API default is medium.
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
				Adaptive: true,
				// Replayed thinking must keep an unchanged prefix; see
				// platform.claude.com/docs/en/build-with-claude/preserved-thinking.
				ThinkingPrefixCheck: true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-10-07"),
			},
			// platform.claude.com/docs/en/about-claude/pricing: the only Claude
			// 4.6+ model priced by prompt length. Prompts over 100,000 tokens
			// pay the higher row for every rate, cache included. Cache rates
			// keep the standard multipliers (5m 1.25x, 1h 2x, read 0.10x).
			Pricing: pricing.TieredInfo(
				pricing.NewRates(0.10, 0.50, 0.01).WithCacheCreation(0.125, 0.20, 0),
				pricing.Bracket{
					MinContextTokens: 100_001,
					Rates:            pricing.NewRates(0.50, 2.50, 0.05).WithCacheCreation(0.625, 1.00, 0),
				},
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(0.11, 0.55, 0.011).WithCacheCreation(0.1375, 0.22, 0),
				Brackets: []pricing.Bracket{{
					MinContextTokens: 100_001,
					Rates:            pricing.NewRates(0.55, 2.75, 0.055).WithCacheCreation(0.6875, 1.10, 0),
				}},
			}),
		},
		{
			ID:            ModelClaudeHaiku45,
			Model:         catalog.ModelClaudeHaiku45,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000, // 200K context window
				MaxOutputTokens:  64000,  // 64K output tokens
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "thinking_budget"},
			},
			// Thinking "Extended", effort "Not supported", per
			// https://platform.claude.com/docs/en/models/haiku-4-5/overview
			// (read 2026-10-26).
			Reasoning: catalog.ReasoningSupport{Budget: true},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2025-10-15"),
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(1.00, 5.00, 0.10).WithCacheCreation(1.25, 2.00, 0),
			),
		},
		{
			ID:            ModelClaudeOpus46,
			Model:         catalog.ModelClaudeOpus46,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   1000000, // 1M context window
				MaxOutputTokens:  128000,  // 128K output tokens
				// "Claude Opus 4.6 doesn't support fast mode": a request with the
				// fast-mode beta header runs at standard speed, per
				// https://platform.claude.com/docs/en/build-with-claude/fast-mode
				// (read 2026-12-14), so speed is not offered.
				SupportedParams: []string{"temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "thinking_budget"},
			},
			Reasoning: catalog.ReasoningSupport{
				Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortMax},
				Adaptive: true,
				Budget:   true,
			},
			Life: catalog.Lifecycle{
				Available: catalog.MustDate("2026-02-05"),
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0),
			).WithOverride(usInferenceGeo, pricing.RateCard{
				Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0),
			}),
		},
		{
			ID:            ModelClaudeOpus45,
			Model:         catalog.ModelClaudeOpus45,
			WireAPIs:      messagesWireAPIs,
			TokenCounting: messagesTokenCounting,
			Capabilities:  claudeCapsWithToolSearch,
			Modalities:    claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000, // 200K context window
				MaxOutputTokens:  64000,  // 64K output tokens
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens", "reasoning_effort", "thinking_budget"},
			},
			// Thinking "Extended" per
			// https://platform.claude.com/docs/en/models/opus-4-5/overview
			// (read 2026-10-26); effort works alongside budget_tokens.
			Reasoning: catalog.ReasoningSupport{
				Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh},
				Budget:  true,
			},
			// The model-deprecations page deprecates claude-opus-4-5-20251101,
			// the snapshot this alias resolves to, on November 23, 2026 and
			// retires it on an exact date, January 22, 2027 (read 2026-11-30).
			// Its recommended replacement is now "claude-opus-5-6 or
			// claude-opus-5-5", and the page says "Move to Claude Opus 5.6"
			// (https://platform.claude.com/docs/en/about-claude/model-deprecations,
			// read 2026-12-28).
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-11-24"),
				Deprecated: catalog.MustDate("2026-11-23"),
				Retires:    catalog.MustDate("2027-01-22"),
				ReplacedBy: ModelClaudeOpus56,
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(5.00, 25.00, 0.50).
					WithCacheCreation(6.25, 10.00, 0),
			),
		},
		{
			// Retired 2026-08-05. The entry stays: the catalog is
			// append-only so historical usage remains priceable and the
			// failure mode ("retired", not "unknown model") stays
			// explainable.
			ID:           ModelClaudeOpus41,
			Model:        catalog.ModelClaudeOpus41,
			WireAPIs:     messagesWireAPIs,
			Capabilities: claudeCaps,
			Modalities:   claudeModalities,
			Constraints: llm.ModelConstraints{
				TemperatureRange: [2]float64{0.0, 1.0},
				MaxInputTokens:   200000, // 200K context window
				MaxOutputTokens:  32000,  // 32K output tokens
				SupportedParams:  []string{"temperature", "top_p", "top_k", "max_tokens"},
			},
			Life: catalog.Lifecycle{
				Available:  catalog.MustDate("2025-08-05"),
				Deprecated: catalog.MustDate("2026-06-05"),
				Retires:    catalog.MustDate("2026-08-05"),
				ReplacedBy: ModelClaudeOpus48,
			},
			Pricing: pricing.FlatInfoFromRates(
				pricing.NewRates(15.00, 75.00, 1.50).
					WithCacheCreation(18.75, 30.00, 0),
			),
		},
	}
}
