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

package bedrock

import (
	"strings"
	"sync"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/pricing"
)

// Regions with distinct on-demand rate cards.
const (
	regionFrankfurt = "eu-central-1"
	regionMumbai    = "ap-south-1"
	regionTokyo     = "ap-northeast-1"
	regionSaoPaulo  = "sa-east-1"
	regionSydney    = "ap-southeast-2"
	regionJakarta   = "ap-southeast-3"
	regionStockholm = "eu-north-1"
	regionLondon    = "eu-west-2"
	regionIreland   = "eu-west-1"
	regionMilan     = "eu-south-1"
	regionGovWest   = "us-gov-west-1"
	regionGovEast   = "us-gov-east-1"
)

// Model ID constants for Claude models on Bedrock.
//
// Each logical Claude model is exposed as multiple Bedrock model IDs, one per
// inference profile. The catalog registers each variant as its own entry
// because AWS prices them differently:
//
//   - bare ID (when invokable) and geo profiles (us./eu./au./jp.) use the
//     "Geo and In-region Cross-region Inference" rate.
//   - global. profile uses the "Global Cross-region Inference" rate, which
//     AWS publishes ~10% cheaper than the geo rate. See
//     https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html
//     and the two side-by-side Anthropic tables on
//     https://aws.amazon.com/bedrock/pricing/.
//
// This catalog registers every published inference-profile variant and any
// bare ID that Bedrock documents as in-region invokable. For earlier 4.5+
// models, invoking the bare ID via bedrock-runtime returned ValidationException
// "Invocation of model ID … with on-demand throughput isn't supported" in
// empirical checks (2026-04); those bare consts remain building blocks for the
// prefixed variants and are not registered in supportedModels.
const (
	// ModelClaudeFable5 is the bare Bedrock ID for Claude Fable 5
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeFable5       = "anthropic.claude-fable-5"
	ModelClaudeFable5Global = "global." + ModelClaudeFable5
	ModelClaudeFable5US     = "us." + ModelClaudeFable5
	ModelClaudeFable5EU     = "eu." + ModelClaudeFable5

	// ModelClaudeFable52 is the bare Bedrock ID for Claude Fable 5.2
	// (inference-profile-only — invoke via one of the prefixed variants).
	// AWS publishes the us., eu. and global. profiles (eu. added to the card
	// by 2026-12-28):
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5-2.html
	ModelClaudeFable52       = "anthropic.claude-fable-5-2"
	ModelClaudeFable52Global = "global." + ModelClaudeFable52
	ModelClaudeFable52US     = "us." + ModelClaudeFable52
	ModelClaudeFable52EU     = "eu." + ModelClaudeFable52

	// ModelClaudeFable51 is the bare Bedrock ID for Claude Fable 5.1
	// (inference-profile-only — invoke via one of the prefixed variants).
	// AWS publishes only the us. and global. profiles:
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5-1.html
	ModelClaudeFable51       = "anthropic.claude-fable-5-1"
	ModelClaudeFable51Global = "global." + ModelClaudeFable51
	ModelClaudeFable51US     = "us." + ModelClaudeFable51

	// ModelClaudeSonnet56 is the bare building block for Claude Sonnet 5.6
	// profile IDs. bedrock-runtime publishes global, US and India profiles
	// (India is not an offered region) and gives the bare ID no In-Region
	// endpoint.
	ModelClaudeSonnet56       = "anthropic.claude-sonnet-5-6"
	ModelClaudeSonnet56Global = "global." + ModelClaudeSonnet56
	ModelClaudeSonnet56US     = "us." + ModelClaudeSonnet56

	// ModelClaudeSonnet55 is the bare Bedrock ID for Claude Sonnet 5.5
	// (inference-profile-only — invoke via one of the prefixed variants).
	// AWS publishes the global, us., eu., au. and jp. profiles (jp. added to
	// the card by 2026-12-21; its ca. profile is not an offered region):
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html
	ModelClaudeSonnet55       = "anthropic.claude-sonnet-5-5"
	ModelClaudeSonnet55Global = "global." + ModelClaudeSonnet55
	ModelClaudeSonnet55US     = "us." + ModelClaudeSonnet55
	ModelClaudeSonnet55EU     = "eu." + ModelClaudeSonnet55
	ModelClaudeSonnet55AU     = "au." + ModelClaudeSonnet55
	ModelClaudeSonnet55JP     = "jp." + ModelClaudeSonnet55

	// ModelClaudeSonnet5 is the bare Bedrock ID for Claude Sonnet 5
	// (inference-profile-only — invoke via one of the prefixed variants).
	// Only us. and global. profiles are published so far (verified by
	// invocation 2026-06: us. succeeds, global. is IAM-gated, and eu./au./jp.
	// return ValidationException "model identifier is invalid" even from their
	// home regions). Add geo profiles here once AWS publishes them.
	ModelClaudeSonnet5       = "anthropic.claude-sonnet-5"
	ModelClaudeSonnet5Global = "global." + ModelClaudeSonnet5
	ModelClaudeSonnet5US     = "us." + ModelClaudeSonnet5
	ModelClaudeSonnet5EU     = "eu." + ModelClaudeSonnet5
	ModelClaudeSonnet5AU     = "au." + ModelClaudeSonnet5

	// ModelClaudeSonnet46 is the bare Bedrock ID for Claude Sonnet 4.6
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeSonnet46       = "anthropic.claude-sonnet-4-6"
	ModelClaudeSonnet46Global = "global." + ModelClaudeSonnet46
	ModelClaudeSonnet46US     = "us." + ModelClaudeSonnet46
	ModelClaudeSonnet46EU     = "eu." + ModelClaudeSonnet46
	ModelClaudeSonnet46AU     = "au." + ModelClaudeSonnet46
	ModelClaudeSonnet46JP     = "jp." + ModelClaudeSonnet46

	// ModelClaudeSonnet45 is the bare Bedrock ID for Claude Sonnet 4.5
	//
	// Deprecated: AWS moved Claude Sonnet 4.5 to Legacy on 2026-10-08; it
	// reaches end of life on Bedrock on 2027-04-08. Use
	// [ModelClaudeSonnet56Global].
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeSonnet45       = "anthropic.claude-sonnet-4-5-20250929-v1:0"
	ModelClaudeSonnet45Global = "global." + ModelClaudeSonnet45
	ModelClaudeSonnet45US     = "us." + ModelClaudeSonnet45
	ModelClaudeSonnet45EU     = "eu." + ModelClaudeSonnet45
	ModelClaudeSonnet45AU     = "au." + ModelClaudeSonnet45
	ModelClaudeSonnet45JP     = "jp." + ModelClaudeSonnet45

	// ModelClaudeHaiku55 is the bare Bedrock ID for Claude Haiku 5.5
	// (inference-profile-only — invoke via one of the prefixed variants).
	// AWS publishes the global, us., eu., au., and jp. profiles:
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html
	ModelClaudeHaiku55       = "anthropic.claude-haiku-5-5"
	ModelClaudeHaiku55Global = "global." + ModelClaudeHaiku55
	ModelClaudeHaiku55US     = "us." + ModelClaudeHaiku55
	ModelClaudeHaiku55EU     = "eu." + ModelClaudeHaiku55
	ModelClaudeHaiku55AU     = "au." + ModelClaudeHaiku55
	ModelClaudeHaiku55JP     = "jp." + ModelClaudeHaiku55

	// ModelClaudeHaiku45 is the bare Bedrock ID for Claude Haiku 4.5
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeHaiku45       = "anthropic.claude-haiku-4-5-20251001-v1:0"
	ModelClaudeHaiku45Global = "global." + ModelClaudeHaiku45
	ModelClaudeHaiku45US     = "us." + ModelClaudeHaiku45
	ModelClaudeHaiku45EU     = "eu." + ModelClaudeHaiku45
	ModelClaudeHaiku45AU     = "au." + ModelClaudeHaiku45
	ModelClaudeHaiku45JP     = "jp." + ModelClaudeHaiku45

	// ModelClaudeOpus56 is the bare building block for Claude Opus 5.6 profile
	// IDs. bedrock-runtime publishes only global and US profiles and gives the
	// bare ID no In-Region endpoint.
	ModelClaudeOpus56       = "anthropic.claude-opus-5-6"
	ModelClaudeOpus56Global = "global." + ModelClaudeOpus56
	ModelClaudeOpus56US     = "us." + ModelClaudeOpus56

	// ModelClaudeOpus55 is the bare building block for Claude Opus 5.5 profile
	// IDs. bedrock-runtime publishes global, US, EU, AU, and JP profiles; as
	// with Opus 5, the bare ID is served only on bedrock-mantle's Anthropic
	// Messages surface, which this provider does not implement.
	ModelClaudeOpus55       = "anthropic.claude-opus-5-5"
	ModelClaudeOpus55Global = "global." + ModelClaudeOpus55
	ModelClaudeOpus55US     = "us." + ModelClaudeOpus55
	ModelClaudeOpus55EU     = "eu." + ModelClaudeOpus55
	ModelClaudeOpus55AU     = "au." + ModelClaudeOpus55
	ModelClaudeOpus55JP     = "jp." + ModelClaudeOpus55

	// ModelClaudeOpus5 is the bare building block for Claude Opus 5 profile IDs.
	// bedrock-runtime publishes only global, US, EU, and AU profiles. The bare
	// ID is invokable through bedrock-mantle's Anthropic Messages surface, but
	// this provider's mantle transport implements only the OpenAI-compatible
	// Responses surface.
	ModelClaudeOpus5       = "anthropic.claude-opus-5"
	ModelClaudeOpus5Global = "global." + ModelClaudeOpus5
	ModelClaudeOpus5US     = "us." + ModelClaudeOpus5
	ModelClaudeOpus5EU     = "eu." + ModelClaudeOpus5
	ModelClaudeOpus5AU     = "au." + ModelClaudeOpus5

	// ModelClaudeOpus48 is the bare Bedrock ID for Claude Opus 4.8
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeOpus48       = "anthropic.claude-opus-4-8"
	ModelClaudeOpus48Global = "global." + ModelClaudeOpus48
	ModelClaudeOpus48US     = "us." + ModelClaudeOpus48
	ModelClaudeOpus48EU     = "eu." + ModelClaudeOpus48
	ModelClaudeOpus48JP     = "jp." + ModelClaudeOpus48
	ModelClaudeOpus48AU     = "au." + ModelClaudeOpus48

	// ModelClaudeOpus47 is the bare Bedrock ID for Claude Opus 4.7
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeOpus47       = "anthropic.claude-opus-4-7"
	ModelClaudeOpus47Global = "global." + ModelClaudeOpus47
	ModelClaudeOpus47US     = "us." + ModelClaudeOpus47
	ModelClaudeOpus47EU     = "eu." + ModelClaudeOpus47
	ModelClaudeOpus47JP     = "jp." + ModelClaudeOpus47
	ModelClaudeOpus47AU     = "au." + ModelClaudeOpus47

	// ModelClaudeOpus46 is the bare Bedrock ID for Claude Opus 4.6
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelClaudeOpus46       = "anthropic.claude-opus-4-6-v1"
	ModelClaudeOpus46Global = "global." + ModelClaudeOpus46
	ModelClaudeOpus46US     = "us." + ModelClaudeOpus46
	ModelClaudeOpus46EU     = "eu." + ModelClaudeOpus46
	ModelClaudeOpus46AU     = "au." + ModelClaudeOpus46

	// ModelClaudeOpus45 is the bare Bedrock ID for Claude Opus 4.5
	// (inference-profile-only — invoke via one of the prefixed variants).
	//
	// Deprecated: AWS moved Claude Opus 4.5 to Legacy on 2026-11-23; it
	// reaches end of life on Bedrock on 2027-05-23. Use
	// [ModelClaudeOpus56Global].
	ModelClaudeOpus45       = "anthropic.claude-opus-4-5-20251101-v1:0"
	ModelClaudeOpus45Global = "global." + ModelClaudeOpus45
	ModelClaudeOpus45US     = "us." + ModelClaudeOpus45
	ModelClaudeOpus45EU     = "eu." + ModelClaudeOpus45
)

// Model IDs for GPT-6 Luna: bare Mantle, or runtime inference profiles.
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html
const (
	ModelGPT6Luna       = "openai.gpt-6-luna"
	ModelGPT6LunaUS     = "us." + ModelGPT6Luna
	ModelGPT6LunaGlobal = "global." + ModelGPT6Luna
)

// Model ID constants for Amazon Nova models on Bedrock.
//
// Like the Claude 4.5+ models, Nova 2 Lite is inference-profile-only: its
// regional-availability table lists In-Region = No in every region, so the bare
// "amazon.nova-2-lite-v1:0" ID is not on-demand invocable and is registered only
// as a building block for the prefixed variants. AWS publishes us./eu./jp. geo
// profiles and a global. profile (no apac./au.). See
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.html
const (
	// ModelNova2Lite is the bare Bedrock ID for Amazon Nova 2 Lite
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelNova2Lite       = "amazon.nova-2-lite-v1:0"
	ModelNova2LiteGlobal = "global." + ModelNova2Lite
	ModelNova2LiteUS     = "us." + ModelNova2Lite
	ModelNova2LiteEU     = "eu." + ModelNova2Lite
	ModelNova2LiteJP     = "jp." + ModelNova2Lite
)

// Model ID constants for Amazon Ergo-1.0 on Bedrock. The card publishes US
// geo and global profiles only; In-Region inference is not supported, so the
// bare ID is registered only as a building block for the prefixed variants.
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
const (
	// ModelErgo10 is the bare Bedrock ID for Amazon Ergo-1.0
	// (inference-profile-only — invoke via one of the prefixed variants).
	ModelErgo10       = "amazon.ergo-1.0"
	ModelErgo10Global = "global." + ModelErgo10
	ModelErgo10US     = "us." + ModelErgo10
)

// Model ID constants for Mistral AI models on Bedrock.
//
// Unlike the Claude and Nova entries — which are inference-profile-only and
// return ValidationException for the bare ID — Mistral Large 3 is an
// on-demand / in-region model invoked by its BARE ID
// "mistral.mistral-large-3-675b-instruct". It has no us./eu./global.
// cross-region inference profile: the AWS Price List publishes rates only under
// the single us-east-1 usagetype (mistral.mistral-large-3-675b-instruct-mantle-*)
// with service tiers (standard/flex/priority/batch), and invoking the
// "us.mistral..." profile returns "ValidationException: the provided model
// identifier is invalid". So we register the bare ID and NewModel resolves it
// as-is (no geo-prefix). See
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html
const (
	// ModelMistralLarge3 is the on-demand / in-region Bedrock ID for
	// Mistral Large 3 (invoked bare, with no inference-profile prefix).
	ModelMistralLarge3 = "mistral.mistral-large-3-675b-instruct"
)

// Model ID constants for Google Gemma 4 models on Bedrock.
//
// The Gemma 4 family is served ONLY on the bedrock-mantle endpoint (the
// OpenAI-compatible Responses / Chat Completions API), NOT the standard
// bedrock-runtime Converse API — so every entry sets Mantle: true and NewModel
// routes it through the SigV4-signed Responses transport in mantle.go.
//
// Like Mistral Large 3, these are invoked by their BARE ID with no us./eu./
// global. cross-region inference profile: the model cards list Geo = Not
// supported and Global = Not supported, with only In-Region availability
// (us-east-1, us-east-2, us-west-2, eu-central-1). So the bare ID is registered
// and NewModel resolves it as-is (no geo-prefix). See
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-31b.html
const (
	// ModelGemma431B is Google Gemma 4 31B — a 30.7B dense model with
	// built-in reasoning, native function calling, and text+image+video input
	// (text output), 256K context. mantle-only.
	ModelGemma431B = "google.gemma-4-31b"

	// ModelGemma426BA4B is Google Gemma 4 26B-A4B — a 25.2B-total /
	// 3.8B-active mixture-of-experts model tuned for cost/latency-sensitive
	// workloads, 256K context. mantle-only.
	ModelGemma426BA4B = "google.gemma-4-26b-a4b"

	// ModelGemma4E2B is Google Gemma 4 E2B — the smallest variant (5.1B
	// total / 2.3B effective) for low-latency interactive use, 128K context.
	// mantle-only.
	ModelGemma4E2B = "google.gemma-4-e2b"
)

// ReasoningEffort controls how much work a model spends on reasoning. On
// Claude models it is sent as the "effort" field of output_config together
// with adaptive thinking; on mantle-served models it maps to the OpenAI
// reasoning-effort parameter. It is an alias of [llm.ReasoningEffort] so
// effort values are portable across provider packages; the constants below
// declare the values Bedrock-hosted models accept. Which subset a specific
// model supports is validated against the model catalog in NewModel.
type ReasoningEffort = llm.ReasoningEffort

const (
	// ReasoningEffortNone turns reasoning off (mantle-served GPT-6 Sol).
	ReasoningEffortNone ReasoningEffort = "none"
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

// Model ID constants for OpenAI GPT-5.6 models on Bedrock.
//
// All three models are served only through the bedrock-mantle Responses API
// and use bare, in-region IDs. AWS does not publish Geo or Global inference
// IDs for them. See
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-openai.html
const (
	// ModelGPT6Astra is GPT-6 Astra's bare ID. On bedrock-runtime (Converse)
	// it is not invokable and builds the US and global profile IDs. Invoked
	// bare, it routes to bedrock-mantle's Responses API, which the model card
	// publishes in us-east-1 and us-west-2.
	ModelGPT6Astra       = "openai.gpt-6-astra"
	ModelGPT6AstraGlobal = "global." + ModelGPT6Astra
	ModelGPT6AstraUS     = "us." + ModelGPT6Astra

	// ModelGPT61Sol is GPT-6.1 Sol's bare ID, split the same way as Astra's:
	// on bedrock-runtime it only builds the US and global profile IDs, and
	// invoked bare it routes to bedrock-mantle, which serves it only in
	// us-east-1.
	ModelGPT61Sol       = "openai.gpt-6.1-sol"
	ModelGPT61SolGlobal = "global." + ModelGPT61Sol
	ModelGPT61SolUS     = "us." + ModelGPT61Sol

	// ModelGPT61Terra is GPT-6.1 Terra's bare ID, split the same way as
	// Astra's: on bedrock-runtime it only builds the US and global profile
	// IDs, and invoked bare it routes to bedrock-mantle, which serves it
	// only in us-east-1.
	ModelGPT61Terra       = "openai.gpt-6.1-terra"
	ModelGPT61TerraGlobal = "global." + ModelGPT61Terra
	ModelGPT61TerraUS     = "us." + ModelGPT61Terra

	// ModelGPT6Sol is GPT-6 Sol's bare ID, split the same way as Astra's: on
	// bedrock-runtime it only builds the US and global profile IDs, and
	// invoked bare it routes to bedrock-mantle, which serves it only in
	// us-east-1.
	ModelGPT6Sol       = "openai.gpt-6-sol"
	ModelGPT6SolGlobal = "global." + ModelGPT6Sol
	ModelGPT6SolUS     = "us." + ModelGPT6Sol

	// ModelGPT62Astra is GPT-6.2 Astra's bare ID. On bedrock-runtime it only
	// builds the US and global profile IDs; its bedrock-mantle copy has
	// profiles beside it, so the bare ID is not registered.
	ModelGPT62Astra       = "openai.gpt-6.2-astra"
	ModelGPT62AstraGlobal = "global." + ModelGPT62Astra
	ModelGPT62AstraUS     = "us." + ModelGPT62Astra

	// ModelGPT62Sol is GPT-6.2 Sol's bare ID, split the same way as GPT-6.2
	// Astra's.
	ModelGPT62Sol       = "openai.gpt-6.2-sol"
	ModelGPT62SolGlobal = "global." + ModelGPT62Sol
	ModelGPT62SolUS     = "us." + ModelGPT62Sol

	// ModelGPT63Astra is GPT-6.3 Astra's bare ID, split the same way as
	// GPT-6.2 Astra's.
	ModelGPT63Astra       = "openai.gpt-6.3-astra"
	ModelGPT63AstraGlobal = "global." + ModelGPT63Astra
	ModelGPT63AstraUS     = "us." + ModelGPT63Astra

	// ModelGPT55 is GPT-5.5's bare ID. On bedrock-runtime it only builds the
	// US and global profile IDs; the bare ID is not registered.
	ModelGPT55       = "openai.gpt-5.5"
	ModelGPT55Global = "global." + ModelGPT55
	ModelGPT55US     = "us." + ModelGPT55

	// ModelGPT54 is GPT-5.4's bare ID, split the same way as GPT-5.5's.
	ModelGPT54       = "openai.gpt-5.4"
	ModelGPT54Global = "global." + ModelGPT54
	ModelGPT54US     = "us." + ModelGPT54

	// ModelGPT56Sol is OpenAI's flagship GPT-5.6 reasoning model.
	ModelGPT56Sol = "openai.gpt-5.6-sol"

	// ModelGPT56Terra balances reasoning capability and cost.
	ModelGPT56Terra = "openai.gpt-5.6-terra"

	// ModelGPT56Luna is optimized for fast, cost-efficient inference.
	ModelGPT56Luna = "openai.gpt-5.6-luna"
)

// ModelMetadataRequiresProviderDataSharing is set to "true" on discovery
// metadata for Bedrock models that require provider data sharing.
const ModelMetadataRequiresProviderDataSharing = "requires_provider_data_sharing"

// ModelMetadataInferenceGeo is set on inference-profile offerings to the
// geography the profile pins inference to: "us", "eu", "jp", "au", or
// "global" (routes to any commercial region, no residency boundary).
// Bare on-demand IDs carry no value: they run in the calling region.
//
// The key is deliberately provider-agnostic vocabulary (it matches
// Anthropic's inference_geo request parameter) so a future provider whose
// offerings also encode a geography can reuse it, but where geography is
// not part of an offering's identity (Vertex endpoints, OpenAI project
// residency) it stays out of the catalog.
const ModelMetadataInferenceGeo = "inference_geo"

// ModelMetadataStructuredOutputStreaming is "false" when the offering supports
// JSON-schema output only without streaming. An absent value is unspecified;
// Streaming and StructuredOutput capabilities independently describe support.
const ModelMetadataStructuredOutputStreaming = "structured_output_streaming"

// InferenceProfileRegion maps an AWS region to the Bedrock cross-region
// inference profile geographic prefix.
//
// AWS uses these prefixes:
//   - "us"   for US regions        (us-east-1, us-west-2, …)
//   - "eu"   for European regions  (eu-west-1, eu-central-1, …)
//   - "apac" for Asia Pacific      (ap-southeast-1, ap-northeast-1, …)
//
// See https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference-support.html
func InferenceProfileRegion(region string) string {
	idx := strings.IndexByte(region, '-')
	if idx <= 0 {
		return "us"
	}

	prefix := region[:idx]
	if prefix == "ap" {
		return "apac"
	}

	return prefix
}

// geoProfilePrefixes are the Bedrock cross-region and global inference-profile
// prefixes that can lead a model ID — e.g. the "us" in
// "us.anthropic.claude-sonnet-4-6" or the "global" in
// "global.anthropic.claude-opus-4-6-v1".
var geoProfilePrefixes = map[string]bool{
	"us":     true,
	"eu":     true,
	"apac":   true,
	"jp":     true,
	"au":     true,
	"global": true,
}

// profileRegionResolvers opts model families into exact, model-specific geo
// routing; profileRegionResolverRegions exposes each resolver's complete
// source-region domain so catalog invariants can verify every returned
// profile is registered. Both are single-sourced from the family
// declarations (family.ProfileRegions).
var profileRegionResolvers, profileRegionResolverRegions = buildProfileRegionResolvers(bedrockFamilies)

// mantleRegions maps each bare mantle ID whose family declares
// MantleRegions to the bedrock-mantle regions its model card publishes.
// It is advisory: calls from other regions still go to AWS, and a
// model-not-found error from one carries the published list as a hint.
var mantleRegions = buildMantleRegions(bedrockFamilies)

// hasRegionPrefix reports whether a model ID already begins with a Bedrock
// region/global inference-profile prefix (e.g. "us.anthropic.claude-sonnet-4-6"
// or "global.anthropic.claude-opus-4-6-v1").
//
// It matches the leading dot-separated segment against the known geo-profile
// prefixes rather than counting dots. Dot-counting misclassifies
// vendor-namespaced IDs whose model component itself contains a dot — notably
// "openai.gpt-5.5" (the "5.5" version) — as region-prefixed. That mistake both
// blocks such models from every region in IsModelAllowedFromRegion (no geo
// matches the "openai" pseudo-prefix) and mis-prepends a profile in NewModel.
func hasRegionPrefix(modelID string) bool {
	prefix, _, ok := strings.Cut(modelID, ".")
	if !ok {
		return false
	}

	return geoProfilePrefixes[prefix]
}

func profileRegionResolverFor(modelID string) (func(string) (string, bool), bool) {
	prefix, family, ok := strings.Cut(modelID, ".")
	if ok && geoProfilePrefixes[prefix] {
		modelID = family
	}

	resolver, ok := profileRegionResolvers[modelID]

	return resolver, ok
}

// lookupModel finds an offering by exact model ID. Each inference profile
// variant is registered as its own entry (with its own pricing), so
// callers must pass the full prefixed ID to get the correct rate card.
func lookupModel(modelName string) (catalog.Offering, bool) {
	return Catalog().Lookup(modelName)
}

// Reasoning-control shapes shared by Claude generations on Bedrock. Like
// the capability/constraint shapes below, these are fixed per model
// generation and identical across inference-profile variants. Claude 4.6
// supports both adaptive thinking and deprecated manual budgets; newer
// frontier models are adaptive-only:
// https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking
var (
	frontierClaudeThinking = catalog.ReasoningSupport{
		Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
		Adaptive: true,
	}

	// preservedClaudeThinking is frontierClaudeThinking plus the prefix check:
	// the Fable 5.2, Fable 5.1, Opus 5.6, Opus 5.5, Sonnet 5.6, Sonnet 5.5 and
	// Haiku 5.5 model cards list "Preserved thinking" under Model Details
	// (thinking blocks are bound
	// to the conversation prefix; a changed prefix returns 400), read
	// 2026-11-16, e.g.
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5-2.html
	preservedClaudeThinking = func() catalog.ReasoningSupport {
		r := frontierClaudeThinking
		r.ThinkingPrefixCheck = true

		return r
	}()

	claudeOpus46Thinking = catalog.ReasoningSupport{
		Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortMax},
		Adaptive: true,
		Budget:   true,
	}

	// Sonnet 4.6 takes max but not xhigh, per
	// platform.claude.com/docs/en/build-with-claude/effort.
	claudeSonnet46Thinking = catalog.ReasoningSupport{
		Efforts:  []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortMax},
		Adaptive: true,
		Budget:   true,
	}

	claude45Thinking = catalog.ReasoningSupport{Budget: true}
)

// Capability and constraint shapes shared by Claude variants on Bedrock.
// These are genuinely fixed per model generation (a Sonnet 4.5 has the same
// context window in us-east-1 as in eu-west-1), so reusing them across
// variants is safe and avoids duplicating well-known invariants.
//
// Pricing intentionally is NOT shared across models even when two generations
// happen to publish the same numbers today — Anthropic's intermediate
// releases (e.g. Opus 4.1 vs 4.5) have priced differently in the past, so
// each model's rates are spelled out next to its catalog entry.
var (
	// JSONMode is false throughout this file for Converse-path models:
	// outputConfig.textFormat accepts only a JSON schema, so there is no
	// schemaless JSON mode to advertise. Every Claude family takes structured
	// output: Opus 4.7+, Sonnet 5+, Haiku 5.5 and Fable once had Converse
	// reject it, but each of their model cards now lists Structured outputs
	// as supported on bedrock-runtime (read 2026-11-02), e.g.
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html
	claudeStandardCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         false,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	// claudeModalities is shared by every Claude family on Bedrock: text,
	// image and PDF document input, text output.
	claudeModalities = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityDocument},
		Output: []catalog.Modality{catalog.ModalityText},
	}

	claudeContext1MConstraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 1.0},
		MaxInputTokens:   1000000,
		MaxOutputTokens:  128000,
		SupportedParams:  []string{"temperature", "top_p", "max_tokens", "stop"},
	}

	// claudeSonnet46Constraints caps output at the 64K the Bedrock model
	// card publishes for Sonnet 4.6, half of the first-party API's 128K:
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-6.html
	claudeSonnet46Constraints = func() llm.ModelConstraints {
		c := claudeContext1MConstraints
		c.MaxOutputTokens = 64000

		return c
	}()

	// claudeNoSampling1MConstraints covers Claude 4.7 and later, which return
	// 400 for non-default temperature/top_p/top_k (Anthropic's
	// model-deprecations API parameter table).
	claudeNoSampling1MConstraints = llm.ModelConstraints{
		MaxInputTokens:  1000000,
		MaxOutputTokens: 128000,
		SupportedParams: []string{"max_tokens", "stop"},
	}

	claudeContext200kConstraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 1.0},
		MaxInputTokens:   200000,
		MaxOutputTokens:  64000,
		SupportedParams:  []string{"temperature", "top_p", "max_tokens", "stop"},
	}

	// Capability/constraint shapes for Amazon Nova 2 Lite: multimodal
	// text + image + video + document input, text output, and extended
	// thinking. The model card lists Structured outputs under "Not
	// Supported" for the bedrock-runtime endpoint
	// (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.md,
	// read 2026-11-05).
	//
	// top_k is omitted from SupportedParams because the Converse request
	// mapper only emits temperature/top_p/max_tokens/stop.
	nova2LiteCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         false,
		StructuredOutput: false,
		Vision:           true,
		Audio:            false,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	nova2LiteModalities = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityVideo, catalog.ModalityDocument},
		Output: []catalog.Modality{catalog.ModalityText},
	}

	nova2LiteConstraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 1.0},
		MaxInputTokens:   1000000,
		MaxOutputTokens:  64000,
		SupportedParams:  []string{"temperature", "top_p", "max_tokens", "stop"},
	}

	// Capability/constraint shapes for Mistral Large 3. Image input per the
	// Bedrock model card (model-card-mistral-ai-mistral-large-3). Reasoning is false — it is not a reasoning model
	// (Magistral is Mistral's reasoning line), and the only reasoning lever in
	// this SDK (WithThinking) emits an Anthropic-shaped thinking document that
	// non-Anthropic Bedrock models reject.
	//
	// Context window 256K and max output 32K per the Bedrock model card.
	// top_k is omitted from SupportedParams because the Converse
	// request mapper only emits temperature/top_p/max_tokens/stop.
	mistralLarge3Caps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         false,
		StructuredOutput: true,
		Vision:           true,
		Audio:            false,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        false,
	}

	mistralLarge3Modalities = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage},
		Output: []catalog.Modality{catalog.ModalityText},
	}

	mistralLarge3Constraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 1.0},
		MaxInputTokens:   256000,
		MaxOutputTokens:  32000,
		SupportedParams:  []string{"temperature", "top_p", "max_tokens", "stop"},
	}

	// Capability/constraint shapes for the Google Gemma 4 family on the
	// bedrock-mantle endpoint. All variants share the same capability surface:
	// streaming, native function calling (Tools), built-in Reasoning, image
	// and video input, and text output.
	//
	// The context windows differ by variant (256K for 31B / 26B-A4B, 128K for
	// E2B), so each gets its own constraints var. AWS publishes no separate
	// max-output cap for Gemma on Bedrock — output is bounded only by the
	// context window (other hosts report the full context as the output
	// ceiling) — so MaxOutputTokens mirrors MaxInputTokens rather than a guessed
	// smaller cap that would make WithMaxTokens spuriously reject large but
	// valid requests. TemperatureRange is the OpenAI API's 0..2 (the mantle
	// Responses endpoint honors OpenAI sampling semantics). SupportedParams
	// lists only temperature and max_tokens: those are the only sampling
	// controls the request mapper serializes, so advertising top_p / stop /
	// penalties would let callers set knobs that silently do nothing.
	gemma4Caps = llm.ModelCapabilities{
		Streaming:     true,
		Tools:         true,
		Vision:        true,
		Audio:         false,
		MultiTurn:     true,
		SystemPrompts: true,
		Reasoning:     true,
	}

	gemma4Modalities = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityVideo},
		Output: []catalog.Modality{catalog.ModalityText},
	}

	// Gemma 4 E2B also takes audio input: its card lists Audio as a
	// supported input modality (Speech is not), unlike the 31B and
	// 26B A4B cards (model-card-google-gemma-4-e2b.md, read 2026-11-04).
	gemma4E2BModalities = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage, catalog.ModalityVideo, catalog.ModalityAudio},
		Output: []catalog.Modality{catalog.ModalityText},
	}

	gemma4Context256kConstraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 2.0},
		MaxInputTokens:   256000,
		MaxOutputTokens:  256000,
		SupportedParams:  []string{"temperature", "max_tokens"},
	}

	gemma4Context128kConstraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 2.0},
		MaxInputTokens:   128000,
		MaxOutputTokens:  128000,
		SupportedParams:  []string{"temperature", "max_tokens"},
	}

	// GPT-5.6 is available through the same bedrock-mantle Responses transport
	// as Gemma 4. The Bedrock model cards list a 1M context window; input is
	// capped at the model's documented 922K maximum input, which reserves
	// 128K of the window for output. 272K is only the long-context pricing
	// boundary. SupportedParams contains only options the mantle adapter serializes.
	gpt56Caps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         true,
		StructuredOutput: true,
		Vision:           true,
		Audio:            false,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	gpt56Modalities = catalog.Modalities{
		Input:  []catalog.Modality{catalog.ModalityText, catalog.ModalityImage},
		Output: []catalog.Modality{catalog.ModalityText},
	}

	// GPT-6 Astra on bedrock-runtime Converse. The model card lists JSON
	// Schema structured outputs as supported on bedrock-runtime
	// (non-streaming; Converse also needs
	// additionalModelRequestFields.text.format.strict), and Converse honors
	// outputConfig.textFormat json_schema (probed 2026-09-22). Converse
	// rejects temperature, topP, and stopSequences for Astra ("This model
	// doesn't support the ... field", probed 2026-09-22), so only max_tokens
	// is advertised. Reasoning effort is accepted as additionalModelRequestFields
	// {"reasoning":{"effort":...}}, but the Converse mapper sends the
	// Anthropic shape, so no effort control is offered yet.
	gpt6AstraCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	gpt6AstraConstraints = llm.ModelConstraints{
		// 1,050,000 window per the card; input capped at the model's
		// documented 922K maximum input, reserving 128K for output.
		MaxInputTokens:  922000,
		MaxOutputTokens: 128000,
		SupportedParams: []string{"max_tokens"},
	}

	// GPT-6 Astra on bedrock-mantle (Responses API, us-east-1 and
	// us-west-2), shared by the GPT-6 Sol and GPT-6.1 Sol mantle families.
	// Probed 2026-09-22: json_schema output works and temperature is
	// rejected. Efforts differ per model, so each family declares its own
	// Reasoning.
	gpt6AstraMantleCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		JSONMode:         true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	gpt6AstraMantleConstraints = llm.ModelConstraints{
		MaxInputTokens:  922000,
		MaxOutputTokens: 128000,
		SupportedParams: []string{"max_tokens", "reasoning_effort"},
	}

	// GPT-6.1 Terra on bedrock-mantle. Unlike the other GPT-6 cards, Terra's
	// lists structured outputs only on bedrock-runtime, but a Responses API
	// call on 2026-11-01 (us-east-1, streaming and not) returned JSON that
	// matched its schema, so the mantle copy advertises structured output.
	// JSON mode is untested.
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html
	gpt61TerraMantleCaps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		StructuredOutput: true,
		Vision:           true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	// GPT-6 Astra's Ultrafast tier (service_tier "ultrafast"), six times
	// Standard per the model card, with its own long-context card above
	// 272K input tokens. gpt6AstraUltrafast is the US CRIS and in-region
	// (mantle us-east-1) card; gpt6AstraUltrafastGlobal is Global CRIS.
	gpt6AstraUltrafast = []pricing.Override{{
		Match: pricing.Selector{ServiceTier: llm.ServiceTierUltrafast},
		RateCard: pricing.RateCard{
			Base: pricing.NewRates(66.00, 330.00, 6.60).WithCacheCreation(0, 0, 82.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(132.00, 495.00, 13.20).WithCacheCreation(0, 0, 165.00),
			}},
		},
	}}
	gpt6AstraUltrafastGlobal = []pricing.Override{{
		Match: pricing.Selector{ServiceTier: llm.ServiceTierUltrafast},
		RateCard: pricing.RateCard{
			Base: pricing.NewRates(60.00, 300.00, 6.00).WithCacheCreation(0, 0, 75.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(120.00, 450.00, 12.00).WithCacheCreation(0, 0, 150.00),
			}},
		},
	}}

	// GPT-6.1 Sol Ultrafast: six times Standard, including 30-minute cache writes
	// (represented in the unknown-TTL bucket). Verified 2026-10-15:
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-sol.html
	gpt61SolUltrafast = []pricing.Override{{
		Match: pricing.Selector{ServiceTier: llm.ServiceTierUltrafast},
		RateCard: pricing.RateCard{
			Base: pricing.NewRates(13.20, 66.00, 0.66).WithCacheCreation(0, 0, 16.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(26.40, 99.00, 1.32).WithCacheCreation(0, 0, 33.00),
			}},
		},
	}}
	gpt61SolUltrafastGlobal = []pricing.Override{{
		Match: pricing.Selector{ServiceTier: llm.ServiceTierUltrafast},
		RateCard: pricing.RateCard{
			Base: pricing.NewRates(12.00, 60.00, 0.60).WithCacheCreation(0, 0, 15.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(24.00, 90.00, 1.20).WithCacheCreation(0, 0, 30.00),
			}},
		},
	}}

	// GPT-6.2 Astra Ultrafast: the card's promotional 3x Standard rate
	// through 2027-02-28, moving to 6x on 2027-03-01. 30-minute cache
	// writes sit in the unknown-TTL bucket. Rates from
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-astra.html
	// (read 2026-11-18; the price list has no GPT-6.2 rows yet).
	gpt62AstraUltrafast = []pricing.Override{{
		Match: pricing.Selector{ServiceTier: llm.ServiceTierUltrafast},
		RateCard: pricing.RateCard{
			Base: pricing.NewRates(26.40, 132.00, 1.32).WithCacheCreation(0, 0, 33.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(52.80, 198.00, 2.64).WithCacheCreation(0, 0, 66.00),
			}},
		},
	}}
	gpt62AstraUltrafastGlobal = []pricing.Override{{
		Match: pricing.Selector{ServiceTier: llm.ServiceTierUltrafast},
		RateCard: pricing.RateCard{
			Base: pricing.NewRates(24.00, 120.00, 1.20).WithCacheCreation(0, 0, 30.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(48.00, 180.00, 2.40).WithCacheCreation(0, 0, 60.00),
			}},
		},
	}}

	// GPT-5.6 Terra and Luna on bedrock-mantle in AWS GovCloud (US-East and
	// US-West): the cards' "In-Region (bedrock-mantle)" GovCloud rates, short
	// and long context, with 30-minute cache writes in the unknown-TTL bucket.
	// The price list has no GovCloud rows for them, so the rates come from
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-terra.html and
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-luna.html
	// (read 2026-12-28). Mantle responses carry the client's region, so the
	// overrides match calls served there.
	gpt56GovCloud = func(short, long pricing.Rates) []pricing.Override {
		card := pricing.RateCard{
			Base:     short,
			Brackets: []pricing.Bracket{{MinContextTokens: 272_001, Rates: long}},
		}

		return []pricing.Override{
			{Match: pricing.Selector{Region: regionGovWest}, RateCard: card},
			{Match: pricing.Selector{Region: regionGovEast}, RateCard: card},
		}
	}

	// Amazon Ergo-1.0 on bedrock-runtime: text in, text out, with response
	// streaming, client-side tool use, structured outputs, system prompts
	// and summarized reasoning listed as supported, and Count tokens as not
	// supported. Context window 1M with no separate input cap; max output
	// 131,072. The card names no sampling parameters, so only max_tokens is
	// advertised (unprobed).
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.md (read 2026-12-07)
	ergo10Caps = llm.ModelCapabilities{
		Streaming:        true,
		Tools:            true,
		StructuredOutput: true,
		MultiTurn:        true,
		SystemPrompts:    true,
		Reasoning:        true,
	}

	ergo10Constraints = llm.ModelConstraints{
		MaxInputTokens:  1000000,
		MaxOutputTokens: 131072,
		SupportedParams: []string{"max_tokens"},
	}

	gpt56Constraints = llm.ModelConstraints{
		TemperatureRange: [2]float64{0.0, 2.0},
		MaxInputTokens:   922000,
		MaxOutputTokens:  128000,
		SupportedParams:  []string{"temperature", "max_tokens"},
	}
)

// converseReasoningNoControls is for non-Anthropic models on Converse whose
// reasoning is always on: the Converse mapper's thinking fields are
// Anthropic-shaped, and AWS documents no Converse effort control for them.
var converseReasoningNoControls = catalog.ReasoningSupport{}

// gpt56Reasoning: the Bedrock-hosted GPT-5.6 models expose reasoning but
// no effort control through the mantle adapter today.
var gpt56Reasoning = catalog.ReasoningSupport{}

// ProviderName is the catalog key Provider.Name() returns; see pricing.ProviderKey.
const ProviderName = "aws.bedrock"

var catalogOnce = sync.OnceValue(func() *catalog.Catalog {
	entries, _ := expandFamilies(bedrockFamilies)
	return catalog.MustNew(ProviderName, entries)
})

// noCachePointModelIDs is every invokable bare ID and profile ID of a
// NoCachePoints family, built from the family declarations. A
// non-invokable bare ID is skipped so the flag does not leak onto a mantle
// family that shares it.
var noCachePointModelIDs = func() map[string]bool {
	ids := make(map[string]bool)

	for _, f := range bedrockFamilies {
		if !f.NoCachePoints {
			continue
		}

		if f.BareInvokable {
			ids[f.BareID] = true
		}

		for _, p := range f.Profiles {
			ids[p+"."+f.BareID] = true
		}
	}

	return ids
}()

// mantleModelIDs is the set of bare model IDs served exclusively on the
// bedrock-mantle endpoint, built from the family declarations.
var mantleModelIDs = func() map[string]bool {
	_, mantle := expandFamilies(bedrockFamilies)
	return mantle
}()

// Catalog returns the validated Bedrock model catalog: every inference-
// profile variant with its capabilities, constraints, reasoning controls,
// pricing, and lifecycle. The catalog is immutable and shared; all reads
// return deep copies.
func Catalog() *catalog.Catalog {
	return catalogOnce()
}

var (
	// InvokeModel's versioned Messages body is not the native endpoint;
	// older cards list only Invoke/Converse: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-6.html
	claudeInvokeWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockInvokeModel},
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
	}
	claudeMessagesWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockInvokeModel},
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockRuntime},
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
	}
	// Each Claude model card's "Bedrock Features" tables say whether Count
	// tokens works on bedrock-runtime, bedrock-mantle or both, for example
	// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5.html
	// Mantle counts with Anthropic's count_tokens at
	// /anthropic/v1/messages/count_tokens and takes the base model ID:
	// https://docs.aws.amazon.com/bedrock/latest/userguide/count-tokens.html#count-tokens-mantle
	claudeMantleTokenCounting = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockMantle},
	}
	// Runtime CountTokens takes either an InvokeModel body or a Converse
	// input: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_CountTokens.html
	claudeRuntimeTokenCounting = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockInvokeModel},
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
	}
	claudeRuntimeAndMantleTokenCounting = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockInvokeModel},
		{Protocol: catalog.WireProtocolAnthropicMessages, Transport: catalog.WireTransportBedrockMantle},
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
	}
	converseWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
	}
	// Nova and Mistral also support vendor-specific InvokeModel bodies,
	// which are not protocols represented here. Mistral's card lists Chat
	// Completions on both endpoints: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-mistral-ai-mistral-large-3.html
	mistralLarge3WireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
		{Protocol: catalog.WireProtocolOpenAIChatCompletions, Transport: catalog.WireTransportBedrockRuntime},
		{Protocol: catalog.WireProtocolOpenAIChatCompletions, Transport: catalog.WireTransportBedrockMantle},
	}
	openAIRuntimeWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolBedrockConverse, Transport: catalog.WireTransportBedrockRuntime},
		{Protocol: catalog.WireProtocolOpenAIChatCompletions, Transport: catalog.WireTransportBedrockRuntime},
		{Protocol: catalog.WireProtocolOpenAIResponses, Transport: catalog.WireTransportBedrockRuntime},
	}
	// Gemma is Mantle-only: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-31b.html
	// OpenAI runtime bindings require distinct profile IDs, as on Astra's card.
	openAIMantleWireAPIs = []catalog.WireAPI{
		{Protocol: catalog.WireProtocolOpenAIChatCompletions, Transport: catalog.WireTransportBedrockMantle},
		{Protocol: catalog.WireProtocolOpenAIResponses, Transport: catalog.WireTransportBedrockMantle},
	}
)

// bedrockFamilies is the per-family Bedrock catalog. Each family expands
// to one entry per published inference profile; every rate is authored in
// place, never derived.
//
// Pricing rule (per AWS https://aws.amazon.com/bedrock/pricing/, 2026-08):
//   - bare ID (when invokable) and geo profiles (us./eu./au./jp.) use the
//     "Geo and In-region Cross-region Inference" rate.
//   - global. profiles use the "Global Cross-region Inference" rate, which
//     is exactly 10% cheaper than the geo rate for the same model. That
//     relationship is pinned by TestGeoGlobalRatio as a tripwire.
//
// Lifecycle: Bedrock sets its own availability and retirement schedules
// (surfaced by ListFoundationModels' modelLifecycle). Life is set only where
// AWS announced a Legacy or EOL date; per-profile availability dates are not
// published, so Available stays unset rather than inventing dates.
var bedrockFamilies = []family{
	{
		// Claude Fable 5.2 — inference-profile-only on bedrock-runtime, no bare
		// entry: the card gives no In-Region endpoint and no bedrock-mantle
		// endpoint, publishes US geo and global profiles, and marks Count
		// tokens as not supported (read 2026-11-12). The card adds an EU geo
		// profile (read 2026-12-28):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5-2.html
		// Rates from the AWS price list (read 2026-11-12); cache reads are
		// 0.025x base input, as on Anthropic's first-party price:
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json
		// The EU profile's Frankfurt geo rates equal the US ones (read
		// 2026-12-28):
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/eu-central-1/index.json
		BareID:         ModelClaudeFable52,
		WireAPIs:       claudeMessagesWireAPIs,
		Model:          catalog.ModelClaudeFable52,
		DisplayName:    "Claude Fable 5.2",
		Profiles:       []string{"global", "us", "eu"},
		DataSharing:    true,
		Capabilities:   claudeStandardCaps,
		Modalities:     claudeModalities,
		Constraints:    claudeNoSampling1MConstraints,
		Reasoning:      preservedClaudeThinking,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(8.00, 40.00, 0.20).WithCacheCreation(10.00, 16.00, 0)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(8.80, 44.00, 0.22).WithCacheCreation(11.00, 17.60, 0)},
		ProfileRegions: claudeFable52ProfileRegions,
	},
	{
		// Claude Fable 5.1 — inference-profile-only, no bare entry. The
		// model card publishes a US geo profile and global; EU/JP/AU
		// regions are global-only, so the family opts into exact routing.
		// Cache reads are 0.025x base input (matching Anthropic's
		// first-party rate), not the 0.10x the other Claude families use.
		BareID:         ModelClaudeFable51,
		WireAPIs:       claudeMessagesWireAPIs,
		TokenCounting:  claudeMantleTokenCounting,
		Model:          catalog.ModelClaudeFable51,
		DisplayName:    "Claude Fable 5.1",
		Profiles:       []string{"global", "us"},
		DataSharing:    true,
		Capabilities:   claudeStandardCaps,
		Modalities:     claudeModalities,
		Constraints:    claudeNoSampling1MConstraints,
		Reasoning:      preservedClaudeThinking,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(10.00, 50.00, 0.25).WithCacheCreation(12.50, 20.00, 0)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(11.00, 55.00, 0.275).WithCacheCreation(13.75, 22.00, 0)},
		ProfileRegions: claudeFable51ProfileRegions,
	},
	{
		// Claude Fable 5 — inference-profile-only, no bare entry. The legacy
		// EU entry is retained for compatibility; its wire support is unknown.
		BareID:   ModelClaudeFable5,
		WireAPIs: claudeMessagesWireAPIs,
		// The current card publishes no EU profile; its wire support is unknown:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5.html
		WireAPIsByID:  map[string][]catalog.WireAPI{ModelClaudeFable5EU: nil},
		TokenCounting: claudeMantleTokenCounting,
		// The same card is silent on EU token counting, so it stays unknown.
		TokenCountingByID: map[string][]catalog.WireAPI{ModelClaudeFable5EU: nil},
		Model:             catalog.ModelClaudeFable5,
		DisplayName:       "Claude Fable 5",
		Profiles:          []string{"global", "us", "eu"},
		DataSharing:       true,
		Capabilities:      claudeStandardCaps,
		Modalities:        claudeModalities,
		Constraints:       claudeNoSampling1MConstraints,
		Reasoning:         frontierClaudeThinking,
		GlobalRates:       &pricing.RateCard{Base: pricing.NewRates(10.00, 50.00, 1.00).WithCacheCreation(12.50, 20.00, 0)},
		Rates:             pricing.RateCard{Base: pricing.NewRates(11.00, 55.00, 1.10).WithCacheCreation(13.75, 22.00, 0)},
	},
	{
		// Claude Opus 5.6 — inference-profile-only on bedrock-runtime, no bare
		// entry: the card gives no In-Region endpoint and no bedrock-mantle
		// endpoint, publishes US geo and global profiles, marks Count tokens
		// as not supported, and requires the aws_review data retention mode
		// (read 2026-12-24):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5-6.html
		// Rates from the AWS price list (read 2026-12-24); cache reads are
		// 0.05x base input, as on Anthropic's first-party price. Fast mode is
		// not offered on Bedrock:
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json
		BareID:         ModelClaudeOpus56,
		WireAPIs:       claudeMessagesWireAPIs,
		Model:          catalog.ModelClaudeOpus56,
		DisplayName:    "Claude Opus 5.6",
		Profiles:       []string{"global", "us"},
		DataSharing:    true,
		Capabilities:   claudeStandardCaps,
		Modalities:     claudeModalities,
		Constraints:    claudeNoSampling1MConstraints,
		Reasoning:      preservedClaudeThinking,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(5.00, 8.00, 0)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(4.40, 22.00, 0.22).WithCacheCreation(5.50, 8.80, 0)},
		ProfileRegions: claudeOpus56ProfileRegions,
	},
	{
		// Claude Opus 5.5 — inference-profile-only on bedrock-runtime. AWS
		// publishes global, US, EU, AU, and JP profiles:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5-5.html
		// Rates from the AWS pricing page (2026-09-22): cache reads are 0.05x
		// input, matching Anthropic's Opus 5.5 multiplier. Fast mode is not
		// offered on Bedrock.
		BareID:         ModelClaudeOpus55,
		WireAPIs:       claudeMessagesWireAPIs,
		TokenCounting:  claudeMantleTokenCounting,
		Model:          catalog.ModelClaudeOpus55,
		DisplayName:    "Claude Opus 5.5",
		Profiles:       []string{"global", "us", "eu", "au", "jp"},
		Capabilities:   claudeStandardCaps,
		Modalities:     claudeModalities,
		Constraints:    claudeNoSampling1MConstraints,
		Reasoning:      preservedClaudeThinking,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(4.00, 20.00, 0.20).WithCacheCreation(5.00, 8.00, 0)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(4.40, 22.00, 0.22).WithCacheCreation(5.50, 8.80, 0)},
		ProfileRegions: claudeOpus55ProfileRegions,
	},
	{
		// Claude Opus 5 — inference-profile-only on bedrock-runtime. AWS
		// publishes global, US, EU, and AU profiles:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5.html
		BareID:        ModelClaudeOpus5,
		WireAPIs:      claudeMessagesWireAPIs,
		TokenCounting: claudeMantleTokenCounting,
		Model:         catalog.ModelClaudeOpus5,
		DisplayName:   "Claude Opus 5",
		Profiles:      []string{"global", "us", "eu", "au"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeNoSampling1MConstraints,
		Reasoning:     frontierClaudeThinking,
		GlobalRates:   &pricing.RateCard{Base: pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0)},
		Rates:         pricing.RateCard{Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0)},
		// Opus 5 opts into exact geo routing (AU is Sydney/Melbourne only).
		ProfileRegions: claudeOpus5ProfileRegions,
	},
	{
		// Claude Opus 4.8 — inference-profile-only. Geo profiles cover us,
		// eu, jp and au; the card's us-gov profile is not an offered region
		// (read 2026-10-26):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-4-8.html
		BareID:        ModelClaudeOpus48,
		WireAPIs:      claudeMessagesWireAPIs,
		TokenCounting: claudeMantleTokenCounting,
		Model:         catalog.ModelClaudeOpus48,
		DisplayName:   "Claude Opus 4.8",
		Profiles:      []string{"global", "us", "eu", "jp", "au"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeNoSampling1MConstraints,
		Reasoning:     frontierClaudeThinking,
		GlobalRates:   &pricing.RateCard{Base: pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0)},
		Rates:         pricing.RateCard{Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0)},
	},
	{
		// Claude Opus 4.7 — inference-profile-only. Geo profiles cover us,
		// eu, jp and au (read 2026-10-26):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-4-7.html
		BareID:        ModelClaudeOpus47,
		WireAPIs:      claudeMessagesWireAPIs,
		TokenCounting: claudeMantleTokenCounting,
		Model:         catalog.ModelClaudeOpus47,
		DisplayName:   "Claude Opus 4.7",
		Profiles:      []string{"global", "us", "eu", "jp", "au"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeNoSampling1MConstraints,
		Reasoning:     frontierClaudeThinking,
		GlobalRates:   &pricing.RateCard{Base: pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0)},
		Rates:         pricing.RateCard{Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0)},
	},
	{
		// Claude Opus 4.6 — inference-profile-only.
		BareID:        ModelClaudeOpus46,
		WireAPIs:      claudeInvokeWireAPIs,
		TokenCounting: claudeRuntimeTokenCounting,
		Model:         catalog.ModelClaudeOpus46,
		DisplayName:   "Claude Opus 4.6",
		Profiles:      []string{"global", "us", "eu", "au"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeContext1MConstraints,
		Reasoning:     claudeOpus46Thinking,
		GlobalRates:   &pricing.RateCard{Base: pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0)},
		Rates:         pricing.RateCard{Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0)},
	},
	{
		// Claude Opus 4.5 — inference-profile-only.
		BareID:        ModelClaudeOpus45,
		WireAPIs:      claudeInvokeWireAPIs,
		TokenCounting: claudeRuntimeTokenCounting,
		Model:         catalog.ModelClaudeOpus45,
		DisplayName:   "Claude Opus 4.5",
		Profiles:      []string{"global", "us", "eu"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeContext200kConstraints,
		Reasoning:     claude45Thinking,
		// Legacy date and EOL date from
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle-legacy.html
		// (read 2026-11-30). AWS names no replacement; claude-opus-5-6 is
		// Anthropic's pick on
		// https://platform.claude.com/docs/en/about-claude/model-deprecations
		// (read 2026-12-28).
		Life: catalog.Lifecycle{
			Deprecated: catalog.MustDate("2026-11-23"),
			Retires:    catalog.MustDate("2027-05-23"),
			ReplacedBy: ModelClaudeOpus56Global,
		},
		GlobalRates: &pricing.RateCard{Base: pricing.NewRates(5.00, 25.00, 0.50).WithCacheCreation(6.25, 10.00, 0)},
		Rates:       pricing.RateCard{Base: pricing.NewRates(5.50, 27.50, 0.55).WithCacheCreation(6.875, 11.00, 0)},
	},
	{
		// Claude Sonnet 5.6 — inference-profile-only on bedrock-runtime, no
		// bare entry: the card gives no In-Region endpoint and no
		// bedrock-mantle endpoint, publishes US geo, India geo and global
		// profiles (India is not an offered region), marks Count tokens as not
		// supported, and, unlike Opus 5.6, has no Data Retention section, so it
		// needs no aws_review mode (read 2026-12-25):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-6.html
		// Rates from the AWS price list (read 2026-12-25); cache reads are
		// 0.05x base input, as on Anthropic's first-party price. Fast mode is
		// not offered on Bedrock:
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json
		BareID:         ModelClaudeSonnet56,
		WireAPIs:       claudeMessagesWireAPIs,
		Model:          catalog.ModelClaudeSonnet56,
		DisplayName:    "Claude Sonnet 5.6",
		Profiles:       []string{"global", "us"},
		Capabilities:   claudeStandardCaps,
		Modalities:     claudeModalities,
		Constraints:    claudeNoSampling1MConstraints,
		Reasoning:      preservedClaudeThinking,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(2.50, 4.00, 0)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(2.75, 4.40, 0)},
		ProfileRegions: claudeSonnet56ProfileRegions,
	},
	{
		// Claude Sonnet 5.5 — inference-profile-only on bedrock-runtime. AWS
		// publishes global, US, EU, AU and JP profiles (the geo IDs were added
		// to the model card after launch; JP read 2026-12-21, and its CA
		// profile is not an offered region):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html
		// The JP profile's Tokyo rates equal the other geo profiles' (read
		// 2026-12-21):
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/ap-northeast-1/index.json
		// Standard cache hits: $0.10 global/$0.11 geo, verified 2026-10-16.
		// Current rates only; historical usage is not effective-dated. AWS
		// dates its 50% cache-read reduction to 2026-10-07; that date is not
		// evidence of when Anthropic or Google changed their own prices.
		// https://aws.amazon.com/bedrock/pricing/
		BareID:         ModelClaudeSonnet55,
		WireAPIs:       claudeMessagesWireAPIs,
		TokenCounting:  claudeMantleTokenCounting,
		Model:          catalog.ModelClaudeSonnet55,
		DisplayName:    "Claude Sonnet 5.5",
		Profiles:       []string{"global", "us", "eu", "au", "jp"},
		Capabilities:   claudeStandardCaps,
		Modalities:     claudeModalities,
		Constraints:    claudeNoSampling1MConstraints,
		Reasoning:      preservedClaudeThinking,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(2.50, 4.00, 0)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(2.75, 4.40, 0)},
		ProfileRegions: claudeSonnet55ProfileRegions,
	},
	{
		// Claude Sonnet 5 — inference-profile-only. The model card publishes
		// global, US, EU, AU and India profiles (read 2026-10-26); India is not
		// an offered region:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5.html
		BareID:        ModelClaudeSonnet5,
		WireAPIs:      claudeMessagesWireAPIs,
		TokenCounting: claudeMantleTokenCounting,
		Model:         catalog.ModelClaudeSonnet5,
		DisplayName:   "Claude Sonnet 5",
		Profiles:      []string{"global", "us", "eu", "au"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeNoSampling1MConstraints,
		Reasoning:     frontierClaudeThinking,
		// $2/$10 is Sonnet 5's standard price: the increase to $3/$15 once
		// scheduled for 2026-09-01 was cancelled.
		GlobalRates: &pricing.RateCard{Base: pricing.NewRates(2.00, 10.00, 0.20).WithCacheCreation(2.50, 4.00, 0)},
		Rates:       pricing.RateCard{Base: pricing.NewRates(2.20, 11.00, 0.22).WithCacheCreation(2.75, 4.40, 0)},
	},
	{
		// Claude Sonnet 4.6 — inference-profile-only. 1M context on
		// Bedrock as well as the first-party API. The card adds a jp profile
		// (read 2026-10-26):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-6.html
		BareID:        ModelClaudeSonnet46,
		WireAPIs:      claudeInvokeWireAPIs,
		TokenCounting: claudeRuntimeTokenCounting,
		Model:         catalog.ModelClaudeSonnet46,
		DisplayName:   "Claude Sonnet 4.6",
		Profiles:      []string{"global", "us", "eu", "au", "jp"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeSonnet46Constraints,
		Reasoning:     claudeSonnet46Thinking,
		GlobalRates:   &pricing.RateCard{Base: pricing.NewRates(3.00, 15.00, 0.30).WithCacheCreation(3.75, 6.00, 0)},
		Rates:         pricing.RateCard{Base: pricing.NewRates(3.30, 16.50, 0.33).WithCacheCreation(4.125, 6.60, 0)},
	},
	{
		// Claude Sonnet 4.5 — inference-profile-only; the widest geo
		// coverage of the Claude 4.x line.
		BareID:        ModelClaudeSonnet45,
		WireAPIs:      claudeInvokeWireAPIs,
		TokenCounting: claudeRuntimeTokenCounting,
		Model:         catalog.ModelClaudeSonnet45,
		DisplayName:   "Claude Sonnet 4.5",
		Profiles:      []string{"global", "us", "eu", "au", "jp"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeContext200kConstraints,
		Reasoning:     claude45Thinking,
		// Legacy date and EOL date from
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle-legacy.html
		// (read 2026-10-26). AWS names no replacement; claude-sonnet-5-6 is
		// Anthropic's pick on
		// https://platform.claude.com/docs/en/about-claude/model-deprecations
		// (read 2026-12-28).
		Life: catalog.Lifecycle{
			Deprecated: catalog.MustDate("2026-10-08"),
			Retires:    catalog.MustDate("2027-04-08"),
			ReplacedBy: ModelClaudeSonnet56Global,
		},
		GlobalRates: &pricing.RateCard{Base: pricing.NewRates(3.00, 15.00, 0.30).WithCacheCreation(3.75, 6.00, 0)},
		Rates:       pricing.RateCard{Base: pricing.NewRates(3.30, 16.50, 0.33).WithCacheCreation(4.125, 6.60, 0)},
	},
	{
		// Claude Haiku 5.5 — inference-profile-only on bedrock-runtime, with
		// global, US, EU, AU, and JP profiles:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html
		// Rates from the AWS pricing page (published 2026-10-07): global
		// matches Anthropic's first-party rates, geo/in-region is 1.10x. Like
		// Anthropic, AWS prices it in two tiers, but labels the higher one
		// only "long-context" without a threshold; the bracket assumes
		// Anthropic's 100,000-token boundary (unprobed).
		BareID:        ModelClaudeHaiku55,
		WireAPIs:      claudeMessagesWireAPIs,
		TokenCounting: claudeMantleTokenCounting,
		Model:         catalog.ModelClaudeHaiku55,
		DisplayName:   "Claude Haiku 5.5",
		Profiles:      []string{"global", "us", "eu", "au", "jp"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeNoSampling1MConstraints,
		Reasoning:     preservedClaudeThinking,
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(0.10, 0.50, 0.01).WithCacheCreation(0.125, 0.20, 0),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 100_001,
				Rates:            pricing.NewRates(0.50, 2.50, 0.05).WithCacheCreation(0.625, 1.00, 0),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(0.11, 0.55, 0.011).WithCacheCreation(0.1375, 0.22, 0),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 100_001,
				Rates:            pricing.NewRates(0.55, 2.75, 0.055).WithCacheCreation(0.6875, 1.10, 0),
			}},
		},
		ProfileRegions: claudeHaiku55ProfileRegions,
	},
	{
		// Claude Haiku 4.5 — inference-profile-only. The card adds jp and
		// India profiles (read 2026-10-26); India is not an offered region:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-4-5.html
		BareID:        ModelClaudeHaiku45,
		WireAPIs:      claudeMessagesWireAPIs,
		TokenCounting: claudeRuntimeAndMantleTokenCounting,
		Model:         catalog.ModelClaudeHaiku45,
		DisplayName:   "Claude Haiku 4.5",
		Profiles:      []string{"global", "us", "eu", "au", "jp"},
		Capabilities:  claudeStandardCaps,
		Modalities:    claudeModalities,
		Constraints:   claudeContext200kConstraints,
		Reasoning:     claude45Thinking,
		GlobalRates:   &pricing.RateCard{Base: pricing.NewRates(1.00, 5.00, 0.10).WithCacheCreation(1.25, 2.00, 0)},
		Rates:         pricing.RateCard{Base: pricing.NewRates(1.10, 5.50, 0.11).WithCacheCreation(1.375, 2.20, 0)},
	},
	{
		// Amazon Nova 2 Lite. Cache WRITE is free (the AWS price list
		// carries an explicit $0.00 cache-write usagetype), so no
		// WithCacheCreation is set — cache-write buckets stay zero, which
		// the pricing shape tests explicitly allow for free-cache-write
		// models.
		BareID:       ModelNova2Lite,
		WireAPIs:     converseWireAPIs,
		Model:        catalog.ModelNova2Lite,
		DisplayName:  "Amazon Nova 2 Lite",
		Profiles:     []string{"global", "us", "eu"},
		Capabilities: nova2LiteCaps,
		Modalities:   nova2LiteModalities,
		Constraints:  nova2LiteConstraints,
		GlobalRates:  &pricing.RateCard{Base: pricing.NewRates(0.30, 2.50, 0.075)},
		Rates:        pricing.RateCard{Base: pricing.NewRates(0.33, 2.75, 0.0825)},
	},
	{
		// Amazon Nova 2 Lite, JP profile. Its only source region is Tokyo
		// (the card's Geo: JP table), which AWS prices above us-east-1, so
		// it gets its own family and rates. Rates from
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/ap-northeast-1/index.json
		// (APN1-Nova2.0Lite-input-tokens, -output-tokens,
		// -cache-read-input-token-count; read 2026-11-30).
		BareID:       ModelNova2Lite,
		WireAPIs:     converseWireAPIs,
		Model:        catalog.ModelNova2Lite,
		DisplayName:  "Amazon Nova 2 Lite",
		Profiles:     []string{"jp"},
		Capabilities: nova2LiteCaps,
		Modalities:   nova2LiteModalities,
		Constraints:  nova2LiteConstraints,
		Rates:        pricing.RateCard{Base: pricing.NewRates(0.396, 3.311, 0.099)},
	},
	{
		// Amazon Ergo-1.0 — inference-profile-only on bedrock-runtime, US geo
		// and global profiles (launched 2026-12-01; no EOL announced). The
		// card lists Responses, Chat Completions, Converse and InvokeModel on
		// bedrock-runtime; its InvokeModel body is vendor-specific. Reasoning
		// effort (low through max) goes in Chat Completions' reasoning_effort,
		// which the Converse mapper can't send, so no effort control is
		// offered. Flex bills at the Standard rate per the card.
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.md
		// Standard rates from
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json
		// (amazon.ergo-1.0-mantle-{input,output,cache-read,cache-write-30m}-tokens-[global-]standard;
		// read 2026-12-07). 30-minute cache writes sit in the unknown-TTL bucket.
		BareID:         ModelErgo10,
		WireAPIs:       openAIRuntimeWireAPIs,
		Model:          catalog.ModelErgo10,
		DisplayName:    "Amazon Ergo-1.0",
		Profiles:       []string{"global", "us"},
		ProfileRegions: ergo10ProfileRegions,
		Capabilities:   ergo10Caps,
		Constraints:    ergo10Constraints,
		Reasoning:      converseReasoningNoControls,
		GlobalRates:    &pricing.RateCard{Base: pricing.NewRates(1.00, 3.00, 0.03).WithCacheCreation(0, 0, 1.25)},
		Rates:          pricing.RateCard{Base: pricing.NewRates(1.10, 3.30, 0.033).WithCacheCreation(0, 0, 1.375)},
	},
	{
		// Mistral Large 3 — on-demand / in-region, BARE ID only (no
		// inference profile exists). Does NOT follow the geo/global split:
		// AWS prices it by service tier under a single usagetype; the
		// on-demand standard tier is registered here. Rates verified
		// against the AWS Price List bulk API (mistral...-mantle-
		// {input,output}-tokens-standard). Prompt caching is not billed
		// (no cache usagetype published), so cache rates stay zero.
		BareID:        ModelMistralLarge3,
		WireAPIs:      mistralLarge3WireAPIs,
		Model:         catalog.ModelMistralLarge3,
		DisplayName:   "Mistral Large 3",
		BareInvokable: true,
		// Converse rejects CachePoint blocks for Mistral Large 3 (probed
		// 2026-09-22).
		NoCachePoints: true,
		Capabilities:  mistralLarge3Caps,
		Modalities:    mistralLarge3Modalities,
		Constraints:   mistralLarge3Constraints,
		// Model launch date from the card (read 2026-11-05):
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-mistral-ai-mistral-large-3.md
		Life:  catalog.Lifecycle{Available: catalog.MustDate("2025-12-02")},
		Rates: pricing.RateCard{Base: pricing.NewRates(0.50, 1.50, 0)},
		// Published regional Standard rates, checked 2026-10-15; London,
		// Stockholm and Jakarta added from the AmazonBedrock price list
		// (<region>/index.json, read 2026-11-05):
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-west-2/index.json
		// Other tiers use these Standard estimates with Cost.Fallbacks;
		// unmatched regions (including US) use the base card with a fallback.
		// https://aws.amazon.com/bedrock/pricing/
		Overrides: []pricing.Override{
			{Match: pricing.Selector{Region: regionMumbai}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.59, 1.76, 0)}},
			{Match: pricing.Selector{Region: regionTokyo}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.61, 1.82, 0)}},
			{Match: pricing.Selector{Region: regionSaoPaulo}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.61, 1.82, 0)}},
			{Match: pricing.Selector{Region: regionSydney}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.515, 1.545, 0)}},
			{Match: pricing.Selector{Region: regionJakarta}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.60, 1.80, 0)}},
			{Match: pricing.Selector{Region: regionStockholm}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.60, 1.80, 0)}},
			{Match: pricing.Selector{Region: regionLondon}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.775, 2.325, 0)}},
			// Frankfurt, Ireland and Milan Standard rates from the AmazonBedrock
			// price list (<region>/index.json, read 2026-11-23):
			// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-central-1/index.json
			{Match: pricing.Selector{Region: regionFrankfurt}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.60, 1.80, 0)}},
			{Match: pricing.Selector{Region: regionIreland}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.60, 1.80, 0)}},
			{Match: pricing.Selector{Region: regionMilan}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.60, 1.80, 0)}},
		},
	},
	{
		// OpenAI GPT-6 Astra — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html
		// Standard-tier rates from the card (launched 2026-09-08): OpenAI's
		// rates plus a 10% in-region/geo fee, with a long-context card above
		// 272K input tokens. The 30-minute cache-write TTL sits in the
		// unknown-TTL bucket, as for GPT-5.6. Both profiles also carry
		// Ultrafast: the card says "On bedrock-runtime, Ultrafast is
		// available through both US geographic CRIS and Global CRIS. On
		// bedrock-mantle, Ultrafast is available in us-east-1." and lists
		// Responses among its "APIs supported on bedrock-runtime". This SDK
		// reaches the profiles through Converse, which selects no tier, so
		// these cards price Responses-API usage of the same IDs. Priority
		// and Flex are unsupported.
		BareID:            ModelGPT6Astra,
		NoStreamingSchema: true,
		WireAPIs:          openAIRuntimeWireAPIs,
		Model:             catalog.ModelGPT6Astra,
		DisplayName:       "OpenAI GPT-6 Astra",
		Profiles:          []string{"global", "us"},
		// Converse rejects CachePoint blocks for Astra (probed 2026-09-22);
		// the card lists prompt caching for bedrock-mantle only.
		NoCachePoints: true,
		Capabilities:  gpt6AstraCaps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt6AstraConstraints,
		Reasoning:     converseReasoningNoControls,
		// Model launch date on the card (read 2026-11-04).
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-08")},
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(10.00, 50.00, 1.00).WithCacheCreation(0, 0, 12.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(20.00, 75.00, 2.00).WithCacheCreation(0, 0, 25.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(11.00, 55.00, 1.10).WithCacheCreation(0, 0, 13.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(22.00, 82.50, 2.20).WithCacheCreation(0, 0, 27.50),
			}},
		},
		Overrides:       gpt6AstraUltrafast,
		GlobalOverrides: gpt6AstraUltrafastGlobal,
		// Canada routes to the US profile, so the default prefix rule would
		// misroute it.
		ProfileRegions: gpt6AstraProfileRegions,
	},
	{
		// OpenAI GPT-6 Astra on bedrock-mantle — bare in-region ID in
		// us-east-1 and us-west-2, with the same in-region rates as the geo
		// profile above. Unlike the Converse profiles, the Responses API takes
		// reasoning effort: low through max but not none (probed 2026-09-22),
		// the same surface as OpenAI's first-party Astra. Ultrafast runs only
		// in us-east-1 (us-west-2 is Standard only); mantle responses report
		// no region, so its card cannot be scoped to us-east-1.
		BareID:        ModelGPT6Astra,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGPT6Astra,
		DisplayName:   "OpenAI GPT-6 Astra",
		BareInvokable: true,
		Mantle:        true,
		MantleRegions: []string{"us-east-1", "us-west-2"},
		Capabilities:  gpt6AstraMantleCaps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt6AstraMantleConstraints,
		Reasoning: catalog.ReasoningSupport{
			Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
		},
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-08")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(11.00, 55.00, 1.10).WithCacheCreation(0, 0, 13.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(22.00, 82.50, 2.20).WithCacheCreation(0, 0, 27.50),
			}},
		},
		Overrides: gpt6AstraUltrafast,
	},
	{
		// GPT-6 Luna runtime profiles: Standard only. Converse rejects explicit
		// cache points; caching is implicit. JSON Schema is non-streaming only.
		// No exact EOL; the card's September 22, 2027 date is a floor.
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html
		BareID:            ModelGPT6Luna,
		NoStreamingSchema: true,
		Model:             catalog.ModelGPT6Luna,
		DisplayName:       "OpenAI GPT-6 Luna",
		WireAPIs:          openAIRuntimeWireAPIs,
		Profiles:          []string{"global", "us"},
		// The Luna and Sol cards publish the same source-region table.
		ProfileRegions: gpt6SolProfileRegions,
		NoCachePoints:  true,
		Capabilities:   gpt6AstraCaps,
		Modalities:     gpt56Modalities,
		Constraints:    gpt6AstraConstraints,
		Reasoning:      converseReasoningNoControls,
		Life:           catalog.Lifecycle{Available: catalog.MustDate("2026-09-22")},
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(0.10, 0.50, 0.01).WithCacheCreation(0, 0, 0.125),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(0.20, 0.75, 0.02).WithCacheCreation(0, 0, 0.25),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(0.11, 0.55, 0.011).WithCacheCreation(0, 0, 0.1375),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(0.22, 0.825, 0.022).WithCacheCreation(0, 0, 0.275),
			}},
		},
	},
	{
		// Same Standard-tier US premium on Mantle, us-east-1 only.
		// The Luna JSON Schema section explicitly covers both endpoints and
		// limits JSON Schema to non-streaming requests (checked 2026-10-16).
		// 30-minute cache writes use the unknown-TTL bucket; no premium tiers.
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html
		BareID:            ModelGPT6Luna,
		NoStreamingSchema: true,
		Model:             catalog.ModelGPT6Luna,
		DisplayName:       "OpenAI GPT-6 Luna",
		WireAPIs:          openAIMantleWireAPIs,
		BareInvokable:     true,
		Mantle:            true,
		MantleRegions:     []string{"us-east-1"},
		Capabilities:      gpt6AstraMantleCaps,
		Modalities:        gpt56Modalities,
		Constraints:       gpt6AstraMantleConstraints,
		Reasoning:         catalog.ReasoningSupport{Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax}},
		Life:              catalog.Lifecycle{Available: catalog.MustDate("2026-09-22")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(0.11, 0.55, 0.011).WithCacheCreation(0, 0, 0.1375),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(0.22, 0.825, 0.022).WithCacheCreation(0, 0, 0.275),
			}},
		},
	},

	{
		// OpenAI GPT-6.1 Sol — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-sol.html
		// Standard-tier rates from the card (launched 2026-09-29): global
		// matches OpenAI's rates and US CRIS adds 10%, with a long-context
		// card above 272K input tokens. The 30-minute cache-write TTL sits
		// in the unknown-TTL bucket. Converse caching is implicit; explicit
		// cache points remain unsupported. Ultrafast cards also price Responses
		// usage of these IDs; this SDK still invokes profiles via Converse.
		// Unprobed: the card documents Astra's Converse surface, so the family
		// reuses Astra's capability flags and conservative limits. Unlike Astra,
		// the current card explicitly supports streaming schemas (2026-10-16).
		// Its 131,072 max output tokens exceeds OpenAI's documented 128,000,
		// so the lower limit stands until probed.
		BareID:      ModelGPT61Sol,
		WireAPIs:    openAIRuntimeWireAPIs,
		Model:       catalog.ModelGPT6_1Sol,
		DisplayName: "OpenAI GPT-6.1 Sol",
		Profiles:    []string{"global", "us"},
		// The card lists explicit prompt caching as unsupported.
		NoCachePoints: true,
		Capabilities:  gpt6AstraCaps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt6AstraConstraints,
		Reasoning:     converseReasoningNoControls,
		// Model launch date on the card (read 2026-11-04).
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-29")},
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(0, 0, 2.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.00, 15.00, 0.20).WithCacheCreation(0, 0, 5.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(0, 0, 2.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.40, 16.50, 0.22).WithCacheCreation(0, 0, 5.50),
			}},
		},
		Overrides:       gpt61SolUltrafast,
		GlobalOverrides: gpt61SolUltrafastGlobal,
	},
	{
		// OpenAI GPT-6.1 Sol on bedrock-mantle — bare in-region ID, us-east-1
		// only, at the card's "Regional (Mantle in IAD)" rates, which equal
		// the US profile's. Effort runs low through max (no none), as on
		// OpenAI's own gpt-6.1-sol, so it shares Astra's mantle surface.
		BareID:        ModelGPT61Sol,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGPT6_1Sol,
		DisplayName:   "OpenAI GPT-6.1 Sol",
		BareInvokable: true,
		Mantle:        true,
		MantleRegions: []string{"us-east-1"},
		Capabilities:  gpt6AstraMantleCaps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt6AstraMantleConstraints,
		Reasoning: catalog.ReasoningSupport{
			Efforts: []ReasoningEffort{ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
		},
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-29")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(0, 0, 2.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.40, 16.50, 0.22).WithCacheCreation(0, 0, 5.50),
			}},
		},
		Overrides: gpt61SolUltrafast,
	},
	{
		// OpenAI GPT-6.1 Terra — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html
		// Standard tier only (launched 2026-10-26): global matches OpenAI's
		// rates and US CRIS adds 10%, with a long-context card above 272K
		// input tokens. 30-minute cache writes sit in the unknown-TTL bucket.
		// Explicit caching is Responses-only, so Converse gets no cache points.
		// JSON Schema is non-streaming only. No exact EOL; the card's
		// October 26, 2027 date is a floor. Unprobed: the card documents
		// Astra's Converse surface and limits (1,050,000 window, 128,000 max
		// output), so the family reuses Astra's capabilities and constraints.
		BareID:            ModelGPT61Terra,
		NoStreamingSchema: true,
		WireAPIs:          openAIRuntimeWireAPIs,
		Model:             catalog.ModelGPT6_1Terra,
		DisplayName:       "OpenAI GPT-6.1 Terra",
		Profiles:          []string{"global", "us"},
		ProfileRegions:    gpt61TerraProfileRegions,
		NoCachePoints:     true,
		Capabilities:      gpt6AstraCaps,
		Modalities:        gpt56Modalities,
		Constraints:       gpt6AstraConstraints,
		Reasoning:         converseReasoningNoControls,
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(1.00, 5.00, 0.05).WithCacheCreation(0, 0, 1.25),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(2.00, 7.50, 0.10).WithCacheCreation(0, 0, 2.50),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(1.10, 5.50, 0.055).WithCacheCreation(0, 0, 1.375),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(2.20, 8.25, 0.11).WithCacheCreation(0, 0, 2.75),
			}},
		},
	},
	{
		// OpenAI GPT-6.1 Terra on bedrock-mantle — bare in-region ID,
		// us-east-1 only, at the card's In-Region rates, which equal the US
		// profile's. Effort runs none through max, as on OpenAI's own
		// gpt-6.1-terra. Unprobed.
		BareID:        ModelGPT61Terra,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGPT6_1Terra,
		DisplayName:   "OpenAI GPT-6.1 Terra",
		BareInvokable: true,
		Mantle:        true,
		MantleRegions: []string{"us-east-1"},
		Capabilities:  gpt61TerraMantleCaps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt6AstraMantleConstraints,
		Reasoning:     catalog.ReasoningSupport{Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax}},
		Life:          catalog.Lifecycle{Available: catalog.MustDate("2026-10-26")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(1.10, 5.50, 0.055).WithCacheCreation(0, 0, 1.375),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(2.20, 8.25, 0.11).WithCacheCreation(0, 0, 2.75),
			}},
		},
	},
	{
		// OpenAI GPT-6 Sol — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-sol.html
		// Standard-tier rates from the card (launched 2026-09-22): global
		// matches OpenAI's rates and US CRIS adds 10%, with a long-context
		// card above 272K input tokens. The card names no cache-write TTL, so
		// writes sit in the unknown-TTL bucket. Unprobed: the card documents
		// Astra's Converse surface and limits (1,050,000 window, 128,000 max
		// output), so the family reuses Astra's capabilities and constraints.
		// The card publishes no input cap; the 922K MaxInputTokens is
		// OpenAI's documented max input, the 1.05M window less the 128K
		// reserved for output.
		BareID:            ModelGPT6Sol,
		NoStreamingSchema: true,
		WireAPIs:          openAIRuntimeWireAPIs,
		Model:             catalog.ModelGPT6Sol,
		DisplayName:       "OpenAI GPT-6 Sol",
		Profiles:          []string{"global", "us"},
		// The card lists bedrock-runtime prompt caching for the Responses API
		// only, not Converse.
		NoCachePoints: true,
		// StructuredOutput follows the card, which marks JSON Schema
		// structured outputs as supported on bedrock-runtime; Converse needs
		// additionalModelRequestFields.text.format.strict set to true
		// (unprobed).
		Capabilities: gpt6AstraCaps,
		Modalities:   gpt56Modalities,
		Constraints:  gpt6AstraConstraints,
		Reasoning:    converseReasoningNoControls,
		// Model launch date on the card (read 2026-11-04).
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-22")},
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(2.00, 10.00, 0.20).WithCacheCreation(0, 0, 2.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.00, 15.00, 0.40).WithCacheCreation(0, 0, 5.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.20, 11.00, 0.22).WithCacheCreation(0, 0, 2.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.40, 16.50, 0.44).WithCacheCreation(0, 0, 5.50),
			}},
		},
		ProfileRegions: gpt6SolProfileRegions,
	},
	{
		// OpenAI GPT-6 Sol on bedrock-mantle — bare in-region ID, us-east-1
		// only, at the card's "Mantle in-Region" rates, which equal the US
		// profile's. The card lists effort none through max, as on OpenAI's
		// own gpt-6-sol; otherwise it shares Astra's mantle surface (unprobed).
		BareID:            ModelGPT6Sol,
		NoStreamingSchema: true,
		WireAPIs:          openAIMantleWireAPIs,
		Model:             catalog.ModelGPT6Sol,
		DisplayName:       "OpenAI GPT-6 Sol",
		BareInvokable:     true,
		Mantle:            true,
		MantleRegions:     []string{"us-east-1"},
		Capabilities:      gpt6AstraMantleCaps,
		Modalities:        gpt56Modalities,
		Constraints:       gpt6AstraMantleConstraints,
		Reasoning: catalog.ReasoningSupport{
			Efforts: []ReasoningEffort{ReasoningEffortNone, ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax},
		},
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-09-22")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.20, 11.00, 0.22).WithCacheCreation(0, 0, 2.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.40, 16.50, 0.44).WithCacheCreation(0, 0, 5.50),
			}},
		},
	},
	{
		// OpenAI GPT-6.2 Astra — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-astra.html
		// (read 2026-11-18; launched 2026-11-17, EOL no sooner than
		// 2027-11-17, a floor, so Retires stays unset). Standard rates from the
		// card, as the price list has no GPT-6.2 rows yet: global matches
		// OpenAI's rates and US CRIS adds 10%, with a long-context card above
		// 272K input tokens; 30-minute cache writes sit in the unknown-TTL
		// bucket. Ultrafast runs on both profiles. Explicit caching isn't
		// supported with Converse, and JSON Schema output is non-streaming
		// only. The card documents Astra's Converse surface and limits
		// (1,050,000 window, 128,000 max output), so the family reuses
		// Astra's capabilities and constraints. Its source-region table is
		// GPT-6 Sol's. The bedrock-mantle bare ID (us-east-1) has profiles
		// beside it, so it isn't registered.
		BareID:            ModelGPT62Astra,
		NoStreamingSchema: true,
		WireAPIs:          openAIRuntimeWireAPIs,
		Model:             catalog.ModelGPT6_2Astra,
		DisplayName:       "OpenAI GPT-6.2 Astra",
		Profiles:          []string{"global", "us"},
		ProfileRegions:    gpt6SolProfileRegions,
		NoCachePoints:     true,
		Capabilities:      gpt6AstraCaps,
		Modalities:        gpt56Modalities,
		Constraints:       gpt6AstraConstraints,
		Reasoning:         converseReasoningNoControls,
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(8.00, 40.00, 0.40).WithCacheCreation(0, 0, 10.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(16.00, 60.00, 0.80).WithCacheCreation(0, 0, 20.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(8.80, 44.00, 0.44).WithCacheCreation(0, 0, 11.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(17.60, 66.00, 0.88).WithCacheCreation(0, 0, 22.00),
			}},
		},
		Overrides:       gpt62AstraUltrafast,
		GlobalOverrides: gpt62AstraUltrafastGlobal,
	},
	{
		// OpenAI GPT-6.2 Sol — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-sol.html
		// (read 2026-11-18; launched 2026-11-17, EOL not announced). Standard
		// tier only, at the card's rates, as the price list has no GPT-6.2
		// rows yet: global matches OpenAI's rates and US CRIS adds 10%, with a
		// long-context card above 272K input tokens; 30-minute cache writes
		// sit in the unknown-TTL bucket. Converse caching is implicit only.
		// Unlike GPT-6.2 Astra's, the card supports JSON Schema output on
		// streaming requests too. Otherwise as GPT-6.2 Astra.
		BareID:         ModelGPT62Sol,
		WireAPIs:       openAIRuntimeWireAPIs,
		Model:          catalog.ModelGPT6_2Sol,
		DisplayName:    "OpenAI GPT-6.2 Sol",
		Profiles:       []string{"global", "us"},
		ProfileRegions: gpt6SolProfileRegions,
		NoCachePoints:  true,
		Capabilities:   gpt6AstraCaps,
		Modalities:     gpt56Modalities,
		Constraints:    gpt6AstraConstraints,
		Reasoning:      converseReasoningNoControls,
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(2.00, 10.00, 0.10).WithCacheCreation(0, 0, 2.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.00, 15.00, 0.20).WithCacheCreation(0, 0, 5.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.20, 11.00, 0.11).WithCacheCreation(0, 0, 2.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.40, 16.50, 0.22).WithCacheCreation(0, 0, 5.50),
			}},
		},
	},
	{
		// OpenAI GPT-6.3 Astra — inference-profile-only on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-3-astra.html
		// (read 2026-12-14; launched 2026-12-11, EOL no sooner than
		// 2027-12-11, a floor, so Retires stays unset). Standard tier only.
		// Explicit caching isn't supported with Converse, and JSON Schema
		// output is non-streaming only. The card lists text and image input
		// only, and its 130,000 max output tokens exceeds OpenAI's documented
		// 128,000, so the family reuses Astra's capabilities and constraints
		// (capped at the vendor's limit). Its source-region table is GPT-6
		// Sol's. The bedrock-mantle bare ID (us-east-1) has profiles beside
		// it, so it isn't registered.
		BareID:            ModelGPT63Astra,
		NoStreamingSchema: true,
		WireAPIs:          openAIRuntimeWireAPIs,
		Model:             catalog.ModelGPT6_3Astra,
		DisplayName:       "OpenAI GPT-6.3 Astra",
		Profiles:          []string{"global", "us"},
		ProfileRegions:    gpt6SolProfileRegions,
		NoCachePoints:     true,
		Capabilities:      gpt6AstraCaps,
		Modalities:        gpt56Modalities,
		Constraints:       gpt6AstraConstraints,
		Reasoning:         converseReasoningNoControls,
		// Rates from the AWS price list (read 2026-12-14), matching the card:
		// https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(8.00, 40.00, 0.40).WithCacheCreation(0, 0, 10.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(16.00, 60.00, 0.80).WithCacheCreation(0, 0, 20.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(8.80, 44.00, 0.44).WithCacheCreation(0, 0, 11.00),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(17.60, 66.00, 0.88).WithCacheCreation(0, 0, 22.00),
			}},
		},
	},
	{
		// OpenAI GPT-5.5 — US and global profiles on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-55.html
		// (read 2026-11-04). Card launched 2026-06-01; EOL no sooner than
		// 2027-06-01, a floor, so Retires stays unset. Standard tier only.
		// The card prints only In-Region rates ($5.50 / $33.00 / $0.55 cache
		// read; above 272K $11.00 / $49.50 / $1.10), no cache-write rate.
		// Estimated: the geo profile takes the In-Region rate, which
		// https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html
		// says cross-Region routing costs no more than, and the global
		// profile takes the exact 1.10x geo-to-global ratio the catalogue's
		// other OpenAI copies print. The bare ID's bedrock-mantle copy has
		// profiles beside it, so it isn't registered. Unprobed: the card
		// documents Astra's Converse surface and limits (1,050,000 window,
		// 128,000 max output), so the family reuses Astra's capabilities and
		// constraints; the 922K MaxInputTokens matches OpenAI's own gpt-5.5
		// entry. Explicit prompt caching is unsupported.
		BareID:         ModelGPT55,
		WireAPIs:       openAIRuntimeWireAPIs,
		Model:          catalog.ModelGPT5_5,
		DisplayName:    "OpenAI GPT-5.5",
		Profiles:       []string{"global", "us"},
		ProfileRegions: gpt55ProfileRegions,
		NoCachePoints:  true,
		// Model launch date on the card (read 2026-11-04).
		Life:         catalog.Lifecycle{Available: catalog.MustDate("2026-06-01")},
		Capabilities: gpt6AstraCaps,
		Modalities:   gpt56Modalities,
		Constraints:  gpt6AstraConstraints,
		Reasoning:    converseReasoningNoControls,
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(5.00, 30.00, 0.50),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(10.00, 45.00, 1.00),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(5.50, 33.00, 0.55),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(11.00, 49.50, 1.10),
			}},
		},
	},
	{
		// OpenAI GPT-5.4 — US and global profiles on bedrock-runtime:
		// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-54.html
		// (read 2026-11-04). Card launched 2026-06-01; EOL no sooner than
		// 2027-06-01, a floor, so Retires stays unset. Standard tier only.
		// The card prints only In-Region rates ($2.75 / $16.50 / $0.275 cache
		// read; above 272K $5.50 / $24.75 / $0.55), no cache-write rate.
		// Estimated the same way as GPT-5.5's: geo at the In-Region rate,
		// global at the exact 1.10x ratio. Otherwise as GPT-5.5.
		BareID:         ModelGPT54,
		WireAPIs:       openAIRuntimeWireAPIs,
		Model:          catalog.ModelGPT5_4,
		DisplayName:    "OpenAI GPT-5.4",
		Profiles:       []string{"global", "us"},
		ProfileRegions: gpt55ProfileRegions,
		NoCachePoints:  true,
		// Model launch date on the card (read 2026-11-04).
		Life:         catalog.Lifecycle{Available: catalog.MustDate("2026-06-01")},
		Capabilities: gpt6AstraCaps,
		Modalities:   gpt56Modalities,
		Constraints:  gpt6AstraConstraints,
		Reasoning:    converseReasoningNoControls,
		GlobalRates: &pricing.RateCard{
			Base: pricing.NewRates(2.50, 15.00, 0.25),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(5.00, 22.50, 0.50),
			}},
		},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.75, 16.50, 0.275),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(5.50, 24.75, 0.55),
			}},
		},
	},
	{
		// OpenAI GPT-5.6 family — mantle-only, bare in-region IDs via the
		// Responses API; AWS publishes no Geo or Global inference IDs.
		// In-region STANDARD-tier rates from the Bedrock model cards
		// (model-card-openai-gpt-56-{sol,terra,luna}, 2026-09-22): OpenAI's
		// rates plus a 10% in-region fee, with a long-context card above
		// 272K input tokens. Cache writes have a 30-minute TTL and the
		// Responses usage payload reports an aggregate cache_write_tokens
		// count, so the write price sits in the unknown-TTL bucket.
		BareID:        ModelGPT56Sol,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGPT5_6Sol,
		DisplayName:   "OpenAI GPT-5.6 Sol",
		BareInvokable: true,
		Mantle:        true,
		Capabilities:  gpt56Caps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt56Constraints,
		Reasoning:     gpt56Reasoning,
		// Model launch date on the card (read 2026-11-04).
		Life: catalog.Lifecycle{Available: catalog.MustDate("2026-07-13")},
		// In-region rates from the AWS price list
		// (https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/us-east-1/index.json,
		// read 2026-12-07), after OpenAI's promotional pricing ended on
		// November 30, 2026. The model card still prints the promotional
		// $4.40 / $22.00 / $0.44 / $5.50 (read 2026-12-07).
		Rates: pricing.RateCard{
			Base: pricing.NewRates(5.50, 33.00, 0.55).WithCacheCreation(0, 0, 6.875),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(11.00, 49.50, 1.10).WithCacheCreation(0, 0, 13.75),
			}},
		},
	},
	{
		BareID:        ModelGPT56Terra,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGPT5_6Terra,
		DisplayName:   "OpenAI GPT-5.6 Terra",
		BareInvokable: true,
		Mantle:        true,
		Capabilities:  gpt56Caps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt56Constraints,
		Reasoning:     gpt56Reasoning,
		Life:          catalog.Lifecycle{Available: catalog.MustDate("2026-07-13")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(2.20, 13.20, 0.22).WithCacheCreation(0, 0, 2.75),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(4.40, 19.80, 0.44).WithCacheCreation(0, 0, 5.50),
			}},
		},
		Overrides: gpt56GovCloud(
			pricing.NewRates(2.70, 16.20, 0.27).WithCacheCreation(0, 0, 3.375),
			pricing.NewRates(5.40, 24.30, 0.54).WithCacheCreation(0, 0, 6.75),
		),
	},
	{
		BareID:        ModelGPT56Luna,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGPT5_6Luna,
		DisplayName:   "OpenAI GPT-5.6 Luna",
		BareInvokable: true,
		Mantle:        true,
		Capabilities:  gpt56Caps,
		Modalities:    gpt56Modalities,
		Constraints:   gpt56Constraints,
		Reasoning:     gpt56Reasoning,
		Life:          catalog.Lifecycle{Available: catalog.MustDate("2026-07-13")},
		Rates: pricing.RateCard{
			Base: pricing.NewRates(0.22, 1.32, 0.022).WithCacheCreation(0, 0, 0.275),
			Brackets: []pricing.Bracket{{
				MinContextTokens: 272_001,
				Rates:            pricing.NewRates(0.44, 1.98, 0.044).WithCacheCreation(0, 0, 0.55),
			}},
		},
		Overrides: gpt56GovCloud(
			pricing.NewRates(0.27, 1.62, 0.027).WithCacheCreation(0, 0, 0.3375),
			pricing.NewRates(0.54, 2.43, 0.054).WithCacheCreation(0, 0, 0.675),
		),
	},
	{
		// Google Gemma 4 family — mantle-only, bare IDs via the
		// bedrock-mantle Responses endpoint (model cards list Geo/Global =
		// Not supported). On-demand STANDARD-tier US rates from the AWS
		// pricing page (Google section); Frankfurt has a regional override. The
		// mantle endpoint bills only input/output for Gemma — no cache
		// usagetype is published — so cache rates stay zero.
		BareID:        ModelGemma431B,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGemma431B,
		DisplayName:   "Google Gemma 4 31B",
		BareInvokable: true,
		Mantle:        true,
		Capabilities:  gemma4Caps,
		Modalities:    gemma4Modalities,
		Constraints:   gemma4Context256kConstraints,
		// Model launch date on the model card
		// (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-31b.md,
		// read 2026-11-04).
		Life:  catalog.Lifecycle{Available: catalog.MustDate("2026-03-31")},
		Rates: pricing.RateCard{Base: pricing.NewRates(0.14, 0.40, 0)},
		// Standard, Flex and Priority rates (the card's Service Tiers) from the
		// AWS price list, us-east-1 and eu-central-1 files
		// (https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json,
		// read 2026-11-04). Unmatched regions use the us-east-1 rates; other
		// tiers fall back to Standard.
		Overrides: []pricing.Override{
			{Match: pricing.Selector{Region: regionFrankfurt}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.168, 0.48, 0)}},
			{Match: pricing.Selector{ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.07, 0.20, 0)}},
			{Match: pricing.Selector{ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.245, 0.70, 0)}},
			{Match: pricing.Selector{Region: regionFrankfurt, ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.084, 0.24, 0)}},
			{Match: pricing.Selector{Region: regionFrankfurt, ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.294, 0.84, 0)}},
			// GovCloud West, which the card now lists, from the us-gov-west-1
			// price list file
			// (https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-gov-west-1/index.json,
			// read 2026-12-21).
			{Match: pricing.Selector{Region: regionGovWest}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.168, 0.48, 0)}},
			{Match: pricing.Selector{Region: regionGovWest, ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.084, 0.24, 0)}},
			{Match: pricing.Selector{Region: regionGovWest, ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.294, 0.84, 0)}},
		},
	},
	{
		BareID:        ModelGemma426BA4B,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGemma426BA4B,
		DisplayName:   "Google Gemma 4 26B-A4B",
		BareInvokable: true,
		Mantle:        true,
		Capabilities:  gemma4Caps,
		Modalities:    gemma4Modalities,
		Constraints:   gemma4Context256kConstraints,
		// Model launch date on the model card
		// (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-26b-a4b.md,
		// read 2026-11-04).
		Life:  catalog.Lifecycle{Available: catalog.MustDate("2026-03-31")},
		Rates: pricing.RateCard{Base: pricing.NewRates(0.13, 0.40, 0)},
		// Standard, Flex and Priority rates from the AWS price list, as for
		// Gemma 4 31B (read 2026-11-04).
		Overrides: []pricing.Override{
			{Match: pricing.Selector{Region: regionFrankfurt}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.156, 0.48, 0)}},
			{Match: pricing.Selector{ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.065, 0.20, 0)}},
			{Match: pricing.Selector{ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.2275, 0.70, 0)}},
			{Match: pricing.Selector{Region: regionFrankfurt, ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.078, 0.24, 0)}},
			{Match: pricing.Selector{Region: regionFrankfurt, ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.273, 0.84, 0)}},
			// GovCloud West from the us-gov-west-1 price list file, as for
			// Gemma 4 31B (read 2026-12-21).
			{Match: pricing.Selector{Region: regionGovWest}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.156, 0.48, 0)}},
			{Match: pricing.Selector{Region: regionGovWest, ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.078, 0.24, 0)}},
			{Match: pricing.Selector{Region: regionGovWest, ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.273, 0.84, 0)}},
		},
	},
	{
		BareID:        ModelGemma4E2B,
		WireAPIs:      openAIMantleWireAPIs,
		Model:         catalog.ModelGemma4E2B,
		DisplayName:   "Google Gemma 4 E2B",
		BareInvokable: true,
		Mantle:        true,
		Capabilities:  gemma4Caps,
		Modalities:    gemma4E2BModalities,
		Constraints:   gemma4Context128kConstraints,
		// Model launch date on the model card
		// (https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-e2b.md,
		// read 2026-11-04).
		Life:  catalog.Lifecycle{Available: catalog.MustDate("2026-03-31")},
		Rates: pricing.RateCard{Base: pricing.NewRates(0.04, 0.08, 0)},
		// Standard, Flex and Priority rates from the AWS price list, as for
		// Gemma 4 31B (read 2026-11-04).
		Overrides: []pricing.Override{
			{Match: pricing.Selector{Region: regionFrankfurt}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.048, 0.096, 0)}},
			{Match: pricing.Selector{ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.02, 0.04, 0)}},
			{Match: pricing.Selector{ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.07, 0.14, 0)}},
			{Match: pricing.Selector{Region: regionFrankfurt, ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.024, 0.048, 0)}},
			{Match: pricing.Selector{Region: regionFrankfurt, ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.084, 0.168, 0)}},
			// GovCloud West from the us-gov-west-1 price list file, as for
			// Gemma 4 31B (read 2026-12-21).
			{Match: pricing.Selector{Region: regionGovWest}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.048, 0.096, 0)}},
			{Match: pricing.Selector{Region: regionGovWest, ServiceTier: llm.ServiceTierFlex}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.024, 0.048, 0)}},
			{Match: pricing.Selector{Region: regionGovWest, ServiceTier: llm.ServiceTierPriority}, RateCard: pricing.RateCard{Base: pricing.NewRates(0.084, 0.168, 0)}},
		},
	},
}
