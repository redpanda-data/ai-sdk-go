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

package catalog

// Canonical ModelIDs for every logical model in the SDK's provider
// catalogs. The vendor segment names the model's creator, not the host:
// Bedrock's "us.anthropic.claude-opus-5" offering and Anthropic's
// "claude-opus-5" offering both reference ModelClaudeOpus5.
const (
	// Anthropic models.

	ModelClaudeFable52  ModelID = "anthropic/claude-fable-5-2"
	ModelClaudeFable51  ModelID = "anthropic/claude-fable-5-1"
	ModelClaudeFable5   ModelID = "anthropic/claude-fable-5"
	ModelClaudeOpus56   ModelID = "anthropic/claude-opus-5-6"
	ModelClaudeOpus55   ModelID = "anthropic/claude-opus-5-5"
	ModelClaudeOpus5    ModelID = "anthropic/claude-opus-5"
	ModelClaudeOpus48   ModelID = "anthropic/claude-opus-4-8"
	ModelClaudeOpus47   ModelID = "anthropic/claude-opus-4-7"
	ModelClaudeOpus46   ModelID = "anthropic/claude-opus-4-6"
	ModelClaudeOpus45   ModelID = "anthropic/claude-opus-4-5"
	ModelClaudeOpus41   ModelID = "anthropic/claude-opus-4-1"
	ModelClaudeSonnet56 ModelID = "anthropic/claude-sonnet-5-6"
	ModelClaudeSonnet55 ModelID = "anthropic/claude-sonnet-5-5"
	ModelClaudeSonnet5  ModelID = "anthropic/claude-sonnet-5"
	ModelClaudeSonnet46 ModelID = "anthropic/claude-sonnet-4-6"
	ModelClaudeSonnet45 ModelID = "anthropic/claude-sonnet-4-5"
	ModelClaudeHaiku55  ModelID = "anthropic/claude-haiku-5-5"
	ModelClaudeHaiku45  ModelID = "anthropic/claude-haiku-4-5"

	// OpenAI models.

	ModelGPT5          ModelID = "openai/gpt-5"
	ModelGPT5Mini      ModelID = "openai/gpt-5-mini"
	ModelGPT5Nano      ModelID = "openai/gpt-5-nano"
	ModelGPT5_1        ModelID = "openai/gpt-5.1"
	ModelGPT5_2        ModelID = "openai/gpt-5.2"
	ModelGPT5_2Instant ModelID = "openai/gpt-5.2-chat-latest"
	ModelGPT5_2Pro     ModelID = "openai/gpt-5.2-pro"
	ModelGPT5_3Instant ModelID = "openai/gpt-5.3-chat-latest"
	ModelGPT5_4        ModelID = "openai/gpt-5.4"
	ModelGPT5_4Mini    ModelID = "openai/gpt-5.4-mini"
	ModelGPT5_4Nano    ModelID = "openai/gpt-5.4-nano"
	ModelGPT5_5        ModelID = "openai/gpt-5.5"
	ModelGPT5_6Sol     ModelID = "openai/gpt-5.6-sol"
	ModelGPT5_6Terra   ModelID = "openai/gpt-5.6-terra"
	ModelGPT5_6Luna    ModelID = "openai/gpt-5.6-luna"
	ModelGPT6Astra     ModelID = "openai/gpt-6-astra"
	ModelGPT6Sol       ModelID = "openai/gpt-6-sol"
	ModelGPT6Luna      ModelID = "openai/gpt-6-luna"
	ModelGPT6_1Sol     ModelID = "openai/gpt-6.1-sol"
	ModelGPT6_1Terra   ModelID = "openai/gpt-6.1-terra"
	ModelGPT6_2Astra   ModelID = "openai/gpt-6.2-astra"
	ModelGPT6_2Sol     ModelID = "openai/gpt-6.2-sol"
	ModelGPT6_3Astra   ModelID = "openai/gpt-6.3-astra"
	ModelGPT4o         ModelID = "openai/gpt-4o"
	ModelGPT4oMini     ModelID = "openai/gpt-4o-mini"
	ModelGPT4Turbo     ModelID = "openai/gpt-4-turbo"
	ModelGPT35Turbo    ModelID = "openai/gpt-3.5-turbo"
	ModelGPT41         ModelID = "openai/gpt-4.1"
	ModelGPT41Mini     ModelID = "openai/gpt-4.1-mini"
	ModelO1Pro         ModelID = "openai/o1-pro"
	ModelO3            ModelID = "openai/o3"
	ModelO3Pro         ModelID = "openai/o3-pro"
	ModelO4Mini        ModelID = "openai/o4-mini"
	ModelGPTOSS120B    ModelID = "openai/gpt-oss-120b"

	// Open-weight models also hosted by Fireworks.

	ModelGLM53                ModelID = "zai/glm-5.3"
	ModelGLM53Flash           ModelID = "zai/glm-5.3-flash"
	ModelGLM54                ModelID = "zai/glm-5.4"
	ModelMiniMaxM3            ModelID = "minimax/minimax-m3"
	ModelDeepSeekV41Flash     ModelID = "deepseek/deepseek-v4.1-flash"
	ModelDeepSeekV41Flash1017 ModelID = "deepseek/deepseek-v4.1-flash-1017"
	ModelDeepSeekV41Flash1214 ModelID = "deepseek/deepseek-v4.1-flash-1214"
	ModelKimiK3               ModelID = "moonshotai/kimi-k3"
	ModelKimiK31Pro           ModelID = "moonshotai/kimi-k3.1-pro"

	// Google models.

	ModelGeminiHelium        ModelID = "google/gemini-helium"
	ModelGemini4Neon         ModelID = "google/gemini-4-neon"
	ModelGemini4Hydrogen     ModelID = "google/gemini-4-hydrogen"
	ModelGemini4Carbon       ModelID = "google/gemini-4-carbon"
	ModelGemini4Argon        ModelID = "google/gemini-4-argon"
	ModelGemini38Flash       ModelID = "google/gemini-3.8-flash"
	ModelGemini37Flash       ModelID = "google/gemini-3.7-flash"
	ModelGemini36Flash       ModelID = "google/gemini-3.6-flash"
	ModelGemini35Flash       ModelID = "google/gemini-3.5-flash"
	ModelGemini35FlashLite   ModelID = "google/gemini-3.5-flash-lite"
	ModelGemini31ProPreview  ModelID = "google/gemini-3.1-pro-preview"
	ModelGemini31FlashLite   ModelID = "google/gemini-3.1-flash-lite"
	ModelGemini3ProPreview   ModelID = "google/gemini-3-pro-preview"
	ModelGemini3FlashPreview ModelID = "google/gemini-3-flash-preview"
	ModelGemini25Pro         ModelID = "google/gemini-2.5-pro"
	ModelGemini25Flash       ModelID = "google/gemini-2.5-flash"
	ModelGemini25FlashLite   ModelID = "google/gemini-2.5-flash-lite"

	// Meta models.

	// ModelMuseSpark13 identifies Meta's Muse Spark 1.3.
	ModelMuseSpark13 ModelID = "meta/muse-spark-1.3"
	// ModelMuseWonder10 identifies Meta's Muse Wonder.
	ModelMuseWonder10 ModelID = "meta/muse-wonder-1.0"
	// ModelMuseEmber10 identifies Meta's Muse Ember.
	ModelMuseEmber10 ModelID = "meta/muse-ember-1.0"
	// ModelMuseEmber11 identifies Meta's Muse Ember 1.1.
	ModelMuseEmber11 ModelID = "meta/muse-ember-1.1"

	// Models from vendors offered only through Bedrock.

	ModelMistralLarge3 ModelID = "mistral/mistral-large-3"
	ModelNova2Lite     ModelID = "amazon/nova-2-lite"
	ModelErgo10        ModelID = "amazon/ergo-1-0"
	ModelGemma4E2B     ModelID = "google/gemma-4-e2b"
	ModelGemma431B     ModelID = "google/gemma-4-31b"
	ModelGemma426BA4B  ModelID = "google/gemma-4-26b-a4b"
)

// defaultRegistry is the built-in Facts registry.
//
// Sourcing: release dates, knowledge cutoffs, and descriptions come
// from provider announcements and model cards, cross-checked at
// authoring time. Knowledge cutoffs published as a month only are
// normalized to the last day of that month. Corrections flow through
// the lifecycle-sync process, never through code that reads them.
//
// Series discipline: a Series is a NON-BRANCHING succession line. The
// flagship, mini, and nano ladders of one brand are separate series —
// a mini is not the successor of a base model. OpenAI's 5.6 renames
// are mapped onto the lines they succeed (sol ← gpt, terra ← gpt-mini,
// luna ← gpt-nano), matching OpenAI's own recommended replacements.
var defaultRegistry = Registry{
	ModelGPTOSS120B: {
		Publisher: PublisherOpenAI, DisplayName: "GPT OSS 120B", Series: "gpt-oss",
		// Release: https://openai.com/index/introducing-gpt-oss/ (read 2026-11-04).
		// Cutoff: https://developers.openai.com/api/docs/models/gpt-oss-120b (read 2026-11-04).
		Released: MustDate("2025-08-05"), Knowledge: MustDate("2024-06-01"), OpenWeights: true,
		Description: "OpenAI's open-weight reasoning model for agentic and general-purpose tasks.",
	},
	ModelGLM53: {
		Publisher: PublisherZAI, DisplayName: "GLM 5.3", Series: "glm",
		// https://z.ai/blog/glm-5.3 (read 2026-11-04; creator release, not resource creation).
		Released: MustDate("2026-08-14"), OpenWeights: true,
		Description: "Z.ai's open-weight model for coding and long-horizon agentic tasks.",
	},
	ModelGLM53Flash: {
		Publisher: PublisherZAI, DisplayName: "GLM 5.3 Flash", Series: "glm-flash",
		// https://z.ai/blog/glm-5.3-flash (read 2026-11-04).
		Released: MustDate("2026-08-26"), OpenWeights: true,
		Description: "Z.ai's efficient open-weight vision and reasoning model for coding workflows.",
	},
	ModelGLM54: {
		Publisher: PublisherZAI, DisplayName: "GLM 5.4", Series: "glm",
		// https://z.ai/blog/glm-5.4 (read 2026-12-28; announcement 2026-11-23, live on Z.ai's chat and GLM Coding Plan).
		// Weights: https://huggingface.co/zai-org/GLM-5.4 (read 2026-12-28).
		Released: MustDate("2026-11-23"), OpenWeights: true,
		Description: "Z.ai's flagship Loop Transformer model for agentic coding, tool use and long-horizon tasks.",
	},
	ModelMiniMaxM3: {
		Publisher: PublisherMiniMax, DisplayName: "MiniMax M3", Series: "minimax",
		// https://fireworks.ai/models/fireworks/minimax-m3 (read 2026-11-04; model release, not resource creation).
		Released: MustDate("2026-06-01"), OpenWeights: true,
		Description: "MiniMax's open-weight model for coding and agentic workflows.",
	},
	ModelDeepSeekV41Flash: {
		Publisher: PublisherDeepSeek, DisplayName: "DeepSeek V4.1 Flash", Series: "deepseek-flash",
		// https://api-docs.deepseek.com/news/news260910 (read 2026-11-04).
		Released: MustDate("2026-09-10"), OpenWeights: true,
		Description: "DeepSeek's open-weight multimodal model for coding and agentic workflows.",
	},
	ModelDeepSeekV41Flash1017: {
		Publisher: PublisherDeepSeek, DisplayName: "DeepSeek V4.1 Flash 1017", Series: "deepseek-flash",
		// https://api-docs.deepseek.com/news/news261017 (read 2026-11-04).
		Released: MustDate("2026-10-17"), OpenWeights: true,
		Description: "DeepSeek's October 17 update to its open-weight multimodal coding model.",
	},
	ModelDeepSeekV41Flash1214: {
		Publisher: PublisherDeepSeek, DisplayName: "DeepSeek V4.1 Flash 1214", Series: "deepseek-flash",
		// https://api-docs.deepseek.com/news/news261214 (read 2026-12-21; live across web, app and API).
		Released: MustDate("2026-12-14"), OpenWeights: true,
		Description: "DeepSeek's December 14 update to V4.1 Flash, with stronger agent capabilities for long-horizon tasks.",
	},
	ModelKimiK3: {
		Publisher: PublisherMoonshotAI, DisplayName: "Kimi K3", Series: "kimi",
		// https://www.kimi.com/blog/kimi-k3 (read 2026-12-28; published 2026-07-16, "available today on" the Kimi API).
		Released: MustDate("2026-07-16"), OpenWeights: true,
		Description: "Moonshot AI's open-weight multimodal model for coding and agentic tasks.",
	},
	ModelKimiK31Pro: {
		Publisher: PublisherMoonshotAI, DisplayName: "Kimi K3.1 Pro", Series: "kimi-pro",
		// https://www.kimi.com/blog/kimi-k3-1-pro (read 2026-12-28; published 2026-10-24, "available today on" the Kimi API).
		Released: MustDate("2026-10-24"), OpenWeights: true,
		Description: "Moonshot AI's most capable 3T-class open-weight model, post-trained from Kimi K3 for coding, 3D creation and financial research.",
	},
	// ---- Anthropic ----
	ModelClaudeFable52: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Fable 5.2", Series: "claude-fable",
		// Released ("November 9, 2026") and reliable knowledge cutoff ("Jun
		// 2026") per https://platform.claude.com/docs/en/models/fable-5-2/overview
		// (read 2026-11-12).
		Released: MustDate("2026-11-09"), Knowledge: MustDate("2026-06-30"),
		Description: "Claude Fable 5.2 is Anthropic's model for demanding reasoning and long-horizon agentic work.",
	},
	ModelClaudeFable51: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Fable 5.1", Series: "claude-fable",
		// Released and reliable knowledge cutoff ("Jun 2026") per
		// platform.claude.com/docs/en/models/fable-5-1/overview.
		Released: MustDate("2026-09-01"), Knowledge: MustDate("2026-06-30"),
		Description: "Claude Fable 5.1 is Anthropic’s most capable Mythos-class model for demanding reasoning and long-horizon agentic work.",
	},
	ModelClaudeFable5: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Fable 5", Series: "claude-fable",
		// Released and reliable knowledge cutoff ("Jan 2026") per
		// platform.claude.com/docs/en/models/fable-5/overview.
		Released: MustDate("2026-06-09"), Knowledge: MustDate("2026-01-31"),
		Description: "Claude Fable 5 is a Mythos-class model from Anthropic, built for autonomous knowledge work and coding.",
	},
	ModelClaudeOpus56: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 5.6", Series: "claude-opus",
		// Released ("December 21, 2026") and reliable knowledge cutoff ("Oct
		// 2026") per https://platform.claude.com/docs/en/models/opus-5-6/overview
		// (read 2026-12-24).
		Released: MustDate("2026-12-21"), Knowledge: MustDate("2026-10-31"),
		Description: "Claude Opus 5.6 is Anthropic's Opus model for long-running agentic coding and knowledge work.",
	},
	ModelClaudeOpus55: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 5.5", Series: "claude-opus",
		// Released and reliable knowledge cutoff ("Jun 2026") per
		// platform.claude.com/docs/en/models/opus-5-5/overview.
		Released: MustDate("2026-09-22"), Knowledge: MustDate("2026-06-30"),
		Description: "Claude Opus 5.5 is Anthropic's Opus model for long-running agentic coding and knowledge work.",
	},
	ModelClaudeOpus5: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 5", Series: "claude-opus",
		Released: MustDate("2026-07-24"), Knowledge: MustDate("2026-05-31"),
		Description: "Claude Opus 5 is an Anthropic Opus model for demanding reasoning, coding, and long-horizon agentic work.",
	},
	ModelClaudeOpus48: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 4.8", Series: "claude-opus",
		Released: MustDate("2026-05-28"), Knowledge: MustDate("2026-01-31"),
		Description: "Claude Opus 4.8 is an Anthropic Opus model for complex reasoning, coding, and agentic work.",
	},
	ModelClaudeOpus47: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 4.7", Series: "claude-opus",
		// Released per platform.claude.com/docs/en/models/opus-4-7/overview.
		Released: MustDate("2026-04-16"), Knowledge: MustDate("2026-01-31"),
		Description: "Opus 4.7 is the next generation of Anthropic's Opus family, built for long-running, asynchronous agents.",
	},
	ModelClaudeOpus46: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 4.6", Series: "claude-opus",
		// Released per platform.claude.com/docs/en/models/opus-4-6/overview.
		Released: MustDate("2026-02-05"), Knowledge: MustDate("2025-05-31"),
		Description: "Opus 4.6 is an Anthropic Opus model for coding and long-running professional tasks.",
	},
	ModelClaudeOpus45: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 4.5", Series: "claude-opus",
		Released: MustDate("2025-11-24"), Knowledge: MustDate("2025-05-31"),
		Description: "Claude Opus 4.5 is Anthropic’s frontier reasoning model optimized for complex software engineering, agentic workflows, and long-horizon computer use.",
	},
	ModelClaudeOpus41: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Opus 4.1", Series: "claude-opus",
		Released: MustDate("2025-08-05"), Knowledge: MustDate("2025-03-31"),
		Description: "Claude Opus 4.1 is an updated version of Anthropic’s flagship model, offering improved performance in coding, reasoning, and agentic tasks.",
	},
	ModelClaudeSonnet56: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Sonnet 5.6", Series: "claude-sonnet",
		// Released ("December 21, 2026") and reliable knowledge cutoff ("Oct
		// 2026") per https://platform.claude.com/docs/en/models/sonnet-5-6/overview
		// (read 2026-12-25).
		Released: MustDate("2026-12-21"), Knowledge: MustDate("2026-10-31"),
		Description: "Claude Sonnet 5.6 is Anthropic's Sonnet model for well-scoped coding, agent, and enterprise workloads.",
	},
	ModelClaudeSonnet55: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Sonnet 5.5", Series: "claude-sonnet",
		// Released and reliable knowledge cutoff (Jun 2026) per
		// platform.claude.com/docs/en/models/sonnet-5-5/overview.
		Released: MustDate("2026-09-28"), Knowledge: MustDate("2026-06-30"),
		Description: "Claude Sonnet 5.5 is Anthropic's Sonnet-class model for well-scoped everyday work, succeeding Claude Sonnet 5 as a direct upgrade.",
	},
	ModelClaudeSonnet5: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Sonnet 5", Series: "claude-sonnet",
		// Released per platform.claude.com/docs/en/models/sonnet-5/overview.
		Released: MustDate("2026-06-30"), Knowledge: MustDate("2026-01-31"),
		Description: "Sonnet 5 is Anthropic's most capable Sonnet-class model, with frontier performance across coding, agents, and professional work.",
	},
	ModelClaudeSonnet46: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Sonnet 4.6", Series: "claude-sonnet",
		Released: MustDate("2026-02-17"), Knowledge: MustDate("2025-08-31"),
		Description: "Sonnet 4.6 is an Anthropic Sonnet-class model with frontier performance across coding, agents, and professional work.",
	},
	ModelClaudeSonnet45: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Sonnet 4.5", Series: "claude-sonnet",
		// Reliable knowledge cutoff Jan 2025; training data cutoff is Jul 2025.
		Released: MustDate("2025-09-29"), Knowledge: MustDate("2025-01-31"),
		Description: "Claude Sonnet 4.5 is an Anthropic Sonnet model optimized for real-world agents and coding workflows.",
	},
	ModelClaudeHaiku55: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Haiku 5.5", Series: "claude-haiku",
		// Released and reliable knowledge cutoff (Jun 2026) per
		// platform.claude.com/docs/en/models/haiku-5-5/overview.
		Released: MustDate("2026-10-07"), Knowledge: MustDate("2026-06-30"),
		Description: "Claude Haiku 5.5 is Anthropic's fastest model, built for high-volume, latency-sensitive work such as classification, routing, extraction, and subagent tasks.",
	},
	ModelClaudeHaiku45: {
		Publisher:   PublisherAnthropic,
		DisplayName: "Claude Haiku 4.5", Series: "claude-haiku",
		Released: MustDate("2025-10-15"), Knowledge: MustDate("2025-02-28"),
		Description: "Claude Haiku 4.5 is Anthropic’s fastest and most efficient model, delivering near-frontier intelligence at a fraction of the cost and latency of larger Claude models.",
	},

	// ---- OpenAI ----
	//
	// The flagship line runs gpt-3.5-turbo → gpt-4-turbo → gpt-4o →
	// gpt-4.1 → gpt-5 → 5.1 → 5.2 → 5.4 → 5.5 → gpt-5.6-sol → gpt-6-astra → gpt-6.2-astra → gpt-6.3-astra; the -mini
	// ladder runs through gpt-5.6-terra, gpt-6-sol and gpt-6.1-sol to gpt-6.2-sol, the -nano
	// ladder through gpt-5.6-luna to gpt-6-luna, and gpt-6.1-terra starts the
	// gpt-terra line. GPT-6 moved "Sol" down a tier:
	// Astra is the flagship, so gpt-6-sol succeeds the mid tier, not gpt-5.6-sol.
	// The chat-tuned "instant" models and the pro models are their own lines.
	ModelGPT5: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5", Series: "gpt",
		Released: MustDate("2025-08-07"), Knowledge: MustDate("2024-09-30"),
		Description: "GPT-5 is an OpenAI reasoning model offering major improvements in reasoning, code quality, and user experience.",
	},
	ModelGPT5Mini: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5 Mini", Series: "gpt-mini",
		Released: MustDate("2025-08-07"), Knowledge: MustDate("2024-05-31"),
		Description: "GPT-5 Mini is a compact version of GPT-5, designed to handle lighter-weight reasoning tasks. It provides the same instruction-following and safety-tuning benefits as GPT-5, but with reduced latency and cost.",
	},
	ModelGPT5Nano: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5 Nano", Series: "gpt-nano",
		Released: MustDate("2025-08-07"), Knowledge: MustDate("2024-05-31"),
		Description: "GPT-5-Nano is the smallest and fastest variant in the GPT-5 system, optimized for developer tools, rapid interactions, and ultra-low latency environments.",
	},
	ModelGPT5_1: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.1", Series: "gpt",
		Released: MustDate("2025-11-13"), Knowledge: MustDate("2024-09-30"),
		Description: "GPT-5.1 is a frontier-grade model in the GPT-5 series, offering stronger general-purpose reasoning, improved instruction adherence, and a more natural conversational style compared to GPT-5.",
	},
	ModelGPT5_2: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.2", Series: "gpt",
		Released: MustDate("2025-12-11"), Knowledge: MustDate("2025-08-31"),
		Description: "GPT-5.2 is a frontier-grade model in the GPT-5 series, offering stronger agentic and long context performance compared to GPT-5.1.",
	},
	ModelGPT5_2Instant: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.2 Instant", Series: "gpt-chat",
		Released: MustDate("2025-12-11"), Knowledge: MustDate("2025-08-31"),
		Description: "GPT-5.2 Chat (AKA Instant) is the fast, lightweight member of the 5.2 family, optimized for low-latency chat while retaining strong general intelligence.",
	},
	ModelGPT5_2Pro: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.2 Pro", Series: "gpt-pro",
		Released: MustDate("2025-12-11"), Knowledge: MustDate("2025-08-31"),
		Description: "GPT-5.2 Pro is the pro variant of GPT-5.2, offering major improvements in agentic coding and long context performance over GPT-5 Pro.",
	},
	ModelGPT5_3Instant: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.3 Instant", Series: "gpt-chat",
		Released: MustDate("2026-03-03"), Knowledge: MustDate("2025-08-31"),
	},
	ModelGPT5_4: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.4", Series: "gpt",
		Released: MustDate("2026-03-05"), Knowledge: MustDate("2025-08-31"),
		Description: "GPT-5.4 is an OpenAI frontier model unifying the Codex and GPT lines into a single system.",
	},
	ModelGPT5_4Mini: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.4 Mini", Series: "gpt-mini",
		Released: MustDate("2026-03-17"), Knowledge: MustDate("2025-08-31"),
		Description: "GPT-5.4 mini brings the core capabilities of GPT-5.4 to a faster, more efficient model optimized for high-throughput workloads.",
	},
	ModelGPT5_4Nano: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.4 Nano", Series: "gpt-nano",
		Released: MustDate("2026-03-17"), Knowledge: MustDate("2025-08-31"),
		Description: "GPT-5.4 nano is the most lightweight and cost-efficient variant of the GPT-5.4 family, optimized for speed-critical and high-volume tasks.",
	},
	ModelGPT5_5: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.5", Series: "gpt",
		// Released is the first ship date anywhere: ChatGPT and Codex on
		// Apr 23, 2026 (learn.chatgpt.com/docs/changelog). The API followed on
		// Apr 24 (developers.openai.com/api/docs/changelog); that date is the
		// OpenAI offering's Available, not Released.
		Released: MustDate("2026-04-23"), Knowledge: MustDate("2025-12-01"),
		Description: "GPT-5.5 is OpenAI’s frontier model designed for complex professional workloads, building on GPT-5.4 with stronger reasoning, higher reliability, and improved token efficiency on hard tasks.",
	},
	ModelGPT5_6Sol: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.6 Sol", Series: "gpt",
		Released: MustDate("2026-07-09"), Knowledge: MustDate("2026-02-16"),
		Description: "GPT-5.6 Sol is the flagship model in OpenAI's GPT-5.6 series.",
	},
	ModelGPT5_6Terra: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.6 Terra", Series: "gpt-mini",
		Released: MustDate("2026-07-09"), Knowledge: MustDate("2026-02-16"),
		Description: "GPT-5.6 Terra is a balanced model in OpenAI's GPT-5.6 series, positioned between the flagship Sol tier and the cost-efficient Luna tier.",
	},
	ModelGPT5_6Luna: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-5.6 Luna", Series: "gpt-nano",
		Released: MustDate("2026-07-09"), Knowledge: MustDate("2026-02-16"),
		Description: "GPT-5.6 Luna is a fast, cost-efficient model in OpenAI's GPT-5.6 series.",
	},
	// Announcement: https://openai.com/index/gpt-6-astra/
	// Cutoff: https://developers.openai.com/api/docs/models/gpt-6-astra
	ModelGPT6Astra: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6 Astra", Series: "gpt",
		Released: MustDate("2026-09-03"), Knowledge: MustDate("2026-04-30"),
		Description: "GPT-6 Astra is OpenAI's flagship model for complex reasoning, coding, and long-running professional work.",
	},
	// Released per developers.openai.com/api/docs/changelog (Sep 22);
	// cutoffs per developers.openai.com/api/docs/models/<id>.
	ModelGPT6Sol: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6 Sol", Series: "gpt-mini",
		Released: MustDate("2026-09-22"), Knowledge: MustDate("2026-04-20"),
		Description: "GPT-6 Sol is OpenAI's mid-tier GPT-6 model, built for complex coding and agentic workflows.",
	},
	ModelGPT6Luna: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6 Luna", Series: "gpt-nano",
		Released: MustDate("2026-09-22"), Knowledge: MustDate("2026-05-18"),
		Description: "GPT-6 Luna is OpenAI's most efficient GPT-6 model, for focused, high-volume tasks.",
	},
	// Released per developers.openai.com/api/docs/changelog (Sep 29);
	// cutoff per developers.openai.com/api/docs/models/gpt-6.1-sol.
	ModelGPT6_1Sol: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6.1 Sol", Series: "gpt-mini",
		Released: MustDate("2026-09-29"), Knowledge: MustDate("2026-04-30"),
		Description: "GPT-6.1 Sol is OpenAI's upgraded mid-tier GPT-6 model, delivering near-Astra performance at a lower cost for complex coding, computer use, and professional work.",
	},
	// Released per developers.openai.com/api/docs/changelog (Oct 26);
	// cutoff per developers.openai.com/api/docs/models/gpt-6.1-terra.
	// GPT-6.1 Terra is a new tier between Sol and Luna. OpenAI's GPT-6 guide
	// lists it as a migration path from GPT-5.6 Terra, but gpt-mini already
	// continues from gpt-5.6-terra to the Sol line, so Terra starts its own
	// series rather than branching gpt-mini or succeeding gpt-6.1-sol.
	ModelGPT6_1Terra: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6.1 Terra", Series: "gpt-terra",
		Released: MustDate("2026-10-26"), Knowledge: MustDate("2026-06-01"),
		Description: "GPT-6.1 Terra is OpenAI's fast, efficient GPT-6 model for visual reasoning, precise computer use, and clear, natural writing.",
	},
	// Released per https://developers.openai.com/api/docs/changelog (Nov 17,
	// 2026; read 2026-11-18). Cutoffs per
	// https://developers.openai.com/api/docs/models/gpt-6.2-astra and
	// https://developers.openai.com/api/docs/models/gpt-6.2-sol (read 2026-11-18).
	// Astra continues the flagship gpt line after gpt-6-astra; Sol continues
	// gpt-mini after gpt-6.1-sol.
	ModelGPT6_2Astra: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6.2 Astra", Series: "gpt",
		Released: MustDate("2026-11-17"), Knowledge: MustDate("2026-05-18"),
		Description: "GPT-6.2 Astra is OpenAI's most capable model for demanding reasoning, coding, and long-running projects, from start to finish.",
	},
	ModelGPT6_2Sol: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6.2 Sol", Series: "gpt-mini",
		Released: MustDate("2026-11-17"), Knowledge: MustDate("2026-06-01"),
		Description: "GPT-6.2 Sol is OpenAI's go-to model for everyday work, from coding to powering agents at scale.",
	},
	// Released per https://developers.openai.com/api/docs/changelog (Dec 11,
	// 2026, the API launch; read 2026-12-14). Cutoff ("May 18, 2026") per
	// https://developers.openai.com/api/docs/models/gpt-6.3-astra (read 2026-12-14).
	// Continues the flagship gpt line after gpt-6.2-astra.
	ModelGPT6_3Astra: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-6.3 Astra", Series: "gpt",
		Released: MustDate("2026-12-11"), Knowledge: MustDate("2026-05-18"),
		Description: "GPT-6.3 Astra is OpenAI's flagship reasoning model for complex coding, visual design, and research.",
	},
	ModelGPT4o: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-4o", Series: "gpt",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2024-05-13"), Knowledge: MustDate("2023-10-01"),
		Description: "GPT-4o (\"o\" for \"omni\") is an OpenAI multimodal model supporting both text and image inputs with text outputs.",
	},
	ModelGPT4oMini: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-4o Mini", Series: "gpt-mini",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2024-07-18"), Knowledge: MustDate("2023-10-01"),
		Description: "GPT-4o mini is a small, low-cost successor to GPT-4o, supporting both text and image inputs with text outputs.",
	},
	ModelGPT4Turbo: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-4 Turbo", Series: "gpt",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		// Released per developers.openai.com/api/docs/changelog (Apr 9, 2024):
		// GPT-4 Turbo GA. The Nov 6, 2023 release was the gpt-4-1106-preview ID.
		Released: MustDate("2024-04-09"), Knowledge: MustDate("2023-12-01"),
		Description: "The latest GPT-4 Turbo model with vision capabilities. Vision requests can now use JSON mode and function calling.",
	},
	ModelGPT35Turbo: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-3.5 Turbo", Series: "gpt",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2023-03-01"), Knowledge: MustDate("2021-09-01"),
		Description: "GPT-3.5 Turbo is OpenAI's fastest model. It can understand and generate natural language or code, and is optimized for chat and traditional completion tasks.",
	},
	ModelGPT41: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-4.1", Series: "gpt",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2025-04-14"), Knowledge: MustDate("2024-06-01"),
		Description: "GPT-4.1 is a flagship large language model optimized for advanced instruction following, real-world software engineering, and long-context reasoning.",
	},
	ModelGPT41Mini: {
		Publisher:   PublisherOpenAI,
		DisplayName: "GPT-4.1 Mini", Series: "gpt-mini",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2025-04-14"), Knowledge: MustDate("2024-06-01"),
		Description: "GPT-4.1 Mini is a mid-sized model delivering performance competitive with GPT-4o at substantially lower latency and cost.",
	},
	ModelO1Pro: {
		Publisher:   PublisherOpenAI,
		DisplayName: "o1-pro", Series: "gpt-pro",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2025-03-19"), Knowledge: MustDate("2023-10-01"),
		Description: "The o1 series of models are trained with reinforcement learning to think before they answer and perform complex reasoning.",
	},
	ModelO3: {
		Publisher:   PublisherOpenAI,
		DisplayName: "o3", Series: "o",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2025-04-16"), Knowledge: MustDate("2024-06-01"),
		Description: "o3 is a well-rounded and powerful model across domains. It sets a new standard for math, science, coding, and visual reasoning tasks. It also excels at technical writing and instruction-following.",
	},
	ModelO3Pro: {
		Publisher:   PublisherOpenAI,
		DisplayName: "o3-pro", Series: "gpt-pro",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2025-06-10"), Knowledge: MustDate("2024-06-01"),
		Description: "The o-series of models are trained with reinforcement learning to think before they answer and perform complex reasoning.",
	},
	ModelO4Mini: {
		Publisher:   PublisherOpenAI,
		DisplayName: "o4-mini", Series: "o-mini",
		// Knowledge cutoff (exact day) per developers.openai.com/api/docs/models.
		Released: MustDate("2025-04-16"), Knowledge: MustDate("2024-06-01"),
		Description: "OpenAI o4-mini is a compact reasoning model in the o-series, optimized for fast, cost-efficient performance while retaining strong multimodal and agentic capabilities.",
	},

	// ---- Meta ----
	// https://research.meta.ai/blog/introducing-muse-spark-1-3
	ModelMuseSpark13: {
		Publisher:   PublisherMeta,
		DisplayName: "Muse Spark 1.3", Series: "muse-spark",
		Released: MustDate("2026-09-02"),
		// No knowledge cutoff published in the Meta Model API docs.
		Description: "Muse Spark 1.3 is Meta's model for coding, long-context reasoning, and multi-step agentic workflows.",
	},
	// https://research.meta.ai/blog/muse-wonder (read 2026-11-05): posted
	// 2026-10-12, "available today through the Meta Model API".
	ModelMuseWonder10: {
		Publisher:   PublisherMeta,
		DisplayName: "Muse Wonder", Series: "muse-wonder",
		Released: MustDate("2026-10-12"),
		// No knowledge cutoff published in the Meta Model API docs.
		Description: "Muse Wonder is Meta's most capable model, built for complex software engineering and long-horizon agentic work.",
	},
	// https://research.meta.ai/blog/muse-ember (read 2026-11-12): posted
	// 2026-11-09, "available today on the Meta Model API".
	ModelMuseEmber10: {
		Publisher:   PublisherMeta,
		DisplayName: "Muse Ember", Series: "muse-ember",
		Released: MustDate("2026-11-09"),
		// No knowledge cutoff published in the Meta Model API docs.
		Description: "Muse Ember is the efficient execution model in the Muse family, built for high-volume, repeated work.",
	},
	// https://research.meta.ai/blog/muse-ember-1-1 (read 2026-12-14): posted
	// 2026-12-08, "available today on Muse Code and the Meta Model API".
	ModelMuseEmber11: {
		Publisher:   PublisherMeta,
		DisplayName: "Muse Ember 1.1", Series: "muse-ember",
		Released: MustDate("2026-12-08"),
		// No knowledge cutoff published in the Meta Model API docs.
		Description: "Muse Ember 1.1 is the latest version of Muse Ember, Meta's efficient execution model for high-volume, repeated work, with improved agentic task completion, coding subtasks, and document and image understanding.",
	},

	// ---- Google ----
	ModelGeminiHelium: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini Helium", Series: "gemini-flash",
		// In the Flash series after Gemini 4 Hydrogen: the changelog calls it
		// "Succeeding gemini-4-hydrogen". gemini-helium became generally
		// available on 2026-12-18 per
		// https://ai.google.dev/gemini-api/docs/changelog (read 2026-12-21),
		// its first mention. Knowledge cutoff "March 2026" per
		// https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/helium
		// (read 2026-12-28); the Gemini API's pages give none.
		Released:    MustDate("2026-12-18"),
		Knowledge:   MustDate("2026-03-31"),
		Description: "Gemini Helium delivers best-in-class intelligence with speed and efficiency for high-volume workloads, parallel subagents, and complex everyday tasks, featuring a unified 1M-token context window, five configurable thinking levels, and automatic video processing by default.",
	},
	ModelGemini4Neon: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 4 Neon", Series: "gemini-neon",
		// Its own Series: Google sells it "between Gemini 4 Hydrogen and
		// Gemini 4 Carbon", not as either's successor
		// (https://ai.google.dev/gemini-api/docs/whats-new-gemini-4-neon, read
		// 2026-11-23). gemini-4-neon became generally available on 2026-11-18
		// per https://ai.google.dev/gemini-api/docs/changelog (read 2026-11-23),
		// its first mention. Knowledge cutoff date "March 2026" per
		// https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-neon
		// (read 2026-11-30); the Gemini API's pages give none.
		Released:    MustDate("2026-11-18"),
		Knowledge:   MustDate("2026-03-31"),
		Description: "Gemini 4 Neon brings frontier-level intelligence with fast end-to-end task completion across complex software engineering, knowledge work, and science workflows, featuring a unified 1M-token context window and long decode up to 1M tokens.",
	},
	ModelGemini4Hydrogen: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 4 Hydrogen", Series: "gemini-flash",
		// In the Flash series after Gemini 3.8 Flash: Google calls it the
		// "Recommended upgrade from Gemini 3.8 Flash" with a "Migrate from
		// Gemini 3.8 Flash" guide, and the models page now calls 3.8 Flash
		// "Our previous-generation Flash model"
		// (https://ai.google.dev/gemini-api/docs/whats-new-gemini-4-hydrogen and
		// https://ai.google.dev/gemini-api/docs/models, read 2026-11-16).
		// gemini-4-hydrogen became generally available on 2026-11-12 per
		// https://ai.google.dev/gemini-api/docs/changelog (read 2026-11-16), its
		// first mention. Knowledge cutoff date "March 2026" per
		// https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-hydrogen
		// (read 2026-11-30); the Gemini API's pages give none.
		Released:    MustDate("2026-11-12"),
		Knowledge:   MustDate("2026-03-31"),
		Description: "Gemini 4 Hydrogen brings cutting-edge intelligence to everyone, with speed and efficiency for everyday coding and agentic workflows, featuring a unified 1M-token context window and long decode up to 1M tokens.",
	},
	ModelGemini4Carbon: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 4 Carbon", Series: "gemini-carbon",
		// Its own Series: Google sells it beside Gemini 4 Argon, not as its
		// successor. The models page describes Argon's "lower token spend
		// per turn compared to Gemini 4 Carbon", and the deprecations page
		// lists both with no shutdown date or replacement
		// (https://ai.google.dev/gemini-api/docs/models and
		// https://ai.google.dev/gemini-api/docs/deprecations, read 2026-11-12).
		// gemini-4-carbon became generally available on 2026-11-10 per
		// https://ai.google.dev/gemini-api/docs/changelog (read 2026-11-12), its
		// first mention. Knowledge cutoff date "March 2026" per
		// https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-carbon
		// (read 2026-11-30); the Gemini API's pages give none.
		Released:    MustDate("2026-11-10"),
		Knowledge:   MustDate("2026-03-31"),
		Description: "Gemini 4 Carbon is Google's strongest reasoning model, built for sustained agentic workflows across complex software engineering, multimodal knowledge work, scientific reasoning, and cybersecurity defense.",
	},
	ModelGemini4Argon: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 4 Argon", Series: "gemini-pro",
		// Announced 2026-09-30 for a staged rollout; gemini-4-argon became
		// generally available on 2026-10-13 per the Gemini API changelog.
		// Knowledge cutoff "March 2026" per the DeepMind model card.
		Released: MustDate("2026-10-13"), Knowledge: MustDate("2026-03-31"),
		Description: "Gemini 4 Argon is Google's flagship reasoning model, built for complex software engineering, math and science problems, and autonomous multi-step agents.",
	},
	ModelGemini38Flash: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.8 Flash", Series: "gemini-flash",
		// Released 2026-09-02 per the Gemini API changelog and deprecations
		// page. Knowledge cutoff "March 2026" per the DeepMind model card.
		Released: MustDate("2026-09-02"), Knowledge: MustDate("2026-03-31"),
		Description: "Gemini 3.8 Flash is Google's most intelligent Flash model, built for long-horizon software engineering, autonomous agents, and complex enterprise workflows.",
	},
	ModelGemini37Flash: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.7 Flash", Series: "gemini-flash",
		// Google publishes "Latest update: August 2026" without a day;
		// 2026-08-13 is the public listing date. Knowledge cutoff "March 2026"
		// per deepmind.google/models/model-cards/gemini-3-7-flash.
		Released: MustDate("2026-08-13"), Knowledge: MustDate("2026-03-31"),
		Description: "Gemini 3.7 Flash is a multimodal model from Google for fast agentic workflows, coding, and complex multi-step reasoning.",
	},
	ModelGemini36Flash: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.6 Flash", Series: "gemini-flash",
		Released: MustDate("2026-07-21"), Knowledge: MustDate("2026-03-31"),
		Description: "Gemini 3.6 Flash is a high-efficiency model from Google for coding, agentic workflows, and web and app development.",
	},
	ModelGemini35Flash: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.5 Flash", Series: "gemini-flash",
		Released: MustDate("2026-05-19"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 3.5 Flash is Google's high-efficiency multimodal model, bringing near-Pro level coding and reasoning at Flash-tier cost and speed.",
	},
	ModelGemini35FlashLite: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.5 Flash-Lite", Series: "gemini-flash-lite",
		Released: MustDate("2026-07-21"), Knowledge: MustDate("2026-03-31"),
		Description: "Gemini 3.5 Flash Lite is a high-efficiency model from Google with upgraded agentic capabilities. It is suited for subagents that execute focused tasks within complex, multi-agent workflows.",
	},
	ModelGemini31FlashLite: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.1 Flash-Lite", Series: "gemini-flash-lite",
		// gemini-3.1-flash-lite became callable on 2026-05-07 per
		// ai.google.dev/gemini-api/docs/changelog. The 2026-03-03 preview
		// shipped under its own ID (gemini-3.1-flash-lite-preview).
		// Knowledge "Jan 2025" per ai.google.dev/gemini-api/docs/gemini-3.
		Released: MustDate("2026-05-07"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 3.1 Flash-Lite is a low-latency, cost-effective multimodal model optimized for high-frequency, lightweight tasks.",
	},
	ModelGemini31ProPreview: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3.1 Pro Preview", Series: "gemini-pro",
		Released: MustDate("2026-02-19"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 3.1 Pro Preview is Google’s frontier reasoning model, delivering enhanced software engineering performance, improved agentic reliability, and more efficient token usage across complex workflows.",
	},
	ModelGemini3ProPreview: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3 Pro Preview", Series: "gemini-pro",
		Released: MustDate("2025-11-18"), Knowledge: MustDate("2025-01-31"),
	},
	ModelGemini3FlashPreview: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 3 Flash Preview", Series: "gemini-flash",
		Released: MustDate("2025-12-17"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 3 Flash Preview is a high speed, high value thinking model designed for agentic workflows, multi turn chat, and coding assistance.",
	},
	ModelGemini25Pro: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 2.5 Pro", Series: "gemini-pro",
		Released: MustDate("2025-06-17"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 2.5 Pro is Google’s state-of-the-art AI model designed for advanced reasoning, coding, mathematics, and scientific tasks.",
	},
	ModelGemini25Flash: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 2.5 Flash", Series: "gemini-flash",
		Released: MustDate("2025-06-17"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 2.5 Flash is Google's state-of-the-art workhorse model, specifically designed for advanced reasoning, coding, mathematics, and scientific tasks.",
	},
	ModelGemini25FlashLite: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemini 2.5 Flash-Lite", Series: "gemini-flash-lite",
		// GA on 2025-07-22 per Google's deprecations table; 2025-06-17 was the preview.
		Released: MustDate("2025-07-22"), Knowledge: MustDate("2025-01-31"),
		Description: "Gemini 2.5 Flash-Lite is a lightweight reasoning model in the Gemini 2.5 family, optimized for ultra-low latency and cost efficiency.",
	},

	// ---- Bedrock-only vendors ----
	ModelMistralLarge3: {
		Publisher:   PublisherMistral,
		DisplayName: "Mistral Large 3", Series: "mistral-large",
		Released: MustDate("2025-12-02"), Knowledge: MustDate("2025-01-31"),
		OpenWeights: true,
		Description: "Mistral Large 3 2512 is Mistral’s most capable model to date, featuring a sparse mixture-of-experts architecture with 41B active parameters (675B total), and released under the Apache 2.0 license.",
	},
	ModelNova2Lite: {
		Publisher:   PublisherAmazon,
		DisplayName: "Amazon Nova 2 Lite", Series: "nova-lite",
		// Knowledge cutoff ("Oct 2025") per Amazon's Bedrock model card,
		// docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.html.
		Released:    MustDate("2025-12-02"),
		Knowledge:   MustDate("2025-10-31"),
		Description: "Nova 2 Lite is a fast, cost-effective reasoning model for everyday workloads that can process text, images, and videos to generate text.",
	},
	ModelErgo10: {
		Publisher:   PublisherAmazon,
		DisplayName: "Amazon Ergo-1.0", Series: "ergo",
		// Model launch date (December 1, 2026) and knowledge cutoff (May 2026)
		// from https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.md
		// (read 2026-12-07).
		Released:    MustDate("2026-12-01"),
		Knowledge:   MustDate("2026-05-31"),
		OpenWeights: true,
		Description: "Amazon Ergo-1.0 is Amazon's fast, cost-effective frontier open-weight reasoning model for software engineering and agentic workflows.",
	},
	ModelGemma4E2B: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemma 4 E2B", Series: "gemma-e2b",
		// Released 2026-03-31 per https://ai.google.dev/gemma/docs/releases
		// (read 2026-11-04), also Bedrock's launch day.
		Released: MustDate("2026-03-31"), OpenWeights: true,
	},
	ModelGemma431B: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemma 4 31B", Series: "gemma-31b",
		// Released 2026-03-31 per https://ai.google.dev/gemma/docs/releases
		// (read 2026-11-04), also Bedrock's launch day.
		Released: MustDate("2026-03-31"), OpenWeights: true,
		Description: "Gemma 4 31B Instruct is Google DeepMind's 30.7B dense multimodal model supporting text and image input with text output.",
	},
	ModelGemma426BA4B: {
		Publisher:   PublisherGoogle,
		DisplayName: "Gemma 4 26B A4B", Series: "gemma-26b-a4b",
		// Released 2026-03-31 per https://ai.google.dev/gemma/docs/releases
		// (read 2026-11-04), also Bedrock's launch day.
		Released: MustDate("2026-03-31"), OpenWeights: true,
		Description: "Gemma 4 26B A4B IT is an instruction-tuned Mixture-of-Experts (MoE) model from Google DeepMind.",
	},
}
