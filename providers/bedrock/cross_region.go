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

import "strings"

const globalProfileRegion = "global"

// IsModelAllowedFromRegion reports whether invoking modelID from awsRegion
// crosses a Bedrock inference-profile geography boundary.
//
// Bedrock geo inference profiles (us./eu./au./jp.) only accept source regions
// in the same geography. The "global." profile is unrestricted, and bare
// model IDs (no profile prefix) defer to AWS in-region availability. This
// function returns false only for the cross-geography case — e.g. "eu.*"
// invoked from us-east-1, or "jp.*" invoked from eu-west-1.
//
// Unknown regions and regions that AWS lists as global-only (no Geo profile
// at all, e.g. me-central-1, sa-east-1) cause any prefixed call other than
// "global." to be rejected — the SDK has no way to know whether AWS would
// route the call, so we err on the side of failing fast rather than letting
// the request reach AWS just to be rejected there.
//
// Models registered with a per-family profile resolver use their published
// availability table instead of the shared source-region mapping.
//
// Examples:
//
//	IsModelAllowedFromRegion("eu.anthropic.claude-sonnet-4-6", "us-east-1") → false
//	IsModelAllowedFromRegion("us.anthropic.claude-sonnet-4-6", "us-east-1") → true
//	IsModelAllowedFromRegion("us.anthropic.claude-sonnet-4-6", "ca-central-1") → true
//	IsModelAllowedFromRegion("jp.anthropic.claude-sonnet-4-5-…", "ap-northeast-1") → true
//	IsModelAllowedFromRegion("au.anthropic.claude-opus-5", "ap-southeast-6") → false
//	IsModelAllowedFromRegion("global.anthropic.claude-opus-4-6-v1", "me-central-1") → true
//	IsModelAllowedFromRegion("anthropic.claude-sonnet-4-6", "us-east-1") → true (bare)
func IsModelAllowedFromRegion(modelID, awsRegion string) bool {
	if !hasRegionPrefix(modelID) {
		return true
	}

	prefix, _, _ := strings.Cut(modelID, ".")
	if prefix == globalProfileRegion {
		return true
	}

	if resolver, ok := profileRegionResolverFor(modelID); ok {
		profile, known := resolver(awsRegion)

		return known && prefix == profile
	}

	return prefix == sourceRegionGeoPrefix(awsRegion)
}

// claudeFable51ProfileRegions maps every published source region to its
// preferred profile. Fable 5.1 publishes only US and global profiles: the
// US geo covers the US and Canada regions, and every other published
// commercial region is global-only. GovCloud (us-gov-*) is intentionally
// omitted, so bare and geo-prefixed calls from it fail fast rather than
// reaching AWS.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5-1.html
var claudeFable51ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeFable52ProfileRegions maps every published source region to its
// preferred profile. Fable 5.2 publishes only US and global profiles, with
// the same source regions as Fable 5.1: the US geo covers the US and Canada
// regions, and every other published commercial region is global-only.
// GovCloud (us-gov-*) is intentionally omitted, as us-gov is not an offered
// region.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-fable-5-2.html
// (read 2026-11-12).
var claudeFable52ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeOpus56ProfileRegions maps every published source region to its
// preferred profile. Opus 5.6 publishes only US and global profiles: the US
// geo covers the US and Canada regions, and every other published commercial
// region is global-only. GovCloud (us-gov-*) is intentionally omitted, as
// us-gov is not an offered region.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5-6.html
// (read 2026-12-24).
var claudeOpus56ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeSonnet56ProfileRegions maps every published source region to its
// preferred profile. Sonnet 5.6 publishes US, India and global profiles: the
// US geo covers the US and Canada regions. India (in.) is not an offered
// region, so Mumbai and Hyderabad route to global, like every other published
// commercial region. The card's region table marks GovCloud (us-gov-*) as
// geo-capable but names no profile for it, and us-gov is not an offered
// region either, so it is omitted.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-6.html
// (read 2026-12-25).
var claudeSonnet56ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeSonnet55ProfileRegions maps every published source region to its
// preferred profile. Sonnet 5.5 publishes US, EU, AU, JP, and global profiles:
// the US geo covers the US and Canada regions, the EU geo the EU regions, AU
// covers Sydney/Melbourne, and JP Tokyo/Osaka. Other published commercial
// regions use global. The card's CA profile is not an offered region, so
// Canada stays on US. GovCloud (us-gov-*) is intentionally omitted, so bare
// and geo-prefixed calls from it fail fast rather than reaching AWS.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html
// (JP source regions read 2026-12-21).
var claudeSonnet55ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": "eu",
	"eu-central-2": "eu",
	"eu-north-1":   "eu",
	"eu-south-1":   "eu",
	"eu-south-2":   "eu",
	"eu-west-1":    "eu",
	"eu-west-2":    "eu",
	"eu-west-3":    "eu",

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": "jp",
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": "jp",
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": "au",
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": "au",
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeOpus5ProfileRegions maps every published source region to its
// preferred profile. Opus 5 publishes US, EU, AU, and global profiles, with
// AU limited to Sydney and Melbourne. Other published commercial regions use
// global.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5.html
var claudeOpus5ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": "eu",
	"eu-central-2": "eu",
	"eu-north-1":   "eu",
	"eu-south-1":   "eu",
	"eu-south-2":   "eu",
	"eu-west-1":    "eu",
	"eu-west-2":    "eu",
	"eu-west-3":    "eu",

	"ap-southeast-2": "au",
	"ap-southeast-4": "au",

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeHaiku55ProfileRegions maps every published source region to its
// preferred profile. Haiku 5.5 publishes US, EU, AU, JP, and global profiles
// with the same source regions as Opus 5.5: JP covers Tokyo and Osaka, AU
// Sydney and Melbourne, and other published commercial regions use global.
// GovCloud (us-gov-*) is intentionally omitted.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html
var claudeHaiku55ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": "eu",
	"eu-central-2": "eu",
	"eu-north-1":   "eu",
	"eu-south-1":   "eu",
	"eu-south-2":   "eu",
	"eu-west-1":    "eu",
	"eu-west-2":    "eu",
	"eu-west-3":    "eu",

	"ap-southeast-2": "au",
	"ap-southeast-4": "au",

	"ap-northeast-1": "jp",
	"ap-northeast-3": "jp",

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// claudeOpus55ProfileRegions maps every published source region to its
// preferred profile. Opus 5.5 publishes US, EU, AU, JP, and global profiles;
// JP covers Tokyo and Osaka and AU is limited to Sydney and Melbourne. Other
// published commercial regions use global.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-opus-5-5.html
var claudeOpus55ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": "eu",
	"eu-central-2": "eu",
	"eu-north-1":   "eu",
	"eu-south-1":   "eu",
	"eu-south-2":   "eu",
	"eu-west-1":    "eu",
	"eu-west-2":    "eu",
	"eu-west-3":    "eu",

	"ap-southeast-2": "au",
	"ap-southeast-4": "au",

	"ap-northeast-1": "jp",
	"ap-northeast-3": "jp",

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

func claudeOpus5ProfileRegion(awsRegion string) (string, bool) {
	profileRegion, ok := claudeOpus5ProfileRegions[awsRegion]

	return profileRegion, ok
}

// sourceRegionGeoPrefix returns the geo-inference-profile prefix that AWS
// accepts when calling from awsRegion (e.g. "us-east-1" → "us",
// "ap-northeast-1" → "jp", "ap-southeast-2" → "au"). Returns "" for regions
// that have no Geo profile assignment (global-only) or that the SDK does not
// recognise.
//
// Source: per-model regional availability tables on the Anthropic Claude
// model cards in the Bedrock user guide. As of 2026-05 every Claude model
// uses the same source-region → geo assignments, so a single table is enough.
func sourceRegionGeoPrefix(awsRegion string) string {
	// Regions where the geo doesn't match the AWS region prefix —
	// Canada is part of the US Geo, ap-northeast-* maps to JP, and a
	// subset of ap-southeast-* maps to AU.
	switch awsRegion {
	case "ca-central-1", "ca-west-1":
		return "us"
	case "ap-northeast-1", "ap-northeast-3":
		return "jp"
	case "ap-southeast-2", "ap-southeast-4", "ap-southeast-6":
		return "au"
	}

	// us-* (incl. us-gov-*) and eu-* line up with their region prefix.
	idx := strings.IndexByte(awsRegion, '-')
	if idx <= 0 {
		return ""
	}

	switch awsRegion[:idx] {
	case "us", "eu":
		return awsRegion[:idx]
	}

	// Everything else is global-only as far as Claude on Bedrock is
	// concerned (ap-east-2, ap-northeast-2, ap-south-*, ap-southeast-1/3/5/7,
	// il-*, me-*, af-*, sa-*, mx-*).
	return ""
}

// gpt6AstraProfileRegions maps every published bedrock-runtime source region
// for GPT-6 Astra to its preferred profile: the US regions and Canada
// Central use the US profile, the rest global.
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html
var gpt6AstraProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us", // card lists Calgary for the US profile (read 2026-11-04)

	"eu-central-1":   globalProfileRegion,
	"eu-north-1":     globalProfileRegion,
	"eu-west-1":      globalProfileRegion,
	"eu-west-2":      globalProfileRegion,
	"eu-west-3":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
}

// gpt6SolProfileRegions maps every published bedrock-runtime source region
// for GPT-6 Sol to its preferred profile: the US and Canada regions use the
// US profile, the rest global. The GPT-6 Luna, GPT-6.2 Astra, GPT-6.2 Sol and
// GPT-6.3 Astra cards publish the same table (GPT-6.2 read 2026-11-18,
// GPT-6.3 read 2026-12-14).
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-sol.html
var gpt6SolProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// gpt61TerraProfileRegions maps every published bedrock-runtime source
// region for GPT-6.1 Terra to its preferred profile: the US and Canada
// regions use the US profile, the rest global. The card added sa-east-1 as
// a global source (read 2026-11-04).
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html
var gpt61TerraProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// gpt55ProfileRegions maps every published bedrock-runtime source region
// for GPT-5.5 and GPT-5.4 to its preferred profile: the US and Canada
// regions use the US profile, the rest global. Both cards publish the same
// table (read 2026-11-04).
//
// Sources: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-55.html,
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-54.html
var gpt55ProfileRegions = map[string]string{
	"us-east-1":    "us",
	"us-east-2":    "us",
	"us-west-1":    "us",
	"us-west-2":    "us",
	"ca-central-1": "us",
	"ca-west-1":    "us",

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"me-central-1":   globalProfileRegion,
	"me-south-1":     globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}

// ergo10ProfileRegions maps every published bedrock-runtime source region
// for Amazon Ergo-1.0 to its preferred profile: the four US regions use the
// US profile, and every other region the card marks for Global uses the
// global profile. Unlike the Claude and GPT cards, Ergo's US geo has no
// Canada source regions, so Canada routes to global (read 2026-12-07).
//
// Source: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
var ergo10ProfileRegions = map[string]string{
	"us-east-1": "us",
	"us-east-2": "us",
	"us-west-1": "us",
	"us-west-2": "us",

	"ca-central-1": globalProfileRegion,
	"ca-west-1":    globalProfileRegion,

	"eu-central-1": globalProfileRegion,
	"eu-central-2": globalProfileRegion,
	"eu-north-1":   globalProfileRegion,
	"eu-south-1":   globalProfileRegion,
	"eu-south-2":   globalProfileRegion,
	"eu-west-1":    globalProfileRegion,
	"eu-west-2":    globalProfileRegion,
	"eu-west-3":    globalProfileRegion,

	"ap-east-2":      globalProfileRegion,
	"ap-northeast-1": globalProfileRegion,
	"ap-northeast-2": globalProfileRegion,
	"ap-northeast-3": globalProfileRegion,
	"ap-south-1":     globalProfileRegion,
	"ap-south-2":     globalProfileRegion,
	"ap-southeast-1": globalProfileRegion,
	"ap-southeast-2": globalProfileRegion,
	"ap-southeast-3": globalProfileRegion,
	"ap-southeast-4": globalProfileRegion,
	"ap-southeast-5": globalProfileRegion,
	"ap-southeast-6": globalProfileRegion,
	"ap-southeast-7": globalProfileRegion,
	"il-central-1":   globalProfileRegion,
	"af-south-1":     globalProfileRegion,
	"sa-east-1":      globalProfileRegion,
	"mx-central-1":   globalProfileRegion,
}
