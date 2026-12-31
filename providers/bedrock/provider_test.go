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
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

// ---------- InferenceProfileRegion ----------

func TestInferenceProfileRegion(t *testing.T) {
	t.Parallel()

	tests := []struct {
		region string
		want   string
	}{
		{"us-east-1", "us"},
		{"us-west-2", "us"},
		{"eu-west-1", "eu"},
		{"eu-central-1", "eu"},
		{"ap-southeast-1", "apac"},
		{"ap-northeast-1", "apac"},
		{"ap-south-1", "apac"},
		{"", "us"},
		{"unknown", "us"},
	}

	for _, tt := range tests {
		t.Run(tt.region, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tt.want, InferenceProfileRegion(tt.region))
		})
	}
}

// ---------- hasRegionPrefix ----------

func TestHasRegionPrefix(t *testing.T) {
	t.Parallel()

	tests := []struct {
		modelID string
		want    bool
	}{
		{"anthropic.claude-sonnet-4-6", false},
		{"us.anthropic.claude-sonnet-4-6", true},
		{"eu.anthropic.claude-sonnet-4-6", true},
		{"apac.anthropic.claude-sonnet-4-6", true},
		{"global.anthropic.claude-sonnet-4-6", true},
		{"no-dots-here", false},
		// Vendor-namespaced IDs whose version carries its own dot must not be
		// mistaken for region-prefixed (the dot-counting bug). "openai" is not
		// a geo prefix, so these are bare.
		{"openai.gpt-5.5", false},
		{"openai.gpt-5.4", false},
		{"openai.gpt-oss-120b-1:0", false},
		// A genuine geo prefix in front of such an ID is still detected.
		{"us.openai.gpt-5.5", true},
		{"eu.openai.gpt-5.5", true},
	}

	for _, tt := range tests {
		t.Run(tt.modelID, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tt.want, hasRegionPrefix(tt.modelID))
		})
	}
}

// ---------- lookupModel ----------

func TestLookupModel(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		input   string
		wantOK  bool
		wantDef string // expected ModelDefinition.Name if found
	}{
		{
			// Every Anthropic 4.5+ model on Bedrock returns
			// "ValidationException: on-demand throughput isn't supported"
			// for the bare ID. Verified empirically against bedrock-runtime
			// in us-east-2; we do not register bare entries for any of
			// them. See note at top of models.go.
			name:   "bare ID is not in the catalog for inference-profile-only models",
			input:  ModelClaudeSonnet45,
			wantOK: false,
		},
		{
			name:   "bare ID for 4.6 is also not in the catalog",
			input:  ModelClaudeSonnet46,
			wantOK: false,
		},
		{
			name:   "Opus 5 bare ID is not in the bedrock-runtime catalog",
			input:  ModelClaudeOpus5,
			wantOK: false,
		},
		{
			name:   "Opus 5 JP profile is not published",
			input:  "jp." + ModelClaudeOpus5,
			wantOK: false,
		},
		{
			name:    "Opus 5 US profile is its own entry",
			input:   ModelClaudeOpus5US,
			wantOK:  true,
			wantDef: ModelClaudeOpus5US,
		},
		{
			name:    "Opus 5 EU profile is its own entry",
			input:   ModelClaudeOpus5EU,
			wantOK:  true,
			wantDef: ModelClaudeOpus5EU,
		},
		{
			name:    "Opus 5 AU profile is its own entry",
			input:   ModelClaudeOpus5AU,
			wantOK:  true,
			wantDef: ModelClaudeOpus5AU,
		},
		{
			name:    "Opus 5 global profile is its own entry",
			input:   ModelClaudeOpus5Global,
			wantOK:  true,
			wantDef: ModelClaudeOpus5Global,
		},
		{
			name:   "Sonnet 5 bare ID is not in the catalog",
			input:  ModelClaudeSonnet5,
			wantOK: false,
		},
		{
			name:    "Sonnet 5 US profile is its own entry",
			input:   ModelClaudeSonnet5US,
			wantOK:  true,
			wantDef: ModelClaudeSonnet5US,
		},
		{
			name:    "Sonnet 5 global profile is its own entry",
			input:   ModelClaudeSonnet5Global,
			wantOK:  true,
			wantDef: ModelClaudeSonnet5Global,
		},
		{
			name:    "Sonnet 5 EU profile is its own entry",
			input:   ModelClaudeSonnet5EU,
			wantOK:  true,
			wantDef: ModelClaudeSonnet5EU,
		},
		{
			name:   "Sonnet 5 India profile is not offered",
			input:  "in." + ModelClaudeSonnet5,
			wantOK: false,
		},
		{
			// The Bedrock catalog registers inference-profile variants so
			// pricing and routing metadata stay explicit per profile.
			name:   "Fable 5 bare ID is not in the catalog",
			input:  ModelClaudeFable5,
			wantOK: false,
		},
		{
			name:   "Fable 5.1 bare ID is not in the catalog",
			input:  ModelClaudeFable51,
			wantOK: false,
		},
		{
			name:    "Fable 5.1 US profile is its own entry",
			input:   ModelClaudeFable51US,
			wantOK:  true,
			wantDef: ModelClaudeFable51US,
		},
		{
			name:    "Fable 5.1 global profile is its own entry",
			input:   ModelClaudeFable51Global,
			wantOK:  true,
			wantDef: ModelClaudeFable51Global,
		},
		{
			name:   "Fable 5.1 EU profile is not published",
			input:  "eu." + ModelClaudeFable51,
			wantOK: false,
		},
		{
			name:    "geo profile is its own entry",
			input:   ModelClaudeSonnet46EU,
			wantOK:  true,
			wantDef: ModelClaudeSonnet46EU,
		},
		{
			name:    "Fable 5 US profile is its own entry",
			input:   ModelClaudeFable5US,
			wantOK:  true,
			wantDef: ModelClaudeFable5US,
		},
		{
			name:    "Fable 5 EU profile is its own entry",
			input:   ModelClaudeFable5EU,
			wantOK:  true,
			wantDef: ModelClaudeFable5EU,
		},
		{
			name:    "Fable 5 global profile is its own entry",
			input:   ModelClaudeFable5Global,
			wantOK:  true,
			wantDef: ModelClaudeFable5Global,
		},
		{
			name:    "global profile is its own entry",
			input:   ModelClaudeOpus47Global,
			wantOK:  true,
			wantDef: ModelClaudeOpus47Global,
		},
		{
			name:    "versioned model with region",
			input:   ModelClaudeHaiku45US,
			wantOK:  true,
			wantDef: ModelClaudeHaiku45US,
		},
		{
			name:   "unknown model",
			input:  "llama-3.2-90b",
			wantOK: false,
		},
		{
			name:   "unknown with region prefix",
			input:  "us.meta.llama-3.2-90b",
			wantOK: false,
		},
		{
			name:   "geo profile not published for this model",
			input:  "au." + ModelClaudeOpus45,
			wantOK: false,
		},

		// Amazon Nova 2 Lite — inference-profile-only, like the Claude
		// entries. global/us/eu/jp are registered; the bare ID and the
		// unpublished au. profile are not.
		{
			name:    "Nova 2 Lite global profile is its own entry",
			input:   ModelNova2LiteGlobal,
			wantOK:  true,
			wantDef: ModelNova2LiteGlobal,
		},
		{
			name:    "Nova 2 Lite us profile is its own entry",
			input:   ModelNova2LiteUS,
			wantOK:  true,
			wantDef: ModelNova2LiteUS,
		},
		{
			name:    "Nova 2 Lite eu profile is its own entry",
			input:   ModelNova2LiteEU,
			wantOK:  true,
			wantDef: ModelNova2LiteEU,
		},
		{
			name:    "Nova 2 Lite jp profile is its own entry",
			input:   ModelNova2LiteJP,
			wantOK:  true,
			wantDef: ModelNova2LiteJP,
		},
		{
			name:   "Nova 2 Lite bare ID is not in the catalog",
			input:  ModelNova2Lite,
			wantOK: false,
		},
		{
			name:   "Nova 2 Lite au profile is not published",
			input:  "au." + ModelNova2Lite,
			wantOK: false,
		},

		// Mistral Large 3 — on-demand / in-region, registered under the bare
		// ID. The (non-existent) us. inference profile is not a catalog entry.
		{
			name:    "Mistral Large 3 bare ID is its own entry",
			input:   ModelMistralLarge3,
			wantOK:  true,
			wantDef: ModelMistralLarge3,
		},
		{
			name:   "Mistral Large 3 us profile is not in the catalog",
			input:  "us." + ModelMistralLarge3,
			wantOK: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			def, ok := lookupModel(tt.input)
			assert.Equal(t, tt.wantOK, ok)

			if tt.wantOK {
				assert.Equal(t, tt.wantDef, def.ID)
			}
		})
	}
}

// ---------- classifyError ----------

func TestClassifyError_Nil(t *testing.T) {
	t.Parallel()
	assert.NoError(t, classifyError(nil))
}

func TestClassifyError_UnknownError(t *testing.T) {
	t.Parallel()

	err := errors.New("something unexpected")
	result := classifyError(err)
	assert.Equal(t, err, result)
}

func TestClassifyError_AWSExceptions(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		err       error
		wantBase  error
		wantRetry bool
		wantCode  string
	}{
		{
			name:      "ThrottlingException",
			err:       &types.ThrottlingException{Message: aws.String("Rate exceeded")},
			wantBase:  llm.ErrRateLimitExceeded,
			wantRetry: true,
			wantCode:  "ThrottlingException",
		},
		{
			name:      "ServiceQuotaExceededException",
			err:       &types.ServiceQuotaExceededException{Message: aws.String("Quota exceeded")},
			wantBase:  llm.ErrRateLimitExceeded,
			wantRetry: true,
			wantCode:  "ServiceQuotaExceededException",
		},
		{
			name:      "ValidationException",
			err:       &types.ValidationException{Message: aws.String("Invalid input")},
			wantBase:  llm.ErrInvalidInput,
			wantRetry: false,
			wantCode:  "ValidationException",
		},
		{
			name:      "AccessDeniedException",
			err:       &types.AccessDeniedException{Message: aws.String("Access denied")},
			wantBase:  llm.ErrAPICall,
			wantRetry: false,
			wantCode:  "AccessDeniedException",
		},
		{
			name:      "ResourceNotFoundException",
			err:       &types.ResourceNotFoundException{Message: aws.String("Model not found")},
			wantBase:  llm.ErrAPICall,
			wantRetry: false,
			wantCode:  "ResourceNotFoundException",
		},
		{
			name:      "ModelTimeoutException",
			err:       &types.ModelTimeoutException{Message: aws.String("Timeout")},
			wantBase:  llm.ErrServerError,
			wantRetry: true,
			wantCode:  "ModelTimeoutException",
		},
		{
			name:      "InternalServerException",
			err:       &types.InternalServerException{Message: aws.String("Internal error")},
			wantBase:  llm.ErrServerError,
			wantRetry: true,
			wantCode:  "InternalServerException",
		},
		{
			name:      "ServiceUnavailableException",
			err:       &types.ServiceUnavailableException{Message: aws.String("Unavailable")},
			wantBase:  llm.ErrServerError,
			wantRetry: true,
			wantCode:  "ServiceUnavailableException",
		},
		{
			name:      "ModelErrorException",
			err:       &types.ModelErrorException{Message: aws.String("Model error")},
			wantBase:  llm.ErrServerError,
			wantRetry: true,
			wantCode:  "ModelErrorException",
		},
		{
			name:      "ModelStreamErrorException",
			err:       &types.ModelStreamErrorException{Message: aws.String("Stream error")},
			wantBase:  llm.ErrServerError,
			wantRetry: true,
			wantCode:  "ModelStreamErrorException",
		},
		{
			name:      "ModelNotReadyException",
			err:       &types.ModelNotReadyException{Message: aws.String("Not ready")},
			wantBase:  llm.ErrServerError,
			wantRetry: true,
			wantCode:  "ModelNotReadyException",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			result := classifyError(tt.err)
			require.Error(t, result)

			var pe *llm.ProviderError
			require.ErrorAs(t, result, &pe)
			require.ErrorIs(t, pe, tt.wantBase)
			assert.Equal(t, tt.wantRetry, pe.Retryable)
			assert.Equal(t, tt.wantCode, pe.Code)
		})
	}
}

// ---------- NewModel validation ----------

func TestNewModel_SupportedModels(t *testing.T) {
	t.Parallel()

	// Create a provider with a pre-loaded AWS config to avoid AWS credential lookup
	p := &Provider{client: nil}

	tests := []struct {
		name      string
		modelName string
	}{
		{"model constant", ModelClaudeSonnet46},
		{"with region prefix", "eu." + ModelClaudeSonnet46},
		{"opus with region", "global." + ModelClaudeOpus46},
		{"haiku with region", "eu." + ModelClaudeHaiku45},
		{"Fable 5 with region prefix", ModelClaudeFable5EU},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			model, err := p.NewModel(tt.modelName)
			require.NoError(t, err)
			require.NotNil(t, model)
			assert.Equal(t, tt.modelName, model.Name())
			assert.Equal(t, llm.ProviderID("aws.bedrock"), model.Provider())
		})
	}
}

func TestNewModel_APACRegionPrefixHasNoMatchingModel(t *testing.T) {
	t.Parallel()

	// AWS does not publish an "apac." inference profile for any current
	// Anthropic Claude model — Sonnet 4.5 has "jp." for Japan, and other
	// Asia-Pacific regions have to use "global." instead. A provider in
	// ap-southeast-1 calling NewModel with a bare Claude ID therefore fails
	// at lookup; that's the correct behavior, exposed here as a regression
	// guard so anyone re-introducing apac. needs to confirm AWS publishes it.
	p := &Provider{client: nil, region: "ap-southeast-1"}

	_, err := p.NewModel(ModelClaudeHaiku45)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unsupported Bedrock model")
}

func TestNewModel_USRegionPrefix(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil, region: "us-east-1"}

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok)
	assert.Equal(t, "us."+ModelClaudeSonnet46, m.config.APIModelID)
}

func TestNewModel_EURegionPrefix(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil, region: "eu-west-1"}

	model, err := p.NewModel(ModelClaudeSonnet46)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok)
	assert.Equal(t, "eu."+ModelClaudeSonnet46, m.config.APIModelID)
}

// TestNewModel_BareInRegionModelNotPrefixed verifies that an on-demand /
// in-region model registered under its bare ID (Mistral Large 3) is invoked
// as-is: NewModel must NOT prepend a geo inference-profile prefix, because the
// "us.mistral..." profile does not exist on Bedrock. This is the case the
// exact-catalog-match branch in NewModel exists for.
func TestNewModel_BareInRegionModelNotPrefixed(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil, region: "us-east-1"}

	model, err := p.NewModel(ModelMistralLarge3)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok)
	assert.Equal(t, ModelMistralLarge3, m.config.APIModelID)
}

func TestNewModel_Fable5RegionPrefix(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil, region: "us-east-1"}

	model, err := p.NewModel(ModelClaudeFable5)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok)
	assert.Equal(t, ModelClaudeFable5US, m.config.APIModelID)
}

func TestNewModel_ClaudeOpus5Routing(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		region    string
		modelName string
		wantID    string
		wantErr   bool
	}{
		// An unset region skips the family table; "us" is InferenceProfileRegion's fallback.
		{"bare with unset region falls back to US", "", ModelClaudeOpus5, ModelClaudeOpus5US, false},
		{"bare from US", "us-east-1", ModelClaudeOpus5, ModelClaudeOpus5US, false},
		{"bare from Canada Central", "ca-central-1", ModelClaudeOpus5, ModelClaudeOpus5US, false},
		{"bare from Calgary", "ca-west-1", ModelClaudeOpus5, ModelClaudeOpus5US, false},
		{"bare from EU", "eu-west-1", ModelClaudeOpus5, ModelClaudeOpus5EU, false},
		{"bare from Sydney", "ap-southeast-2", ModelClaudeOpus5, ModelClaudeOpus5AU, false},
		{"bare from Melbourne", "ap-southeast-4", ModelClaudeOpus5, ModelClaudeOpus5AU, false},
		{"bare from New Zealand", "ap-southeast-6", ModelClaudeOpus5, ModelClaudeOpus5Global, false},
		{"bare from Tokyo", "ap-northeast-1", ModelClaudeOpus5, ModelClaudeOpus5Global, false},
		{"bare from global-only region", "me-central-1", ModelClaudeOpus5, ModelClaudeOpus5Global, false},
		{"bare from GovCloud", "us-gov-west-1", ModelClaudeOpus5, "", true},
		{"bare from China", "cn-north-1", ModelClaudeOpus5, "", true},
		{"bare from unlisted AP region", "ap-southeast-8", ModelClaudeOpus5, "", true},
		{"bare from unknown region", "unknown", ModelClaudeOpus5, "", true},
		{"explicit US from US", "us-east-1", ModelClaudeOpus5US, ModelClaudeOpus5US, false},
		{"explicit EU from EU", "eu-west-1", ModelClaudeOpus5EU, ModelClaudeOpus5EU, false},
		{"explicit AU from Sydney", "ap-southeast-2", ModelClaudeOpus5AU, ModelClaudeOpus5AU, false},
		{"explicit global from UAE", "me-central-1", ModelClaudeOpus5Global, ModelClaudeOpus5Global, false},
		{"explicit US from EU", "eu-west-1", ModelClaudeOpus5US, "", true},
		{"explicit AU from New Zealand", "ap-southeast-6", ModelClaudeOpus5AU, "", true},
		{"explicit global from China", "cn-north-1", ModelClaudeOpus5Global, ModelClaudeOpus5Global, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			p := &Provider{client: nil, region: tt.region}

			model, err := p.NewModel(tt.modelName)
			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.modelName)
				assert.Contains(t, err.Error(), tt.region)

				return
			}

			require.NoError(t, err)

			m, ok := model.(*Model)
			require.True(t, ok)
			assert.Equal(t, tt.wantID, m.config.APIModelID)
		})
	}
}

func TestNewModel_ClaudeFable51Routing(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		region    string
		modelName string
		wantID    string
		wantErr   bool
	}{
		// An unset region skips the family table; "us" is InferenceProfileRegion's fallback.
		{"bare with unset region falls back to US", "", ModelClaudeFable51, ModelClaudeFable51US, false},
		{"bare from US", "us-east-1", ModelClaudeFable51, ModelClaudeFable51US, false},
		{"bare from Canada Central", "ca-central-1", ModelClaudeFable51, ModelClaudeFable51US, false},
		{"bare from EU routes global", "eu-west-1", ModelClaudeFable51, ModelClaudeFable51Global, false},
		{"bare from Sydney routes global", "ap-southeast-2", ModelClaudeFable51, ModelClaudeFable51Global, false},
		{"bare from Melbourne routes AU", "ap-southeast-4", ModelClaudeSonnet55, ModelClaudeSonnet55AU, false},
		{"explicit AU from Tokyo", "ap-northeast-1", ModelClaudeSonnet55AU, "", true},
		{"explicit AU from US", "us-east-1", ModelClaudeSonnet55AU, "", true},
		{"bare from Tokyo routes global", "ap-northeast-1", ModelClaudeFable51, ModelClaudeFable51Global, false},
		{"bare from GovCloud", "us-gov-west-1", ModelClaudeFable51, "", true},
		{"bare from unknown region", "unknown", ModelClaudeFable51, "", true},
		{"explicit US from US", "us-east-1", ModelClaudeFable51US, ModelClaudeFable51US, false},
		{"explicit global from EU", "eu-west-1", ModelClaudeFable51Global, ModelClaudeFable51Global, false},
		{"explicit US from EU", "eu-west-1", ModelClaudeFable51US, "", true},
		{"explicit EU is unpublished", "eu-west-1", "eu." + ModelClaudeFable51, "", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			p := &Provider{client: nil, region: tt.region}

			model, err := p.NewModel(tt.modelName)
			if tt.wantErr {
				require.Error(t, err)

				return
			}

			require.NoError(t, err)

			m, ok := model.(*Model)
			require.True(t, ok)
			assert.Equal(t, tt.wantID, m.config.APIModelID)
		})
	}
}

func TestNewModel_ClaudeSonnet55Routing(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		region    string
		modelName string
		wantID    string
		wantErr   bool
	}{
		// An unset region skips the family table; "us" is InferenceProfileRegion's fallback.
		{"bare with unset region falls back to US", "", ModelClaudeSonnet55, ModelClaudeSonnet55US, false},
		{"bare from US", "us-east-1", ModelClaudeSonnet55, ModelClaudeSonnet55US, false},
		{"bare from Calgary", "ca-west-1", ModelClaudeSonnet55, ModelClaudeSonnet55US, false},
		{"bare from EU", "eu-west-1", ModelClaudeSonnet55, ModelClaudeSonnet55EU, false},
		{"bare from Zurich", "eu-central-2", ModelClaudeSonnet55, ModelClaudeSonnet55EU, false},
		{"bare from Sydney routes AU", "ap-southeast-2", ModelClaudeSonnet55, ModelClaudeSonnet55AU, false},
		{"bare from Melbourne routes AU", "ap-southeast-4", ModelClaudeSonnet55, ModelClaudeSonnet55AU, false},
		{"explicit AU from Tokyo", "ap-northeast-1", ModelClaudeSonnet55AU, "", true},
		{"explicit AU from US", "us-east-1", ModelClaudeSonnet55AU, "", true},
		{"bare from Tokyo routes JP", "ap-northeast-1", ModelClaudeSonnet55, ModelClaudeSonnet55JP, false},
		{"bare from Osaka routes JP", "ap-northeast-3", ModelClaudeSonnet55, ModelClaudeSonnet55JP, false},
		{"bare from Seoul routes global", "ap-northeast-2", ModelClaudeSonnet55, ModelClaudeSonnet55Global, false},
		{"bare from GovCloud", "us-gov-west-1", ModelClaudeSonnet55, "", true},
		{"bare from unknown region", "unknown", ModelClaudeSonnet55, "", true},
		{"explicit US from US", "us-east-1", ModelClaudeSonnet55US, ModelClaudeSonnet55US, false},
		{"explicit EU from EU", "eu-west-1", ModelClaudeSonnet55EU, ModelClaudeSonnet55EU, false},
		{"explicit global from US", "us-east-1", ModelClaudeSonnet55Global, ModelClaudeSonnet55Global, false},
		{"explicit US from EU", "eu-west-1", ModelClaudeSonnet55US, "", true},
		{"explicit EU from US", "us-east-1", ModelClaudeSonnet55EU, "", true},
		{"explicit AU from Sydney", "ap-southeast-2", "au." + ModelClaudeSonnet55, ModelClaudeSonnet55AU, false},
		{"explicit JP from Tokyo", "ap-northeast-1", "jp." + ModelClaudeSonnet55, ModelClaudeSonnet55JP, false},
		{"explicit JP from US", "us-east-1", ModelClaudeSonnet55JP, "", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			p := &Provider{client: nil, region: tt.region}

			model, err := p.NewModel(tt.modelName)
			if tt.wantErr {
				require.Error(t, err)

				return
			}

			require.NoError(t, err)

			m, ok := model.(*Model)
			require.True(t, ok)
			assert.Equal(t, tt.wantID, m.config.APIModelID)
		})
	}
}

func TestNewModel_RestrictedSamplingParametersRejected(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil, region: "us-east-1"}

	tests := []struct {
		name string
		opt  Option
		want string
	}{
		{name: "temperature", opt: WithTemperature(0.5), want: "temperature"},
		{name: "top_p", opt: WithTopP(0.9), want: "top_p"},
	}

	for _, model := range []string{ModelClaudeFable51, ModelClaudeFable5, ModelClaudeOpus5} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					t.Parallel()

					_, err := p.NewModel(model, tt.opt)
					require.Error(t, err)
					assert.Contains(t, err.Error(), tt.want)
				})
			}
		})
	}
}

func TestNewModel_UnsupportedModel(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel("llama-3.2-90b")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unsupported Bedrock model")
}

func TestNewModel_WithOptions(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	model, err := p.NewModel(ModelClaudeSonnet46,
		WithTemperature(0.7),
		WithTopP(0.9),
		WithMaxTokens(1000),
		WithStop("END", "STOP"),
	)
	require.NoError(t, err)

	m, ok := model.(*Model)
	require.True(t, ok)
	require.NotNil(t, m.config.Temperature)
	assert.InDelta(t, 0.7, *m.config.Temperature, 0.001)
	require.NotNil(t, m.config.TopP)
	assert.InDelta(t, 0.9, *m.config.TopP, 0.001)
	require.NotNil(t, m.config.MaxTokens)
	assert.Equal(t, int32(1000), *m.config.MaxTokens)
	assert.Equal(t, []string{"END", "STOP"}, m.config.Stop)
}

func TestNewModel_InvalidTemperature(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel(ModelClaudeSonnet46, WithTemperature(2.0))
	require.Error(t, err)
}

func TestNewModel_MaxTokensExceedsLimit(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel(ModelClaudeSonnet46, WithMaxTokens(999999))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "exceeds limit")
}

func TestNewModel_Capabilities(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	model, err := p.NewModel(ModelClaudeOpus46)
	require.NoError(t, err)

	caps := model.Capabilities()
	assert.True(t, caps.Streaming)
	assert.True(t, caps.Tools)
	assert.True(t, caps.Vision)
	assert.False(t, caps.Audio)
	assert.True(t, caps.MultiTurn)
	assert.True(t, caps.SystemPrompts)
	assert.True(t, caps.Reasoning)
}

// ---------- Request mapper ----------

func TestRequestMapper_BasicRequest(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  "eu.anthropic.claude-sonnet-4-6",
		APIModelID: "eu.anthropic.claude-sonnet-4-6",
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleSystem, llm.NewTextPart("You are helpful.")),
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Hello!")),
		},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	assert.Equal(t, "eu.anthropic.claude-sonnet-4-6", *input.ModelId)
	assert.Len(t, input.System, 1)
	assert.Len(t, input.Messages, 1)

	// Check system content
	sysBlock, ok := input.System[0].(*types.SystemContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, "You are helpful.", sysBlock.Value)

	// Check user message
	assert.Equal(t, types.ConversationRoleUser, input.Messages[0].Role)
	textBlock, ok := input.Messages[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, "Hello!", textBlock.Value)
}

func TestRequestMapper_InferenceConfig(t *testing.T) {
	t.Parallel()

	temp := 0.5
	topP := 0.8
	maxTokens := int32(2048)

	cfg := &Config{
		ModelName:   ModelClaudeSonnet46,
		Temperature: &temp,
		TopP:        &topP,
		MaxTokens:   &maxTokens,
		Stop:        []string{"END"},
		setOptions:  make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	input, err := mapper.ToConverseInput(&llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Hi")),
		},
	})
	require.NoError(t, err)

	require.NotNil(t, input.InferenceConfig)
	require.NotNil(t, input.InferenceConfig.Temperature)
	assert.InDelta(t, 0.5, *input.InferenceConfig.Temperature, 0.001)
	require.NotNil(t, input.InferenceConfig.TopP)
	assert.InDelta(t, 0.8, *input.InferenceConfig.TopP, 0.001)
	require.NotNil(t, input.InferenceConfig.MaxTokens)
	assert.Equal(t, int32(2048), *input.InferenceConfig.MaxTokens)
	assert.Equal(t, []string{"END"}, input.InferenceConfig.StopSequences)
}

func TestRequestMapper_NoInferenceConfig(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  ModelClaudeSonnet46,
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	input, err := mapper.ToConverseInput(&llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Hi")),
		},
	})
	require.NoError(t, err)
	assert.Nil(t, input.InferenceConfig)
}

func TestRequestMapper_ToolDefinitions(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  ModelClaudeSonnet46,
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	schema := json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}`)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Search for cats")),
		},
		Tools: []llm.ToolDefinition{
			{
				Name:        "search",
				Description: "Search the web",
				Parameters:  schema,
			},
		},
		ToolChoice: &llm.ToolChoice{Type: llm.ToolChoiceAuto},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	require.NotNil(t, input.ToolConfig)
	assert.Len(t, input.ToolConfig.Tools, 1)

	toolSpec, ok := input.ToolConfig.Tools[0].(*types.ToolMemberToolSpec)
	require.True(t, ok)
	assert.Equal(t, "search", *toolSpec.Value.Name)
	assert.Equal(t, "Search the web", *toolSpec.Value.Description)

	// Check tool choice
	_, ok = input.ToolConfig.ToolChoice.(*types.ToolChoiceMemberAuto)
	assert.True(t, ok)
}

func TestRequestMapper_ToolChoiceSpecific(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  ModelClaudeSonnet46,
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)
	toolName := "search"

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Search")),
		},
		Tools: []llm.ToolDefinition{
			{
				Name:        "search",
				Description: "Search",
				Parameters:  json.RawMessage(`{"type":"object"}`),
			},
		},
		ToolChoice: &llm.ToolChoice{Type: llm.ToolChoiceSpecific, Name: &toolName},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	tc, ok := input.ToolConfig.ToolChoice.(*types.ToolChoiceMemberTool)
	require.True(t, ok)
	assert.Equal(t, "search", *tc.Value.Name)
}

func TestRequestMapper_ToolResponse(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  ModelClaudeSonnet46,
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser,
				&llm.ToolResponsePart{
					ID:     "toolu_123",
					Name:   "search",
					Result: json.RawMessage(`{"results": ["cat1", "cat2"]}`),
				},
			),
		},
		Tools: []llm.ToolDefinition{
			{Name: "search", Description: "Search", Parameters: json.RawMessage(`{"type":"object"}`)},
		},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	require.Len(t, input.Messages, 1)
	require.Len(t, input.Messages[0].Content, 1)

	toolResult, ok := input.Messages[0].Content[0].(*types.ContentBlockMemberToolResult)
	require.True(t, ok)
	assert.Equal(t, "toolu_123", *toolResult.Value.ToolUseId)
	assert.Equal(t, types.ToolResultStatusSuccess, toolResult.Value.Status)
}

func TestRequestMapper_ToolResponseError(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  ModelClaudeSonnet46,
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser,
				&llm.ToolResponsePart{
					ID:      "toolu_123",
					Name:    "search",
					IsError: true, Result: json.RawMessage(`{"error":"API rate limited"}`),
				},
			),
		},
		Tools: []llm.ToolDefinition{
			{Name: "search", Description: "Search", Parameters: json.RawMessage(`{"type":"object"}`)},
		},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	toolResult, ok := input.Messages[0].Content[0].(*types.ContentBlockMemberToolResult)
	require.True(t, ok)
	assert.Equal(t, types.ToolResultStatusError, toolResult.Value.Status)
}

func TestRequestMapper_AssistantWithToolUse(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:  ModelClaudeSonnet46,
		setOptions: make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleAssistant,
				llm.NewTextPart("Let me search for that."),
				&llm.ToolRequestPart{
					ID:        "toolu_456",
					Name:      "search",
					Arguments: json.RawMessage(`{"query":"cats"}`),
				},
			),
		},
		Tools: []llm.ToolDefinition{
			{Name: "search", Description: "Search", Parameters: json.RawMessage(`{"type":"object"}`)},
		},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	require.Len(t, input.Messages, 1)
	assert.Equal(t, types.ConversationRoleAssistant, input.Messages[0].Role)
	require.Len(t, input.Messages[0].Content, 2)

	// Text block
	textBlock, ok := input.Messages[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	assert.Equal(t, "Let me search for that.", textBlock.Value)

	// Tool use block
	toolBlock, ok := input.Messages[0].Content[1].(*types.ContentBlockMemberToolUse)
	require.True(t, ok)
	assert.Equal(t, "toolu_456", *toolBlock.Value.ToolUseId)
	assert.Equal(t, "search", *toolBlock.Value.Name)
}

func TestRequestMapper_CachingEnabled(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:     ModelClaudeSonnet46,
		EnableCaching: true,
		setOptions:    make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleSystem, llm.NewTextPart("You are helpful.")),
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Hello!")),
		},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	// System should have the text block + a CachePoint
	require.Len(t, input.System, 2)
	_, ok := input.System[0].(*types.SystemContentBlockMemberText)
	require.True(t, ok)
	cacheBlock, ok := input.System[1].(*types.SystemContentBlockMemberCachePoint)
	require.True(t, ok)
	assert.Equal(t, types.CachePointTypeDefault, cacheBlock.Value.Type)

	// Last message should have text block + a CachePoint
	require.Len(t, input.Messages, 1)
	require.Len(t, input.Messages[0].Content, 2)
	_, ok = input.Messages[0].Content[0].(*types.ContentBlockMemberText)
	require.True(t, ok)
	msgCacheBlock, ok := input.Messages[0].Content[1].(*types.ContentBlockMemberCachePoint)
	require.True(t, ok)
	assert.Equal(t, types.CachePointTypeDefault, msgCacheBlock.Value.Type)
}

func TestRequestMapper_CachingDisabled(t *testing.T) {
	t.Parallel()

	cfg := &Config{
		ModelName:     ModelClaudeSonnet46,
		EnableCaching: false,
		setOptions:    make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleSystem, llm.NewTextPart("You are helpful.")),
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Hello!")),
		},
	}

	input, err := mapper.ToConverseInput(req)
	require.NoError(t, err)

	// No cache points should be appended
	assert.Len(t, input.System, 1)
	require.Len(t, input.Messages, 1)
	assert.Len(t, input.Messages[0].Content, 1)
}

func TestRequestMapper_StreamInput(t *testing.T) {
	t.Parallel()

	temp := 0.5
	cfg := &Config{
		ModelName:   ModelClaudeSonnet46,
		APIModelID:  "anthropic.claude-sonnet-4-6",
		Temperature: &temp,
		setOptions:  make(map[string]bool),
	}

	mapper := NewRequestMapper(cfg)

	req := &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Hi")),
		},
	}

	input, err := mapper.ToConverseStreamInput(req)
	require.NoError(t, err)

	assert.Equal(t, "anthropic.claude-sonnet-4-6", *input.ModelId)
	require.NotNil(t, input.InferenceConfig)
	require.NotNil(t, input.InferenceConfig.Temperature)
	assert.InDelta(t, 0.5, *input.InferenceConfig.Temperature, 0.001)
}

// sonnet46USOffering returns the registered Sonnet 4.6 US offering, the
// fixture the response-mapper tests are constructed against.
func sonnet46USOffering(tb testing.TB) catalog.Offering {
	tb.Helper()

	o, ok := Catalog().Lookup(ModelClaudeSonnet46US)
	require.True(tb, ok, "unknown offering %s", ModelClaudeSonnet46US)

	return o
}

// ---------- Response mapper ----------

func TestResponseMapper_TextResponse(t *testing.T) {
	t.Parallel()

	mapper := NewResponseMapper(sonnet46USOffering(t))

	output := &types.ConverseOutputMemberMessage{
		Value: types.Message{
			Role: types.ConversationRoleAssistant,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberText{Value: "Hello! How can I help?"},
			},
		},
	}

	resp, err := mapper.FromConverseOutput(
		types.StopReasonEndTurn,
		output,
		&types.TokenUsage{
			InputTokens:  aws.Int32(10),
			OutputTokens: aws.Int32(8),
			TotalTokens:  aws.Int32(18),
		},
		&types.PerformanceConfiguration{
			Latency: types.PerformanceConfigLatencyOptimized,
		},
		&types.ServiceTier{
			Type: types.ServiceTierTypeReserved,
		},
		&types.ConverseTrace{
			PromptRouter: &types.PromptRouterTrace{
				InvokedModelId: aws.String("us.anthropic.claude-sonnet-4-6"),
			},
		},
	)
	require.NoError(t, err)

	assert.Equal(t, llm.RoleAssistant, resp.Message.Role)
	assert.Equal(t, "Hello! How can I help?", resp.TextContent())
	assert.Equal(t, llm.FinishReasonStop, resp.FinishReason)
	assert.Equal(t, llm.ServiceTierReserved, resp.ServiceTier)
	// Bedrock reports "optimized"; NormalizeSpeed collapses it to the
	// cross-provider SpeedFast concept.
	assert.Equal(t, llm.SpeedFast, resp.Speed)
	// InvokedModelID reflects the actual inference profile AWS routed to,
	// not just the logical model name — geo and global profiles bill at
	// different rates so the routing identity matters downstream.
	assert.Equal(t, ModelClaudeSonnet46US, resp.InvokedModelID)
	require.NotNil(t, resp.Usage)
	assert.Equal(t, 10, resp.Usage.InputTokens)
	assert.Equal(t, 8, resp.Usage.OutputTokens)
	assert.Equal(t, 18, resp.Usage.TotalBilledTokens())
}

func TestResponseMapper_ToolUseResponse(t *testing.T) {
	t.Parallel()

	mapper := NewResponseMapper(sonnet46USOffering(t))

	output := &types.ConverseOutputMemberMessage{
		Value: types.Message{
			Role: types.ConversationRoleAssistant,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberText{Value: "Let me search."},
				&types.ContentBlockMemberToolUse{
					Value: types.ToolUseBlock{
						ToolUseId: aws.String("toolu_123"),
						Name:      aws.String("search"),
						Input:     document.NewLazyDocument(map[string]any{"query": "cats"}),
					},
				},
			},
		},
	}

	resp, err := mapper.FromConverseOutput(types.StopReasonToolUse, output, &types.TokenUsage{
		InputTokens:  aws.Int32(20),
		OutputTokens: aws.Int32(15),
		TotalTokens:  aws.Int32(35),
	}, nil, nil, nil)
	require.NoError(t, err)

	assert.Equal(t, llm.FinishReasonToolCalls, resp.FinishReason)
	assert.True(t, resp.HasToolRequests())

	toolReqs := resp.ToolRequests()
	require.Len(t, toolReqs, 1)
	assert.Equal(t, "toolu_123", toolReqs[0].ID)
	assert.Equal(t, "search", toolReqs[0].Name)
}

func TestResponseMapper_StopReasons(t *testing.T) {
	t.Parallel()

	mapper := NewResponseMapper(sonnet46USOffering(t))

	tests := []struct {
		name     string
		reason   types.StopReason
		expected llm.FinishReason
	}{
		{"end_turn", types.StopReasonEndTurn, llm.FinishReasonStop},
		{"stop_sequence", types.StopReasonStopSequence, llm.FinishReasonStop},
		{"max_tokens", types.StopReasonMaxTokens, llm.FinishReasonLength},
		{"content_filtered", types.StopReasonContentFiltered, llm.FinishReasonContentFilter},
		{"guardrail_intervened", types.StopReasonGuardrailIntervened, llm.FinishReasonContentFilter},
		{"tool_use", types.StopReasonToolUse, llm.FinishReasonToolCalls},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tt.expected, mapper.mapStopReason(tt.reason))
		})
	}
}

func TestResponseMapper_NilOutput(t *testing.T) {
	t.Parallel()

	mapper := NewResponseMapper(sonnet46USOffering(t))

	_, err := mapper.FromConverseOutput(types.StopReasonEndTurn, nil, nil, nil, nil, nil)
	require.Error(t, err)
	assert.ErrorIs(t, err, llm.ErrResponseMapping)
}

func TestResponseMapper_CachedTokens(t *testing.T) {
	t.Parallel()

	mapper := NewResponseMapper(sonnet46USOffering(t))

	output := &types.ConverseOutputMemberMessage{
		Value: types.Message{
			Role: types.ConversationRoleAssistant,
			Content: []types.ContentBlock{
				&types.ContentBlockMemberText{Value: "Hi"},
			},
		},
	}

	resp, err := mapper.FromConverseOutput(types.StopReasonEndTurn, output, &types.TokenUsage{
		InputTokens:          aws.Int32(100),
		OutputTokens:         aws.Int32(10),
		TotalTokens:          aws.Int32(110),
		CacheReadInputTokens: aws.Int32(80),
	}, nil, nil, nil)
	require.NoError(t, err)
	require.NotNil(t, resp.Usage)
	assert.Equal(t, 80, resp.Usage.CachedInputTokens)
}

// ---------- Models discovery ----------

func TestModelsDiscovery(t *testing.T) {
	t.Parallel()

	models := Catalog().All()
	assert.NotEmpty(t, models)

	for _, m := range models {
		assert.Equal(t, llm.ProviderID("aws.bedrock"), m.Provider())
		assert.NotEmpty(t, m.ID)
		assert.NotEmpty(t, m.DisplayName)
		assert.Positive(t, m.Constraints.MaxInputTokens,
			"model %s missing MaxInputTokens — set Constraints on its catalog entry", m.ID)
		assert.Positive(t, m.Constraints.MaxOutputTokens,
			"model %s missing MaxOutputTokens — set Constraints on its catalog entry", m.ID)
	}

	// Verify sorted by ID
	for i := 1; i < len(models); i++ {
		assert.Less(t, models[i-1].ID, models[i].ID,
			"All() should be sorted by ID: %s should come before %s", models[i-1].ID, models[i].ID)
	}
}

func TestModelsDiscovery_ProviderDataSharingMetadata(t *testing.T) {
	t.Parallel()

	metadataByName := make(map[string]map[string]string)
	for _, m := range Catalog().All() {
		metadataByName[m.ID] = m.Attributes
	}

	for _, name := range []string{ModelClaudeFable52Global, ModelClaudeFable52US, ModelClaudeOpus56Global, ModelClaudeOpus56US, ModelClaudeFable51Global, ModelClaudeFable51US, ModelClaudeFable5Global, ModelClaudeFable5US, ModelClaudeFable5EU} {
		assert.Equal(t, "true", metadataByName[name][ModelMetadataRequiresProviderDataSharing])
	}

	assert.NotContains(t, metadataByName[ModelClaudeSonnet46US], ModelMetadataRequiresProviderDataSharing)
}

// TestModelsDiscovery_InferenceGeoMetadata pins the inference_geo
// attribute to the offering ID's profile prefix: every profile variant
// carries its geography, bare on-demand IDs carry none.
func TestModelsDiscovery_InferenceGeoMetadata(t *testing.T) {
	t.Parallel()

	for _, m := range Catalog().All() {
		prefix, _, _ := strings.Cut(m.ID, ".")
		_, isProfile := profileLabels[prefix]
		// A profile NewModel doesn't recognise as one would get a second prefix.
		assert.Equal(t, isProfile, hasRegionPrefix(m.ID), "offering %s: profile labels and routing prefixes disagree", m.ID)

		if isProfile {
			assert.Equal(t, prefix, m.Attributes[ModelMetadataInferenceGeo], "offering %s", m.ID)
		} else {
			assert.NotContains(t, m.Attributes, ModelMetadataInferenceGeo, "offering %s", m.ID)
		}
	}
}

// ---------- Options validation ----------

func TestWithStop_TooMany(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel(ModelClaudeSonnet46, WithStop("a", "b", "c", "d", "e"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "maximum 4 stop sequences")
}

func TestWithStop_Empty(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel(ModelClaudeSonnet46, WithStop("a", ""))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "cannot be empty")
}

func TestWithTopP_OutOfRange(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel(ModelClaudeSonnet46, WithTopP(1.5))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "top_p must be 0.0-1.0")
}

func TestWithMaxTokens_Negative(t *testing.T) {
	t.Parallel()

	p := &Provider{client: nil}

	_, err := p.NewModel(ModelClaudeSonnet46, WithMaxTokens(-1))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "must be positive")
}

func TestRequestMapper_ResponseFormat(t *testing.T) {
	t.Parallel()

	rm := NewRequestMapper(&Config{APIModelID: ModelClaudeOpus5US, ModelName: ModelClaudeOpus5US})

	t.Run("json schema populates outputConfig.textFormat", func(t *testing.T) {
		t.Parallel()

		// Converse enforces the structured-output subset: every object must
		// set additionalProperties: false and constraint keywords like
		// "minimum" are rejected, so the schema is adapted before sending.
		schema := `{"type":"object","properties":{"age":{"type":"integer","minimum":0}}}`
		adapted := `{"type":"object","properties":{"age":{"type":"integer"}},"additionalProperties":false}`
		in, err := rm.ToConverseInput(&llm.Request{
			Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("hi")}}},
			ResponseFormat: &llm.ResponseFormat{
				Type:       llm.ResponseFormatJSONSchema,
				JSONSchema: &llm.JSONSchema{Name: "person", Schema: []byte(schema)},
			},
		})
		require.NoError(t, err)
		assert.Nil(t, in.AdditionalModelRequestFields, "Claude must not receive OpenAI strict fields")

		stream, err := rm.ToConverseStreamInput(&llm.Request{
			ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatJSONSchema, JSONSchema: &llm.JSONSchema{Name: "person", Schema: []byte(schema)}},
		})
		require.NoError(t, err, "Claude streaming schemas are not subject to the GPT-6 restriction")
		assert.Equal(t, in.OutputConfig, stream.OutputConfig)
		require.NotNil(t, in.OutputConfig)
		require.NotNil(t, in.OutputConfig.TextFormat)
		assert.Equal(t, types.OutputFormatTypeJsonSchema, in.OutputConfig.TextFormat.Type)

		member, ok := in.OutputConfig.TextFormat.Structure.(*types.OutputFormatStructureMemberJsonSchema)
		require.True(t, ok)
		assert.JSONEq(t, adapted, aws.ToString(member.Value.Schema))
		assert.Equal(t, "person", aws.ToString(member.Value.Name))
		assert.Nil(t, member.Value.Description)
	})

	t.Run("streaming input carries the same format", func(t *testing.T) {
		t.Parallel()

		in, err := rm.ToConverseStreamInput(&llm.Request{
			Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("hi")}}},
			ResponseFormat: &llm.ResponseFormat{
				Type:       llm.ResponseFormatJSONSchema,
				JSONSchema: &llm.JSONSchema{Name: "p", Schema: []byte(`{"type":"object"}`)},
			},
		})
		require.NoError(t, err)
		require.NotNil(t, in.OutputConfig)
		require.NotNil(t, in.OutputConfig.TextFormat)
	})

	t.Run("no response format leaves outputConfig nil", func(t *testing.T) {
		t.Parallel()

		in, err := rm.ToConverseInput(&llm.Request{
			Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("hi")}}},
		})
		require.NoError(t, err)
		assert.Nil(t, in.OutputConfig)
	})

	t.Run("json object mode is rejected, not silently dropped", func(t *testing.T) {
		t.Parallel()

		_, err := rm.ToConverseInput(&llm.Request{
			Messages:       []llm.Message{{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("hi")}}},
			ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatJSONObject},
		})
		require.ErrorIs(t, err, llm.ErrUnsupportedFeature)
	})
}

// AWS requires strict in additionalModelRequestFields as well as outputConfig.
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-sol.html
func TestRequestMapper_OpenAISchemaStrict(t *testing.T) {
	t.Parallel()

	for _, id := range []string{ModelGPT6AstraGlobal, ModelGPT6AstraUS, ModelGPT6SolGlobal, ModelGPT6SolUS, ModelGPT61SolGlobal, ModelGPT61SolUS, ModelGPT61TerraGlobal, ModelGPT61TerraUS, ModelGPT6LunaGlobal, ModelGPT6LunaUS} {
		t.Run(id, func(t *testing.T) {
			t.Parallel()

			mapper := NewRequestMapper(&Config{APIModelID: id})
			req := &llm.Request{ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatJSONSchema, JSONSchema: &llm.JSONSchema{Name: "answer", Description: "an answer", Schema: json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}`)}}}
			in, err := mapper.ToConverseInput(req)
			require.NoError(t, err)
			stream, err := mapper.ToConverseStreamInput(req)
			offering, ok := Catalog().Lookup(id)
			require.True(t, ok)
			// GPT-6.1 Sol explicitly documents ConverseStream schema support.
			if id == ModelGPT61SolGlobal || id == ModelGPT61SolUS {
				require.NoError(t, err)
				assert.Equal(t, in.OutputConfig, stream.OutputConfig)
				payload, err := stream.AdditionalModelRequestFields.MarshalSmithyDocument()
				require.NoError(t, err)
				assert.JSONEq(t, `{"text":{"format":{"strict":true}}}`, string(payload))
				assert.NotContains(t, offering.Attributes, ModelMetadataStructuredOutputStreaming)
			} else {
				require.ErrorIs(t, err, llm.ErrUnsupportedFeature)
				assert.Equal(t, "false", offering.Attributes[ModelMetadataStructuredOutputStreaming])
			}

			member, ok := in.OutputConfig.TextFormat.Structure.(*types.OutputFormatStructureMemberJsonSchema)
			require.True(t, ok)
			assert.Equal(t, "answer", aws.ToString(member.Value.Name))
			assert.Equal(t, "an answer", aws.ToString(member.Value.Description))

			require.NotNil(t, in.AdditionalModelRequestFields)
			payload, err := in.AdditionalModelRequestFields.MarshalSmithyDocument()
			require.NoError(t, err)
			assert.JSONEq(t, `{"text":{"format":{"strict":true}}}`, string(payload))

			text, err := mapper.ToConverseInput(&llm.Request{ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatText}})
			require.NoError(t, err)
			assert.Nil(t, text.AdditionalModelRequestFields)

			_, err = mapper.ToConverseStreamInput(&llm.Request{ResponseFormat: &llm.ResponseFormat{Type: llm.ResponseFormatText}})
			require.NoError(t, err)
		})
	}
}
