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

package bedrock_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/internal/testsuite"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/plugins/retry"
	"github.com/redpanda-data/ai-sdk-go/providers/bedrock"
	"github.com/redpanda-data/ai-sdk-go/providers/bedrock/bedrocktest"
	"github.com/redpanda-data/ai-sdk-go/providers/conformance"
	"github.com/redpanda-data/ai-sdk-go/providers/testutil"
)

// BedrockFixture implements the conformance.Fixture interface for the Bedrock provider.
type BedrockFixture struct {
	provider *bedrock.Provider
	region   string
	// modelName is the bare model ID; the fixture invokes it through the
	// test region's geo inference profile.
	modelName string
	// discovery enables the catalog-wide tests, which only need to run once
	// rather than once per model.
	discovery bool
}

// NewBedrockFixture creates a new Bedrock test fixture.
func NewBedrockFixture(t *testing.T) *BedrockFixture {
	t.Helper()

	bedrocktest.SkipUnlessAWSCredentials(t)

	region := os.Getenv("AWS_REGION")
	if region == "" {
		region = bedrocktest.TestRegion
	}

	ctx := context.Background()

	provider, err := bedrock.NewProvider(ctx, bedrock.WithRegion(region))
	if err != nil {
		t.Fatalf("Failed to create provider: %v", err)
	}

	return &BedrockFixture{
		provider: provider,
		region:   region,
	}
}

func (f *BedrockFixture) Name() string {
	return "Bedrock"
}

func (f *BedrockFixture) NewStandardModel(t *testing.T) llm.Model {
	t.Helper()

	model, err := f.provider.NewModel(f.profileID())
	if err != nil {
		t.Fatalf("Failed to create model %s: %v", f.profileID(), err)
	}

	return retry.WrapModel(model)
}

func (f *BedrockFixture) NewReasoningModel(t *testing.T) llm.Model {
	t.Helper()

	model, err := f.provider.NewModel(f.profileID(),
		bedrock.WithReasoningEffort(bedrock.ReasoningEffortHigh),
		bedrock.WithMaxTokens(32768),
	)
	if err != nil {
		t.Skipf("No reasoning model available: %v", err)
		return nil
	}

	return retry.WrapModel(model)
}

func (f *BedrockFixture) Catalog() *catalog.Catalog {
	if !f.discovery {
		return nil
	}

	return regionCatalog(f.provider.Catalog(), f.region)
}

// regionCatalog rebuilds full with only the variants reachable from region.
// The catalog exposes one entry per inference profile (global. and each geo).
// Conformance runs in a single AWS region with limited IAM, so it gets only
// the matching geo profile (e.g. "us." when running in us-east-1). Other geo
// profiles fail with ValidationException (cross-geography from a single
// entry-point region) and the global. profile resolves to foundation-model
// ARNs that the CI's SCP explicitly denies. Per-variant catalog correctness is
// covered by unit tests in provider_test.go.
func regionCatalog(full *catalog.Catalog, region string) *catalog.Catalog {
	geoPrefix := bedrock.InferenceProfileRegion(region) + "."

	var entries []catalog.Entry

	for _, o := range full.All() {
		// Fable 5 requires Bedrock provider data sharing. Keep the generic
		// all-model conformance loop on models that CI can fully generate with;
		// the dedicated Fable integration below still verifies Bedrock wiring by
		// accepting either a successful response or AWS's explicit Fable access gate.
		if o.Attributes[bedrock.ModelMetadataRequiresProviderDataSharing] == "true" {
			continue
		}

		if strings.HasPrefix(o.ID, geoPrefix) {
			// Conformance never reads replacements, and Bedrock's name a
			// model's global. copy, which this subset can't hold.
			e := o.Entry
			e.Life.ReplacedBy = ""
			entries = append(entries, e)
		}
	}

	return catalog.MustNew(full.Provider(), entries)
}

// TestRegionCatalogBuildsWithGlobalReplacement builds the conformance catalog
// without credentials, so a catalog it can't build fails in every CI run, not
// only in the keyed one.
func TestRegionCatalogBuildsWithGlobalReplacement(t *testing.T) {
	t.Parallel()

	entries := make([]catalog.Entry, 0, bedrock.Catalog().Len())
	for _, o := range bedrock.Catalog().All() {
		if o.ID == bedrock.ModelClaudeSonnet45US {
			o.Life.ReplacedBy = bedrock.ModelClaudeSonnet55Global
		}

		entries = append(entries, o.Entry)
	}

	full := catalog.MustNew(bedrock.ProviderName, entries)

	var sub *catalog.Catalog

	require.NotPanics(t, func() { sub = regionCatalog(full, bedrocktest.TestRegion) })

	_, ok := sub.Lookup(bedrock.ModelClaudeSonnet45US)
	assert.True(t, ok, "the deprecated model stays in the subset")
}

func TestModelRequiresProviderDataSharing(t *testing.T) {
	t.Parallel()

	fable, ok := bedrock.Catalog().Lookup(bedrock.ModelClaudeFable5US)
	require.True(t, ok)
	assert.Equal(t, "true", fable.Attributes[bedrock.ModelMetadataRequiresProviderDataSharing],
		"Fable 5 must be flagged as requiring provider data sharing")

	sonnet, ok := bedrock.Catalog().Lookup(bedrock.ModelClaudeSonnet46US)
	require.True(t, ok)
	assert.Empty(t, sonnet.Attributes[bedrock.ModelMetadataRequiresProviderDataSharing],
		"models without the data-sharing requirement must not be flagged")
}

func TestIsProviderDataSharingGate(t *testing.T) {
	t.Parallel()

	err := &llm.ProviderError{
		Base:    llm.ErrInvalidInput,
		Code:    "ValidationException",
		Message: "provider rejected request because data retention is not enabled",
	}

	if !isProviderDataSharingGate(err) {
		t.Fatal("expected provider data sharing gate to be detected")
	}
}

func TestIsFableAccessGate(t *testing.T) {
	t.Parallel()

	err := &llm.ProviderError{
		Base:    llm.ErrAPICall,
		Code:    "AccessDeniedException",
		Message: "access denied",
	}

	if !isFableAccessGate(err) {
		t.Fatal("expected Fable access gate to be detected")
	}
}

func TestBedrockFable5Invocation_Integration(t *testing.T) {
	t.Parallel()

	bedrocktest.SkipUnlessAWSCredentials(t)

	region := os.Getenv("AWS_REGION")
	if region == "" {
		region = bedrocktest.TestRegion
	}

	testutil.SkipIfRetired(t, bedrock.Catalog(), bedrock.InferenceProfileRegion(region)+"."+bedrock.ModelClaudeFable5)

	provider, err := bedrock.NewProvider(context.Background(), bedrock.WithRegion(region))
	if err != nil {
		t.Fatalf("Failed to create provider: %v", err)
	}

	model, err := provider.NewModel(bedrock.ModelClaudeFable5, bedrock.WithMaxTokens(16))
	if err != nil {
		t.Fatalf("Failed to create Fable 5 model: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	resp, err := model.Generate(ctx, &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Reply with ok.")),
		},
	})
	if err != nil {
		if isFableAccessGate(err) {
			t.Skipf("Fable 5 reached Bedrock but account is not enabled for Fable access: %v", err)
		}

		t.Fatalf("Fable 5 Bedrock invocation failed: %v", err)
	}

	if resp == nil {
		t.Fatal("Fable 5 Bedrock invocation returned nil response")
	}
}

func TestBedrockAdaptiveThinking_Integration(t *testing.T) {
	t.Parallel()

	fixture := NewBedrockFixture(t)

	testutil.SkipIfRetired(t, bedrock.Catalog(), bedrock.InferenceProfileRegion(fixture.region)+"."+bedrock.ModelClaudeOpus47)

	model, err := fixture.provider.NewModel(
		bedrock.ModelClaudeOpus47,
		bedrock.WithReasoningEffort(bedrock.ReasoningEffortLow),
	)
	if err != nil {
		t.Fatalf("Failed to create adaptive thinking model: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	resp, err := retry.WrapModel(model).Generate(ctx, &llm.Request{
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("Reply with ok.")),
		},
	})
	if err != nil {
		t.Fatalf("Adaptive thinking Bedrock invocation failed: %v", err)
	}

	if resp == nil || resp.TextContent() == "" {
		t.Fatal("Adaptive thinking Bedrock invocation returned no text")
	}
}

// TestBedrockChatWithoutItsTools_Integration continues a chat after the agent
// lost the tool that the history calls, and again after the tool is back. The
// second question makes the model reason, so that a signed block from the turn
// without tools is replayed.
func TestBedrockChatWithoutItsTools_Integration(t *testing.T) {
	t.Parallel()

	fixture := NewBedrockFixture(t)

	sonnet5 := bedrock.InferenceProfileRegion(fixture.region) + "." + bedrock.ModelClaudeSonnet5

	for _, name := range []string{sonnet5, bedrocktest.TestModelName} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			testutil.SkipIfRetired(t, bedrock.Catalog(), name)

			base, err := fixture.provider.NewModel(name, bedrock.WithReasoningEffort(bedrock.ReasoningEffortHigh))
			require.NoError(t, err)

			model := retry.WrapModel(base)

			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
			defer cancel()

			tools := []llm.ToolDefinition{{
				Name:        "get_ticket",
				Description: "Reads a ticket by number.",
				Parameters:  json.RawMessage(`{"type":"object","properties":{"number":{"type":"integer"}},"required":["number"]}`),
			}}
			question := llm.NewMessage(llm.RoleUser, llm.NewTextPart(
				"Call get_ticket for ticket 11, then summarize it.",
			))

			resp, err := model.Generate(ctx, &llm.Request{Messages: []llm.Message{question}, Tools: tools})
			require.NoError(t, err)

			calls := resp.Message.ToolRequests()
			require.NotEmpty(t, calls, "the model must call the tool to set up the history")

			results := make([]llm.Part, 0, len(calls))
			for _, call := range calls {
				results = append(results, llm.NewToolResponsePart(call.ID, call.Name, json.RawMessage(`{"title":"VPN drops hourly"}`), false))
			}

			results = append(results, llm.NewTextPart(
				"Also find the smallest prime p above 200 where p+2 and p+6 are also prime. Give only the number."))
			history := []llm.Message{question, resp.Message, llm.NewMessage(llm.RoleUser, results...)}

			resp, err = model.Generate(ctx, &llm.Request{Messages: history})
			require.NoError(t, err)
			assert.NotEmpty(t, resp.TextContent())

			history = slices.Concat(history, []llm.Message{resp.Message, llm.NewMessage(llm.RoleUser, llm.NewTextPart("Thanks. Say bye."))})

			resp, err = model.Generate(ctx, &llm.Request{Messages: history, Tools: tools})
			require.NoError(t, err)
			assert.NotEmpty(t, resp.TextContent())
		})
	}
}

func isProviderDataSharingGate(err error) bool {
	var providerErr *llm.ProviderError
	if !errors.As(err, &providerErr) {
		return false
	}

	if providerErr.Code != "ValidationException" {
		return false
	}

	message := strings.ToLower(providerErr.Message)

	return strings.Contains(message, "data retention") || strings.Contains(message, "provider_data")
}

func isAccessDeniedGate(providerErr *llm.ProviderError) bool {
	return providerErr.Code == "AccessDeniedException"
}

func isFableAccessGate(err error) bool {
	var providerErr *llm.ProviderError
	if !errors.As(err, &providerErr) {
		return false
	}

	return isProviderDataSharingGate(err) || isAccessDeniedGate(providerErr)
}

func (f *BedrockFixture) NewModel(modelName string) (llm.Model, error) {
	return f.provider.NewModel(modelName)
}

// profileID returns the geo inference profile for the fixture's model in
// the test region, e.g. "us." + the bare ID in us-east-1.
func (f *BedrockFixture) profileID() string {
	return bedrock.InferenceProfileRegion(f.region) + "." + f.modelName
}

// TestBedrockConformance_Integration runs the generic conformance test suite for the Bedrock provider.
func TestBedrockConformance_Integration(t *testing.T) {
	t.Parallel()

	modelsToTest := []string{
		bedrock.ModelClaudeSonnet55,
		bedrock.ModelClaudeOpus55,
		bedrock.ModelClaudeHaiku55,
	}

	for i, modelName := range modelsToTest {
		t.Run(modelName, func(t *testing.T) {
			t.Parallel()

			fixture := NewBedrockFixture(t)
			fixture.modelName = modelName
			fixture.discovery = i == 0
			testsuite.Run(t, conformance.NewSuite(fixture))
		})
	}
}
