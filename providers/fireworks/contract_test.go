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

package fireworks_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/providers/fireworks"
)

const contractVersion = 5

const (
	contractEffortNone = "none"
	contractSSEDone    = "[DONE]"
)

const (
	contractComplete         = "complete"
	contractCacheRepeat      = "cache_repeat"
	contractCancel           = "cancel"
	contractIncomplete       = "incomplete"
	contractInvalidAuth      = "invalid_auth"
	contractInvalidModel     = "invalid_model"
	contractMalformed        = "malformed"
	contractSystem           = "system"
	contractMultiturn        = "multiturn"
	contractTools            = "tools"
	contractJSON             = "json"
	contractStructured       = "structured"
	contractReasoningHistory = "reasoning_history"
	contractReasoning        = "reasoning"
	contractVision           = "vision"
	contractAdaptive         = "adaptive"
	contractPriority         = "priority"
	contractInvalidFormat    = "json_invalid_format"
	contractInvalidSchema    = "structured_invalid_schema"
	contractInvalidAdaptive  = "adaptive_invalid_mode"
)

var (
	contractLive            = flag.Bool("fireworks-live", false, "run optional direct Fireworks checks; requires credentials and a budget")
	contractRecord          = flag.Bool("fireworks-record", false, "write sanitized exchanges after a successful live run for review")
	contractModel           = flag.String("fireworks-model", "", "limit live native cases to one exact catalog model ID")
	contractOpenAIToolCases = flag.Bool("fireworks-openai-tool-cases", false, "limit live checks to Chat Completions and Responses tool cases for one exact model ID")
	contractRecordOutput    = flag.String("fireworks-record-output", "", "write a successful live recording here for review and manual promotion")
	contractKeyFile         = flag.String("fireworks-key-file", "", "credential file, read only inside the test process")
	contractBudget          = flag.Float64("fireworks-budget-usd", 0, "explicit per-run conservative request spend limit in USD")
)

type contractCase struct {
	Model             string                 `json:"model"`
	API               catalog.WireProtocol   `json:"api"`
	Transport         catalog.WireTransport  `json:"transport"`
	Stream            bool                   `json:"stream"`
	Feature           string                 `json:"feature"`
	Effort            string                 `json:"effort,omitempty"`
	Options           contractRequestOptions `json:"-"`
	replayEffort      *string                `json:"-"`
	replayStrictTools bool                   `json:"-"`
}

func (c contractCase) key() string {
	sum := sha256.Sum256([]byte(strings.Join([]string{c.Model, string(c.API), string(c.Transport), strconv.FormatBool(c.Stream), c.Feature, c.Effort}, "\x00")))
	return hex.EncodeToString(sum[:12])
}

type contractExchange struct {
	Method              string            `json:"method"`
	Authorization       string            `json:"authorization_class"`
	Path                string            `json:"path"`
	RequestHeaders      map[string]string `json:"request_headers"`
	Request             json.RawMessage   `json:"request"`
	Status              int               `json:"status"`
	ResponseHeaders     map[string]string `json:"response_headers"`
	Response            string            `json:"response"`
	Cancelled           bool              `json:"cancelled,omitempty"`
	RequestWritten      bool              `json:"request_written,omitempty"`
	ResponseTruncated   bool              `json:"response_truncated,omitempty"`
	ErrorClass          string            `json:"error_class,omitempty"`
	ElapsedMS           int64             `json:"elapsed_ms,omitempty"`
	StartedAt           time.Time         `json:"started_at,omitzero"`
	ResponseHeaderNames []string          `json:"response_header_names,omitempty"`
}

type contractEvidence struct {
	Case               contractCase              `json:"case"`
	Failed             bool                      `json:"failed,omitempty"`
	Exchanges          []contractExchange        `json:"exchanges"`
	Options            contractRequestOptions    `json:"request_options,omitzero"`
	Capture            contractCaptureProvenance `json:"capture"`
	NativeVerified     bool                      `json:"native_verified"`
	CacheHitObserved   bool                      `json:"cache_hit_observed"`
	FreshInputObserved bool                      `json:"fresh_input_observed"`
}

type contractManifest struct {
	Version                   int                    `json:"version"`
	CapturedAt                time.Time              `json:"captured_at"`
	SDKRevision               string                 `json:"sdk_revision"`
	Scope                     string                 `json:"scope"`
	Blocked                   []string               `json:"blocked"`
	ObservedUSD               float64                `json:"observed_usd,omitempty"`
	KnownRunUSD               float64                `json:"known_run_usd"`
	PriorConservativeUSD      float64                `json:"prior_conservative_usd"`
	CumulativeConservativeUSD float64                `json:"cumulative_conservative_usd"`
	UnresolvedReservationsUSD float64                `json:"unresolved_reservations_usd"`
	Evidence                  []contractEvidence     `json:"evidence"`
	RunKind                   string                 `json:"run_kind,omitempty"`
	Sources                   []contractSourceReport `json:"source_reports,omitempty"`
	MissingCacheBranches      []contractCacheBranch  `json:"missing_cache_branches,omitempty"`
	NativeFailures            []contractCase         `json:"native_failures,omitempty"`
	Supplemental              []contractEvidence     `json:"supplemental_evidence,omitempty"`
	Diagnostics               []contractEvidence     `json:"diagnostic_evidence,omitempty"`
}

func contractActiveOfferings(cat *catalog.Catalog, asOf time.Time, model string) []catalog.Offering {
	var active []catalog.Offering

	for _, o := range cat.All() {
		if cat.At(asOf).IsRetired(o.ID) || (!o.Life.Available.IsZero() && o.Life.Available.After(asOf)) {
			continue
		}

		if model == "" || o.ID == model || slices.Contains(o.Aliases, model) {
			active = append(active, o)
		}
	}

	return active
}

func contractInventoryAt(t *testing.T, cat *catalog.Catalog, asOf time.Time, model string) []contractCase {
	t.Helper()

	var cases []contractCase

	for _, o := range contractActiveOfferings(cat, asOf, model) {
		contractRequireHandledSupport(t, o.Capabilities, o.Reasoning)
		require.NotEmpty(t, o.WireAPIs, "%s has no declared API", o.ID)
		require.True(t, o.Capabilities.Streaming, "%s: stream/nonstream evidence is required", o.ID)
		require.Empty(t, o.Speeds, "%s: speed variants need dedicated evidence", o.ID)
		require.Empty(t, o.Pricing.Default.Brackets, "context brackets require dedicated price/threshold cases")

		for _, override := range o.Pricing.Overrides {
			require.Empty(t, override.RateCard.Brackets, "override context brackets require dedicated cases")
		}

		for _, modality := range o.Modalities.Input {
			require.Contains(t, []catalog.Modality{catalog.ModalityText, catalog.ModalityImage}, modality, "unsupported input modality requires explicit cases")
		}

		for _, modality := range o.Modalities.Output {
			require.Equal(t, catalog.ModalityText, modality, "unsupported output modality requires explicit cases")
		}

		for _, api := range o.WireAPIs {
			support, declared := o.SupportForWireAPI(api)
			require.True(t, declared, "%s: per-API feature declarations are mandatory", o.ID)
			contractRequireHandledSupport(t, support.Capabilities, support.Reasoning)
			require.False(t, support.Capabilities.ToolSearchProtocol != "" || support.Capabilities.Audio, "%s: uncovered per-API capability", o.ID)
			require.False(t, support.Reasoning.Budget, "%s: uncovered manual reasoning budget", o.ID)
			require.False(t, support.Reasoning.ThinkingPrefixCheck, "thinking-prefix preservation requires dedicated cases")
			require.Contains(t, []catalog.WireProtocol{catalog.WireProtocolAnthropicMessages, catalog.WireProtocolOpenAIChatCompletions, catalog.WireProtocolOpenAIResponses}, api.Protocol)
			require.Equal(t, catalog.WireTransportDirect, api.Transport, "only direct upstream capture is supported")

			features := []string{contractComplete, contractIncomplete, contractInvalidAuth, contractInvalidModel, contractMalformed, contractCacheRepeat, contractCancel}
			if support.Capabilities.SystemPrompts {
				features = append(features, contractSystem)
			}

			if support.Capabilities.MultiTurn {
				features = append(features, contractMultiturn)
			}

			if support.Capabilities.Tools {
				features = append(features, contractTools)
			}

			if support.Capabilities.JSONMode {
				features = append(features, contractJSON)
			}

			if support.Capabilities.StructuredOutput {
				features = append(features, contractStructured, contractInvalidSchema)
			}

			if support.Capabilities.Reasoning {
				features = append(features, contractReasoningHistory)
			}

			if support.Capabilities.Vision {
				features = append(features, contractVision)
			}

			if support.Reasoning.Adaptive {
				features = append(features, contractAdaptive)
			}

			for _, override := range o.Pricing.Overrides {
				if override.Match.ServiceTier == llm.ServiceTierPriority {
					if o.Attributes["priority_tier_status"] != "blocked_missing_effective_tier" {
						features = append(features, contractPriority)
					}
				} else {
					require.FailNow(t, "uncovered pricing selector", "%s: %+v", o.ID, override.Match)
				}
			}

			for _, id := range append([]string{o.ID}, o.Aliases...) {
				if model != "" && id != model {
					continue
				}

				for _, stream := range []bool{false, true} {
					for _, feature := range features {
						cases = append(cases, contractCase{Model: id, API: api.Protocol, Transport: api.Transport, Stream: stream, Feature: feature})
					}

					for _, effort := range support.Reasoning.Efforts {
						cases = append(cases, contractCase{Model: id, API: api.Protocol, Transport: api.Transport, Stream: stream, Feature: contractReasoning, Effort: string(effort)})
					}
				}
			}
		}
	}

	require.NotEmpty(t, cases, "an empty catalog cannot satisfy contract acceptance")

	return cases
}

func contractLoadManifest(t *testing.T) contractManifest {
	t.Helper()

	manifest, err := contractLoadManifestAt("testdata/contracts")
	require.NoError(t, err)

	return manifest
}

func contractLoadManifestAt(root string) (contractManifest, error) {
	path := filepath.Join(root, "manifest.json")
	if _, err := os.Stat(path); os.IsNotExist(err) {
		path = filepath.Join(root, "revalidated-evidence.json")
	}

	paths, err := filepath.Glob(filepath.Join(root, "recordings", "*.json"))
	if err != nil {
		return contractManifest{}, err
	}

	var manifest contractManifest

	for n, path := range append([]string{path}, paths...) {
		b, err := os.ReadFile(path)
		if err != nil {
			return contractManifest{}, err
		}

		var report contractManifest
		if err := json.Unmarshal(b, &report); err != nil {
			return contractManifest{}, fmt.Errorf("%s: %w", path, err)
		}

		if n == 0 {
			manifest = report
		} else {
			manifest.Evidence = append(manifest.Evidence, report.Evidence...)
			manifest.Supplemental = append(manifest.Supplemental, report.Supplemental...)
			manifest.Diagnostics = append(manifest.Diagnostics, report.Diagnostics...)
		}
	}

	if len(manifest.Evidence) == 0 {
		return contractManifest{}, errors.New("missing recorded Fireworks regression cases")
	}

	seen := make(map[string]bool, len(manifest.Evidence))
	for _, evidence := range manifest.Evidence {
		if seen[evidence.Case.key()] {
			return contractManifest{}, fmt.Errorf("duplicate recorded case %+v", evidence.Case)
		}

		seen[evidence.Case.key()] = true
	}

	for _, evidence := range append(append(append([]contractEvidence{}, manifest.Evidence...), manifest.Supplemental...), manifest.Diagnostics...) {
		if evidence.Failed {
			return contractManifest{}, errors.New("failed recording is not a regression fixture")
		}

		if len(evidence.Exchanges) == 0 {
			return contractManifest{}, errors.New("recorded case has no exchanges")
		}
	}

	return manifest, nil
}

func TestFireworksContractFixtures(t *testing.T) {
	t.Parallel()
	contractLoadManifest(t)
}

func TestFireworksContractReplay(t *testing.T) {
	t.Parallel()

	manifest := contractLoadManifest(t)
	for _, evidence := range manifest.Evidence {
		t.Run(evidence.Case.key(), func(t *testing.T) {
			t.Parallel()
			contractReplay(t, evidence, 0)
			contractReplay(t, evidence, 3)
		})
	}
}

func contractReplay(t *testing.T, evidence contractEvidence, chunkSize int) {
	t.Helper()
	require.NotEmpty(t, evidence.Exchanges)

	next := 0
	var mu sync.Mutex

	received := make(chan struct{}, len(evidence.Exchanges))

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()

		if next >= len(evidence.Exchanges) {
			t.Error("unmatched replay request")
			w.WriteHeader(http.StatusBadRequest)

			return
		}

		e := evidence.Exchanges[next]
		next++

		body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		if !assert.NoError(t, err) {
			w.WriteHeader(http.StatusBadRequest)
			return
		}

		valid := assert.Equal(t, e.Method, r.Method) && assert.Equal(t, e.Path, r.URL.RequestURI())

		auth := "Bearer replay-only-not-a-credential"
		if e.Authorization == "invalid" {
			auth = "Bearer invalid-contract-probe"
		}

		valid = assert.Equal(t, auth, r.Header.Get("Authorization")) && valid
		for name, value := range e.RequestHeaders {
			valid = assert.Equal(t, value, r.Header.Get(name)) && valid
		}

		valid = assert.Empty(t, r.Header.Get("X-Api-Key")) && assert.Empty(t, r.Header.Get("Cookie")) && valid

		valid = assert.JSONEq(t, string(e.Request), string(body)) && valid
		for name := range r.Header {
			_, declared := e.RequestHeaders[name]
			valid = assert.True(t, declared || name == "Authorization" || name == "User-Agent" || name == "Accept-Encoding" || name == "Content-Length" || name == "Connection", "unexpected replay header %s", name) && valid
		}

		if !valid {
			w.WriteHeader(http.StatusBadRequest)
			return
		}

		if e.Cancelled && e.Status == 0 {
			received <- struct{}{}

			<-r.Context().Done()

			return
		}

		for name, value := range e.ResponseHeaders {
			w.Header().Set(name, value)
		}

		w.WriteHeader(e.Status)

		if e.Cancelled {
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}

			received <- struct{}{}

			<-r.Context().Done()

			return
		}

		if chunkSize == 0 {
			_, err = io.WriteString(w, e.Response)
			assert.NoError(t, err)

			return
		}

		for offset := 0; offset < len(e.Response); offset += chunkSize {
			_, err = io.WriteString(w, e.Response[offset:min(offset+chunkSize, len(e.Response))])
			if !assert.NoError(t, err) {
				return
			}

			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
		}
	}))
	defer server.Close()
	var observed []contractExchange

	c := contractRecordedCase(t, evidence)
	c.Options.CacheSettleMS = 0
	contractExercise(t, c, func(request map[string]any) contractExchange {
		e := contractHTTP(t, server.Client(), server.URL, "replay-only-not-a-credential", c, request, nil, received)
		observed = append(observed, e)

		return e
	})
	mu.Lock()
	consumed := next
	mu.Unlock()
	require.Equal(t, len(evidence.Exchanges), consumed, "unconsumed replay exchange")

	for i, e := range observed {
		require.Equal(t, evidence.Exchanges[i].Response, e.Response, "response/SSE bytes changed")
	}
}

type contractNativeOptions struct {
	Catalog         *catalog.Catalog
	AsOf            time.Time
	Model           string
	Record          bool
	Output          string
	Budget          float64
	Key             string
	BaseURL         string
	Client          *http.Client
	Revision        string
	Cases           []contractCase
	OpenAIToolCases bool
}

func (o contractNativeOptions) validate() error {
	if o.Budget <= 0 || math.IsInf(o.Budget, 0) || math.IsNaN(o.Budget) {
		return errors.New("an explicit finite positive per-run budget is required")
	}

	if o.Record && o.Output == "" {
		return errors.New("recording requires an explicit output path; review before promoting fixtures")
	}

	if o.OpenAIToolCases && o.Model == "" {
		return errors.New("-fireworks-openai-tool-cases requires an explicit -fireworks-model")
	}

	if o.Catalog == nil || len(contractActiveOfferings(o.Catalog, o.AsOf, o.Model)) == 0 {
		return errors.New("no active cases for requested model")
	}

	if o.Key == "" || strings.ContainsAny(o.Key, "\r\n") {
		return errors.New("explicit Fireworks live checks require a single credential value")
	}

	return nil
}

//nolint:tparallel // Paid requests must remain sequential to enforce one in-flight reservation.
func TestFireworksContractLive(t *testing.T) {
	t.Parallel()

	if !*contractLive {
		require.False(t, *contractRecord, "recording requires -fireworks-live")
		t.Skip("opt-in direct upstream checks; no live coverage is claimed by a skip")
	}

	require.False(t, testing.Short(), "live acceptance cannot run in short mode")
	key := os.Getenv("FIREWORKS_API_KEY")
	if *contractKeyFile != "" {
		b, err := os.ReadFile(*contractKeyFile)
		require.NoError(t, err, "cannot read credential file")
		key = strings.TrimSpace(string(b))
	}

	revision, err := exec.CommandContext(t.Context(), "git", "rev-parse", "HEAD").Output()
	require.NoError(t, err)

	opts := contractNativeOptions{
		Catalog: fireworks.Catalog(), AsOf: catalog.Today(), Model: *contractModel, OpenAIToolCases: *contractOpenAIToolCases,
		Record: *contractRecord, Output: *contractRecordOutput, Budget: *contractBudget, Key: key,
		BaseURL: "https://api.fireworks.ai", Revision: strings.TrimSpace(string(revision)),
		Client: &http.Client{Timeout: 90 * time.Second, CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse }},
	}
	require.NoError(t, contractRunNative(t, opts))
}

func contractSelectOpenAIToolCases(cases []contractCase, primary []contractEvidence) []contractCase {
	options := make(map[string]contractRequestOptions, len(primary))
	for _, row := range primary {
		options[row.Case.key()] = row.Options
	}

	var selected []contractCase

	for _, c := range cases {
		if c.Feature == contractTools && (c.API == catalog.WireProtocolOpenAIChatCompletions || c.API == catalog.WireProtocolOpenAIResponses) {
			c.Options = options[c.key()]
			selected = append(selected, c)
		}
	}

	return selected
}

func contractRunNative(t *testing.T, opts contractNativeOptions) error {
	t.Helper()

	if err := opts.validate(); err != nil {
		return err
	}

	cases := contractInventoryAt(t, opts.Catalog, opts.AsOf, opts.Model)
	if opts.Cases != nil {
		selected := make(map[string]bool, len(opts.Cases))
		for _, c := range opts.Cases {
			selected[c.key()] = true
		}

		cases = slices.DeleteFunc(cases, func(c contractCase) bool { return !selected[c.key()] })
		require.NotEmpty(t, cases, "no selected native cases")
	}

	if opts.OpenAIToolCases {
		cases = contractSelectOpenAIToolCases(cases, contractLoadManifest(t).Evidence)
		if len(cases) != 4 {
			return errors.New("expected streaming and nonstreaming tool cases on both OpenAI protocols")
		}
	}

	output := ""
	if opts.Record {
		output = opts.Output
	}

	manifest := contractManifest{Version: contractVersion, CapturedAt: time.Now().UTC(), SDKRevision: opts.Revision, Scope: "sdk_direct_upstream_only", RunKind: "full_matrix", Blocked: []string{"gateway interception, enforcement, spending, tenant isolation and real CLI clients are separate cloudv2 acceptance", "Priority requests are unsupported where effective-tier response attribution is unavailable"}}
	if opts.Model != "" {
		manifest.RunKind = "selected_model"
	}

	if opts.OpenAIToolCases {
		manifest.RunKind = "openai_tool_cases"
	}

	ctx, stop := signal.NotifyContext(t.Context(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	budget := &contractSpend{limit: opts.Budget, ctx: ctx}
	contractPreflight(t, cases, budget)
	contractCheckpoint(t, output, manifest, nil, budget)

	failed := false

	for i, base := range cases {
		c := base
		if !opts.OpenAIToolCases {
			c.Options = contractSemanticOptions(base)
		}
		if contractControlRejection(c.Feature) {
			c.Options.MaxOutputTokens = 16
		}

		if ctx.Err() != nil {
			failed = true
			break
		}

		ok := t.Run(c.key(), func(t *testing.T) {
			evidence := contractEvidence{Case: base, Options: c.Options, Capture: contractCaptureProvenance{TestVersion: contractVersion, CapturedAt: time.Now().UTC(), SDKRevision: manifest.SDKRevision}}
			defer func() {
				evidence.Failed = t.Failed() || t.Skipped()
				evidence.NativeVerified = !evidence.Failed
				manifest.Evidence = append(manifest.Evidence, evidence)
				contractCheckpoint(t, output, manifest, nil, budget)
			}()

			contractExercise(t, c, func(request map[string]any) contractExchange {
				e := contractHTTP(t, opts.Client, opts.BaseURL, opts.Key, c, request, budget)
				safe := contractSanitize(t, e, opts.Key)
				evidence.Exchanges = append(evidence.Exchanges, safe)
				contractCheckpoint(t, output, manifest, &evidence, budget)
				budget.reconcile(t, c, e)
				contractCheckpoint(t, output, manifest, &evidence, budget)
				return e
			})
		})
		if !ok || len(manifest.Evidence) != i+1 || manifest.Evidence[i].Failed {
			failed = true

			if opts.OpenAIToolCases {
				break
			}
		}
	}

	manifest.MissingCacheBranches = contractCacheGaps(t, &manifest, cases)
	for _, evidence := range manifest.Evidence {
		if evidence.Failed {
			manifest.NativeFailures = append(manifest.NativeFailures, evidence.Case)
		}
	}
	contractReportBudget(&manifest, budget)
	contractCheckpoint(t, output, manifest, nil, budget)

	if failed || t.Failed() || len(manifest.NativeFailures) > 0 || len(manifest.Evidence) != len(cases) {
		return errors.New("live contracts failed; success recording unchanged")
	}

	if len(manifest.MissingCacheBranches) > 0 {
		t.Logf("cache hit/fresh branches not observed in this run: %+v", manifest.MissingCacheBranches)
	}
	t.Logf("direct Fireworks acceptance: %d required cases, known new usage estimated USD %.6f, cumulative conservative held USD %.6f; gateway scope excluded", len(cases), budget.known, budget.spent+budget.reserved)

	if opts.Record {
		b, err := json.MarshalIndent(manifest, "", "  ")
		require.NoError(t, err)
		require.False(t, strings.Contains(string(b), opts.Key), "credential leaked into evidence") //nolint:testifylint // Never include the credential in assertion diagnostics.
		contractAtomicWrite(t, output, append(b, '\n'))
	}

	return nil
}

func contractSanitize(t *testing.T, e contractExchange, key string) contractExchange {
	t.Helper()

	for name := range e.ResponseHeaders {
		if contractHeaderKind(name) == "" {
			delete(e.ResponseHeaders, name)
		}
	}

	sanitizeJSON := func(raw string) string {
		var value any
		require.NoError(t, json.Unmarshal([]byte(strings.ReplaceAll(raw, key, "[REDACTED]")), &value))
		contractSanitizeValue(value)
		b, err := json.Marshal(value)
		require.NoError(t, err)

		return string(b)
	}

	e.Request = json.RawMessage(sanitizeJSON(string(e.Request)))
	if strings.Contains(e.ResponseHeaders["Content-Type"], "text/event-stream") {
		lines := strings.Split(e.Response, "\n")
		for i, line := range lines {
			if data, ok := strings.CutPrefix(line, "data:"); ok && strings.TrimSpace(data) != contractSSEDone {
				lines[i] = "data: " + sanitizeJSON(strings.TrimSpace(data))
			}
		}

		e.Response = strings.Join(lines, "\n")
	} else if e.Response != "" {
		e.Response = sanitizeJSON(e.Response)
	}

	return e
}

func contractSanitizeValue(value any) {
	switch value := value.(type) {
	case map[string]any:
		for name, item := range value {
			switch name {
			case "id", "call_id", "tool_use_id", "tool_call_id", "request_id", "item_id", "response_id":
				if text, ok := item.(string); ok {
					sum := sha256.Sum256([]byte(text))
					value[name] = "capture_" + hex.EncodeToString(sum[:12])
				}
			case "created", "created_at", "completed_at":
				value[name] = float64(0)
			default:
				contractSanitizeValue(item)
			}
		}
	case []any:
		for _, item := range value {
			contractSanitizeValue(item)
		}
	}
}

func contractHTTP(t *testing.T, client *http.Client, base, key string, c contractCase, body map[string]any, spend *contractSpend, replayReceived ...<-chan struct{}) contractExchange {
	t.Helper()

	started := time.Now().UTC()

	if stream, ok := body["stream"].(bool); ok {
		c.Stream = stream
	}

	exchange := contractHTTPExchange(t, client, base, key, c, body, spend, replayReceived...)
	exchange.StartedAt = started
	exchange.ElapsedMS = time.Since(started).Milliseconds()

	return exchange
}

//nolint:gosec // Native live checks use a fixed upstream URL; tests inject loopback servers.
func contractHTTPExchange(t *testing.T, client *http.Client, base, key string, c contractCase, body map[string]any, spend *contractSpend, replayReceived ...<-chan struct{}) contractExchange {
	t.Helper()

	b, err := json.Marshal(body)
	require.NoError(t, err)
	require.LessOrEqual(t, len(b), 72*1024, "bounded contract request exceeded limit")

	path := map[catalog.WireProtocol]string{catalog.WireProtocolAnthropicMessages: "/inference/v1/messages", catalog.WireProtocolOpenAIChatCompletions: "/inference/v1/chat/completions", catalog.WireProtocolOpenAIResponses: "/inference/v1/responses"}[c.API]
	require.NotEmpty(t, path)

	if spend != nil {
		spend.reserve(t, c, b, body)
	}

	ctx := t.Context()
	if spend != nil {
		ctx = spend.ctx
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+path, bytes.NewReader(b))
	require.NoError(t, err)

	auth := key
	if c.Feature == contractInvalidAuth {
		auth = "invalid-contract-probe"
	}

	req.Header.Set("Authorization", "Bearer "+auth)

	headers := map[string]string{"Content-Type": "application/json"}
	if c.Feature == contractCacheRepeat {
		headers["X-Session-Affinity"] = "sdk-contract-" + c.key()
	}

	if c.Options.AffinityOverride != "" {
		headers["X-Session-Affinity"] = c.Options.AffinityOverride
	}

	if c.Options.ClaudeSessionID != "" {
		headers["X-Claude-Code-Session-Id"] = c.Options.ClaudeSessionID
	}

	if c.Options.CacheIsolation != "" {
		headers["X-Prompt-Cache-Isolation-Key"] = c.Options.CacheIsolation
	}

	if c.API == catalog.WireProtocolAnthropicMessages {
		headers["Anthropic-Version"] = "2023-06-01"
	}

	for name, value := range headers {
		req.Header.Set(name, value)
	}

	if c.Feature == contractCancel {
		e := contractAbort(t, client, req, b, headers, key, replayReceived...)
		e.Response = strings.ReplaceAll(e.Response, key, "[REDACTED]")

		return e
	}

	authClass := "valid"
	if c.Feature == contractInvalidAuth {
		authClass = "invalid"
	}

	e := contractExchange{Method: http.MethodPost, Authorization: authClass, Path: path, RequestHeaders: headers, Request: b, ResponseHeaders: map[string]string{}}

	resp, err := client.Do(req)
	if err != nil {
		e.ErrorClass = "transport"
		return e
	}
	defer resp.Body.Close()

	e.Status = resp.StatusCode
	e.ResponseHeaders, e.ResponseHeaderNames = contractResponseMetadata(resp.Header, key)
	response, err := io.ReadAll(io.LimitReader(resp.Body, (2<<20)+1))
	redacted := strings.ReplaceAll(string(response), key, "[REDACTED]")

	if err != nil {
		e.ErrorClass = "transport_read"
		e.ResponseTruncated = true
	}

	if len(response) > 2<<20 {
		e.ErrorClass = "response_too_large"
		e.ResponseTruncated = true
	}

	e.Response, _ = contractCancelPrefix([]byte(redacted), resp.Header.Get("Content-Type"))
	if e.Response == "" && redacted != "" {
		e.ErrorClass = "non_json_or_truncated_response"
		e.ResponseTruncated = true
	}

	return e
}
