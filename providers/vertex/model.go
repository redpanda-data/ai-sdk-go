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

package vertex

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	anthropicsdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
	"google.golang.org/genai"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/providers/anthropic"
	"github.com/redpanda-data/ai-sdk-go/providers/google"
)

// NewModel returns an llm.Model for a catalogued Vertex model at the
// provider's project and location. The model reports gcp.vertex and this
// package's offering.
//
// It needs WithProject, WithLocation and WithHTTPClient. It does not check
// IsModelAvailableAtLocation. A model not listed at the location still
// builds, and Vertex answers the first call.
func (p *Provider) NewModel(modelName string, opts ...Option) (llm.Model, error) {
	offering, ok := Catalog().Resolve(modelName)
	if !ok {
		return nil, fmt.Errorf("vertex: unsupported model %s", modelName)
	}

	cfg := &modelConfig{}
	for _, opt := range opts {
		err := opt(cfg)
		if err != nil {
			return nil, fmt.Errorf("vertex: invalid option for %s: %w", modelName, err)
		}
	}

	err := p.checkReadyForModels()
	if err != nil {
		return nil, err
	}

	switch publisher := offering.Facts().Publisher; publisher {
	case catalog.PublisherGoogle:
		return p.newGeminiModel(modelName, offering, cfg)
	case catalog.PublisherAnthropic:
		return p.newClaudeModel(modelName, offering, cfg)
	case catalog.PublisherAmazon, catalog.PublisherMeta, catalog.PublisherMistral, catalog.PublisherOpenAI:
		return nil, fmt.Errorf("vertex: model %s is published by %q, which this package cannot call", modelName, publisher)
	default:
		return nil, fmt.Errorf("vertex: model %s is published by %q, which this package cannot call", modelName, publisher)
	}
}

func (p *Provider) checkReadyForModels() error {
	switch {
	case p.project == "":
		return errors.New("vertex: a model needs a project; use WithProject")
	case p.location == "":
		return errors.New("vertex: a model needs a location; use WithLocation")
	case p.httpClient == nil:
		return errors.New("vertex: a model needs an authenticating HTTP client; use WithHTTPClient")
	}

	return nil
}

// genaiAPIVersion pins the Vertex API version. genai defaults the Vertex
// backend to v1beta1, and v1 matches the Claude path below.
const genaiAPIVersion = "v1"

func (p *Provider) newGeminiModel(modelName string, offering catalog.Offering, cfg *modelConfig) (llm.Model, error) {
	if cfg.thinkingBudget != nil {
		return nil, fmt.Errorf("vertex: %s takes a reasoning effort, not a thinking budget", modelName)
	}

	ctx := context.Background()

	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		Project:    p.project,
		Location:   p.location,
		HTTPClient: p.httpClient,
		HTTPOptions: genai.HTTPOptions{
			BaseURL:    p.endpoint(),
			APIVersion: genaiAPIVersion,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("vertex: build genai client: %w", err)
	}

	provider, err := google.NewProviderWithClient(ctx, client)
	if err != nil {
		return nil, fmt.Errorf("vertex: %w", err)
	}

	// The request names the catalog ID, as the Claude path does, so a model
	// reached by alias or snapshot reaches the AI Gateway under one name.
	opts := []google.Option{google.WithCustomModelName(offering.ID)}
	if cfg.reasoningEffort != nil {
		opts = append(opts, google.WithReasoningEffort(*cfg.reasoningEffort))
	}

	return provider.NewModelFromOffering(modelName, offering, opts...)
}

// anthropicVersion is the anthropic_version Vertex requires in a Claude
// request body. It is not Bedrock's value. A body sent with Bedrock's value
// is refused with "Invalid API version".
const anthropicVersion = "vertex-2023-10-16"

// anthropicMessagesPath is the path suffix the Anthropic SDK builds for a
// Messages call. The middleware matches it as a suffix, because a gateway
// base URL carries a path of its own.
const anthropicMessagesPath = "/v1/messages"

func (p *Provider) newClaudeModel(modelName string, offering catalog.Offering, cfg *modelConfig) (llm.Model, error) {
	client := anthropicsdk.NewClient(
		option.WithBaseURL(p.endpoint()+"/"),
		option.WithHTTPClient(p.httpClient),
		option.WithMiddleware(p.rawPredictMiddleware(offering.ID)),
	)

	provider, err := anthropic.NewProviderWithClient(&client)
	if err != nil {
		return nil, fmt.Errorf("vertex: %w", err)
	}

	var opts []anthropic.Option
	if cfg.reasoningEffort != nil {
		opts = append(opts, anthropic.WithReasoningEffort(*cfg.reasoningEffort))
	}

	if cfg.thinkingBudget != nil {
		budget := *cfg.thinkingBudget
		limit := int64(offering.Constraints.MaxOutputTokens)

		// Claude refuses a request whose thinking budget is not below
		// max_tokens, so the budget must leave room for an answer.
		if budget >= limit {
			return nil, fmt.Errorf("vertex: thinking budget %d leaves no room for an answer within %s's %d output tokens", budget, modelName, limit)
		}

		opts = append(opts, anthropic.WithThinkingBudget(budget))
		if budget+claudeAnswerTokens > claudeDefaultMaxTokens {
			opts = append(opts, anthropic.WithMaxTokens(int(min(budget+claudeAnswerTokens, limit))))
		}
	}

	return provider.NewModelFromOffering(modelName, offering, opts...)
}

// claudeDefaultMaxTokens is the max_tokens the anthropic provider sends when
// none is set (defaultMaxTokens in providers/anthropic).
const claudeDefaultMaxTokens = 16384

// claudeAnswerTokens is the room max_tokens keeps for the answer above a
// thinking budget that would not fit under claudeDefaultMaxTokens.
const claudeAnswerTokens = 4096

// rawPredictMiddleware turns an Anthropic Messages request into a Vertex
// publisher request. It drops any credential header the Anthropic SDK took
// from the environment (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN). The
// provider's HTTP client sets the only credential, after this middleware
// runs. A /v1/messages/count_tokens request passes through unrewritten.
func (p *Provider) rawPredictMiddleware(model string) option.Middleware {
	return func(r *http.Request, next option.MiddlewareNext) (*http.Response, error) {
		r.Header.Del("X-Api-Key")
		r.Header.Del("Authorization")

		prefix, matched := strings.CutSuffix(r.URL.Path, anthropicMessagesPath)
		if r.Body == nil || r.Method != http.MethodPost || !matched {
			return next(r)
		}

		body, err := io.ReadAll(r.Body)
		_ = r.Body.Close()

		if err != nil {
			return nil, fmt.Errorf("vertex: read request body: %w", err)
		}

		body, err = versionFirst(body)
		if err != nil {
			return nil, err
		}

		verb := "rawPredict"
		if gjson.GetBytes(body, "stream").Bool() {
			verb = "streamRawPredict"
		}

		body, err = sjson.DeleteBytes(body, "model")
		if err != nil {
			return nil, fmt.Errorf("vertex: delete model from body: %w", err)
		}

		r.URL.Path = prefix + "/v1/projects/" + p.project + "/locations/" + p.location +
			"/publishers/anthropic/models/" + model + ":" + verb
		// This drops the ?beta=true that the SDK's beta Messages path adds,
		// which is not a Vertex parameter.
		r.URL.RawQuery = ""

		// GetBody too, so a rewind by net/http, on a redirect or an HTTP/2
		// retry, resends the rewritten body and not the SDK's original one.
		r.Body = io.NopCloser(bytes.NewReader(body))
		r.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(body)), nil
		}
		r.ContentLength = int64(len(body))

		return next(r)
	}
}

// versionFirst returns body with anthropic_version as its first field,
// keeping a value the caller set and adding anthropicVersion otherwise. Vertex
// answers a multi-megabyte body whose anthropic_version comes last with 404
// "Publisher model ... was not found" rather than the 400 "prompt is too
// long" that maps to llm.ErrContextOverflow (claude-sonnet-5, 2026-12-07).
func versionFirst(body []byte) ([]byte, error) {
	version := anthropicVersion
	if v := gjson.GetBytes(body, "anthropic_version"); v.Exists() {
		version = v.String()

		trimmed, err := sjson.DeleteBytes(body, "anthropic_version")
		if err != nil {
			return nil, fmt.Errorf("vertex: move anthropic_version: %w", err)
		}

		body = trimmed
	}

	rest := bytes.TrimLeft(body, " \t\r\n")
	if len(rest) == 0 || rest[0] != '{' {
		return nil, errors.New("vertex: a Claude request body must be a JSON object")
	}

	field, err := json.Marshal(version)
	if err != nil {
		return nil, fmt.Errorf("vertex: encode anthropic_version: %w", err)
	}

	out := make([]byte, 0, len(rest)+len(field)+24)
	out = append(out, `{"anthropic_version":`...)
	out = append(out, field...)

	if inner := bytes.TrimLeft(rest[1:], " \t\r\n"); len(inner) > 0 && inner[0] != '}' {
		out = append(out, ',')
	}

	return append(out, rest[1:]...), nil
}
