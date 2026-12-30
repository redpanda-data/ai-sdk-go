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

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/tool"
)

const (
	keenableSearchURL  = "https://api.keenable.ai/v1/search"
	searchMaxResults   = 5
	searchSnippetLimit = 1000
)

// KeenableSearchTool searches the web via the Keenable API (https://keenable.ai).
type KeenableSearchTool struct {
	apiKey string
	client *http.Client
}

func NewKeenableSearchTool(apiKey string) *KeenableSearchTool {
	return &KeenableSearchTool{apiKey: apiKey, client: &http.Client{Timeout: 20 * time.Second}}
}

func (t *KeenableSearchTool) Definition() llm.ToolDefinition {
	return (&WebSearchTool{}).Definition()
}

func (t *KeenableSearchTool) Execute(ctx context.Context, args json.RawMessage) (tool.Result, error) {
	var in WebSearchInput
	if err := json.Unmarshal(args, &in); err != nil {
		return tool.Result{}, fmt.Errorf("invalid input: %w", err)
	}
	if strings.TrimSpace(in.Query) == "" {
		return tool.Result{}, fmt.Errorf("query must not be empty")
	}

	reqBody, err := json.Marshal(map[string]any{
		"query":              in.Query,
		"max_results":        searchMaxResults,
		"mode":               "realtime",
		"snippet_max_length": min(10000, max(180, searchSnippetLimit)),
		"disable_cards":      true,
	})
	if err != nil {
		return tool.Result{}, fmt.Errorf("encoding keenable request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, keenableSearchURL, bytes.NewReader(reqBody))
	if err != nil {
		return tool.Result{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-API-Key", t.apiKey)

	resp, err := t.client.Do(req)
	if err != nil {
		return tool.Result{}, fmt.Errorf("keenable search failed: %w", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxFetchBytes+1))
	if err != nil {
		return tool.Result{}, fmt.Errorf("reading keenable response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return tool.Result{}, fmt.Errorf("keenable search returned %s", resp.Status)
	}
	if len(body) > maxFetchBytes {
		return tool.Result{}, fmt.Errorf("keenable response exceeds %d bytes", maxFetchBytes)
	}

	var data struct {
		Results []struct {
			Title   string `json:"title"`
			URL     string `json:"url"`
			Snippet string `json:"snippet"`
		} `json:"results"`
	}
	if err := json.Unmarshal(body, &data); err != nil {
		return tool.Result{}, fmt.Errorf("decoding keenable response: %w", err)
	}
	if data.Results == nil {
		return tool.Result{}, fmt.Errorf("keenable response has no results array")
	}
	out := WebSearchOutput{Query: in.Query, Results: make([]SearchResult, 0, len(data.Results))}
	for _, r := range data.Results {
		out.Results = append(out.Results, SearchResult{Title: r.Title, URL: r.URL, Snippet: r.Snippet})
	}
	return tool.JSONResult(out)
}

// searchToolFromEnv prefers Keenable when its key is set and otherwise uses Tavily.
func searchToolFromEnv(getenv func(string) string) (tool.Tool, error) {
	provider := strings.ToLower(strings.TrimSpace(getenv("WEB_SEARCH_PROVIDER")))
	keenableKey := strings.TrimSpace(getenv("KEENABLE_API_KEY"))
	tavilyKey := getenv("TAVILY_API_KEY")

	switch provider {
	case "", "auto":
		if keenableKey != "" {
			return NewKeenableSearchTool(keenableKey), nil
		}
	case "keenable":
		if keenableKey == "" {
			return nil, fmt.Errorf("KEENABLE_API_KEY is required for WEB_SEARCH_PROVIDER=keenable")
		}
		return NewKeenableSearchTool(keenableKey), nil
	case "tavily":
		// Use the existing Tavily tool below.
	default:
		return nil, fmt.Errorf("unsupported WEB_SEARCH_PROVIDER %q (use auto, keenable, or tavily)", provider)
	}

	if tavilyKey == "" {
		if provider == "tavily" {
			return nil, fmt.Errorf("TAVILY_API_KEY is required for web_search (get a key at https://app.tavily.com)")
		}
		return nil, fmt.Errorf("KEENABLE_API_KEY or TAVILY_API_KEY is required for web_search (get a key at https://keenable.ai or https://app.tavily.com)")
	}
	return NewWebSearchTool(tavilyKey), nil
}
