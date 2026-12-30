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
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/redpanda-data/ai-sdk-go/tool"
)

type searchRoundTrip func(*http.Request) (*http.Response, error)

func (f searchRoundTrip) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func TestSearchToolFromEnv(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		env  map[string]string
		want string
	}{
		{name: "keenable only", env: map[string]string{"KEENABLE_API_KEY": "k"}, want: "keenable:k"},
		{name: "both keys", env: map[string]string{"KEENABLE_API_KEY": "k", "TAVILY_API_KEY": "t"}, want: "keenable:k"},
		{name: "tavily only", env: map[string]string{"TAVILY_API_KEY": "t"}, want: "tavily:t"},
		{name: "pin tavily", env: map[string]string{"KEENABLE_API_KEY": "k", "TAVILY_API_KEY": "t", "WEB_SEARCH_PROVIDER": "tavily"}, want: "tavily:t"},
		{name: "pin keenable", env: map[string]string{"KEENABLE_API_KEY": "k", "TAVILY_API_KEY": "t", "WEB_SEARCH_PROVIDER": "keenable"}, want: "keenable:k"},
		{name: "no keys", env: map[string]string{}, want: "error"},
		{name: "pinned keenable without key", env: map[string]string{"TAVILY_API_KEY": "t", "WEB_SEARCH_PROVIDER": "keenable"}, want: "error"},
		{name: "pinned tavily without key", env: map[string]string{"KEENABLE_API_KEY": "k", "WEB_SEARCH_PROVIDER": "tavily"}, want: "error"},
		{name: "unknown provider", env: map[string]string{"KEENABLE_API_KEY": "k", "WEB_SEARCH_PROVIDER": "other"}, want: "error"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got, err := searchToolFromEnv(func(key string) string { return tt.env[key] })
			actual := "unexpected"
			switch v := got.(type) {
			case *KeenableSearchTool:
				actual = "keenable:" + v.apiKey
			case *WebSearchTool:
				actual = "tavily:" + v.apiKey
			}
			if err != nil {
				actual = "error"
			}
			if actual != tt.want {
				t.Fatalf("got %s (%v), want %s", actual, err, tt.want)
			}
		})
	}
}

func mockSearchResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Status:     fmt.Sprintf("%d %s", status, http.StatusText(status)),
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestKeenableSearch(t *testing.T) {
	t.Parallel()
	k := NewKeenableSearchTool("test-key")
	if k.client.Timeout <= 0 {
		t.Fatal("keenable client must have a timeout")
	}
	var gotMethod, gotURL, gotKey, gotType string
	var gotBody map[string]any
	k.client.Transport = searchRoundTrip(func(r *http.Request) (*http.Response, error) {
		gotMethod, gotURL = r.Method, r.URL.String()
		gotKey, gotType = r.Header.Get("X-API-Key"), r.Header.Get("Content-Type")
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			return nil, err
		}
		return mockSearchResponse(http.StatusOK, `{"results":[
			{"title":"First title","url":"https://example.com/one","snippet":"First snippet"},
			{"title":"Second title","url":"https://example.com/two","snippet":"Second snippet"}]}`), nil
	})

	res, err := k.Execute(context.Background(), json.RawMessage(`{"query":"go search"}`))
	if err != nil {
		t.Fatal(err)
	}
	if gotMethod != http.MethodPost || gotURL != keenableSearchURL || gotKey != "test-key" || gotType != "application/json" {
		t.Fatalf("unexpected request: %s %s key=%q type=%q", gotMethod, gotURL, gotKey, gotType)
	}
	if gotBody["query"] != "go search" || gotBody["mode"] != "realtime" || gotBody["disable_cards"] != true ||
		gotBody["max_results"] != float64(5) || gotBody["snippet_max_length"] != float64(1000) {
		t.Fatalf("unexpected body: %v", gotBody)
	}
	var out WebSearchOutput
	if err := json.Unmarshal(res.Output, &out); err != nil {
		t.Fatal(err)
	}
	want := []SearchResult{
		{Title: "First title", URL: "https://example.com/one", Snippet: "First snippet"},
		{Title: "Second title", URL: "https://example.com/two", Snippet: "Second snippet"},
	}
	if out.Query != "go search" || len(out.Results) != len(want) {
		t.Fatalf("unexpected output: %s", res.Output)
	}
	for i := range want {
		if out.Results[i] != want[i] {
			t.Errorf("result %d: got %+v, want %+v", i, out.Results[i], want[i])
		}
	}
}

func TestKeenableSearchErrors(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		status  int
		body    string
		err     error
		wantErr bool
	}{
		{name: "empty results", status: 200, body: `{"results":[]}`},
		{name: "missing results", status: 200, body: `{}`, wantErr: true},
		{name: "null results", status: 200, body: `{"results":null}`, wantErr: true},
		{name: "wrong results type", status: 200, body: `{"results":{}}`, wantErr: true},
		{name: "invalid json", status: 200, body: "not json", wantErr: true},
		{name: "http error", status: 429, body: `{"results":[]}`, wantErr: true},
		{name: "oversized", status: 200, body: strings.Repeat(" ", maxFetchBytes+1), wantErr: true},
		{name: "timeout", err: context.DeadlineExceeded, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			k := NewKeenableSearchTool("test-key")
			k.client.Transport = searchRoundTrip(func(*http.Request) (*http.Response, error) {
				if tt.err != nil {
					return nil, tt.err
				}
				return mockSearchResponse(tt.status, tt.body), nil
			})
			var _ tool.Tool = k
			_, err := k.Execute(context.Background(), json.RawMessage(`{"query":"go search"}`))
			if (err != nil) != tt.wantErr {
				t.Fatalf("error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestTavilySearchFallback(t *testing.T) {
	t.Parallel()
	tav := NewWebSearchTool("tavily-key")
	var gotURL string
	var gotBody map[string]any
	tav.client.Transport = searchRoundTrip(func(r *http.Request) (*http.Response, error) {
		gotURL = r.URL.String()
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			return nil, err
		}
		return mockSearchResponse(http.StatusOK, `{"results":[{"title":"Title","url":"https://example.com","content":"Content"}]}`), nil
	})
	res, err := tav.Execute(context.Background(), json.RawMessage(`{"query":"go search"}`))
	if err != nil {
		t.Fatal(err)
	}
	if gotURL != "https://api.tavily.com/search" || gotBody["api_key"] != "tavily-key" {
		t.Fatalf("unexpected tavily request: %s %v", gotURL, gotBody)
	}
	if !strings.Contains(string(res.Output), "https://example.com") {
		t.Fatalf("unexpected output: %s", res.Output)
	}
}
