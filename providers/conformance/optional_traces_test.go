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

package conformance

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/redpanda-data/ai-sdk-go/catalog"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

type plainFixture struct{ model llm.Model }

func (plainFixture) Name() string                             { return "plain" }
func (f plainFixture) NewStandardModel(*testing.T) llm.Model  { return f.model }
func (f plainFixture) NewReasoningModel(*testing.T) llm.Model { return f.model }
func (plainFixture) Catalog() *catalog.Catalog                { return nil }
func (plainFixture) NewModel(string) (llm.Model, error) {
	return nil, errors.New("plain fixture builds no model by name")
}

type optionalFixture struct {
	plainFixture

	optional bool
}

func (f optionalFixture) ReasoningTracesOptional() bool { return f.optional }

type noTraceModel struct{ llm.Model }

func (noTraceModel) Capabilities() llm.ModelCapabilities {
	return llm.ModelCapabilities{Reasoning: true, Streaming: true}
}

func noTraceResponse() *llm.Response {
	text := strings.Repeat("A consensus algorithm under partition and byzantine faults. ", 10)

	return &llm.Response{
		Message:      llm.Message{Role: llm.RoleAssistant, Content: []llm.Part{llm.NewTextPart(text)}},
		Usage:        &llm.TokenUsage{InputTokens: 100, OutputTokens: 500},
		FinishReason: llm.FinishReasonStop,
	}
}

func (noTraceModel) Generate(context.Context, *llm.Request) (*llm.Response, error) {
	return noTraceResponse(), nil
}

func (noTraceModel) GenerateEvents(context.Context, *llm.Request) iter.Seq2[llm.Event, error] {
	return func(yield func(llm.Event, error) bool) {
		resp := noTraceResponse()
		if !yield(llm.ContentPartEvent{Index: 0, Part: resp.Message.Content[0]}, nil) {
			return
		}

		yield(llm.StreamEndEvent{Response: resp}, nil)
	}
}

func TestReasoningTracesOptional(t *testing.T) {
	t.Parallel()

	assert.False(t, reasoningTracesOptional(plainFixture{}), "a fixture without the method must return traces")
	assert.False(t, reasoningTracesOptional(optionalFixture{optional: false}))
	assert.True(t, reasoningTracesOptional(optionalFixture{optional: true}))
}

func TestReasoningSuiteAcceptsNoTracesWhenOptional(t *testing.T) {
	t.Parallel()

	fixture := optionalFixture{plainFixture: plainFixture{model: noTraceModel{}}, optional: true}

	t.Run("generate", func(t *testing.T) {
		t.Parallel()
		testGenerateWithReasoning(t, fixture)
	})
	t.Run("events", func(t *testing.T) {
		t.Parallel()
		testGenerateEventsWithReasoning(t, fixture)
	})
}
