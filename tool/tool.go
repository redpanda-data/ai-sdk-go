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

package tool

import (
	"context"
	"encoding/json"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

// Tool describes an operation a model can request.
type Tool interface {
	// Definition returns the tool's name, description and JSON input schema.
	Definition() llm.ToolDefinition

	// Execute runs the tool once. Wrappers should forward the entire result,
	// including attachments. Return a [ResultError] for a tool-reported failure.
	Execute(ctx context.Context, args json.RawMessage) (Result, error)
}

// Result is the structured output of a tool execution, combining the JSON
// output with optional binary attachments (such as images) or omission records.
type Result struct {
	// Output is the tool's JSON output.
	Output json.RawMessage

	// Attachments are binary payloads (such as images) returned alongside
	// Output, or omission records for attachments whose bytes could not be
	// carried.
	Attachments []llm.Attachment
}

// JSONResult encodes v as a tool result without attachments.
// For already encoded JSON, use Result{Output: data} directly.
func JSONResult(v any) (Result, error) {
	out, err := json.Marshal(v)
	return Result{Output: out}, err
}
