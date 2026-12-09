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

package vertextest

import "github.com/redpanda-data/ai-sdk-go/providers/vertex"

const (
	// TestGeminiModelName is the Gemini model for the live Vertex tests.
	TestGeminiModelName = vertex.ModelGemini38Flash
	// TestClaudeModelName is the Claude model for the live Vertex tests. It
	// must be a model the test project has granted.
	TestClaudeModelName = vertex.ModelClaudeHaiku55
	// TestClaudeReasoningModelName is the Claude model for reasoning tests,
	// under the same grant as TestClaudeModelName.
	TestClaudeReasoningModelName = vertex.ModelClaudeHaiku55

	// TestProject is the Google Cloud project the live Vertex tests call by
	// default, as the nightly Vertex AI Conformance workflow does.
	TestProject = "cloudv2-testing-project"
)

// GrantedClaudeModels are the Claude models enabled in TestProject's Model
// Garden. Vertex answers any other Claude model with a 404, so add a model
// here only once a GCP admin has enabled it there.
var GrantedClaudeModels = map[string]bool{
	vertex.ModelClaudeHaiku55: true,
	vertex.ModelClaudeHaiku45: true, //nolint:staticcheck // enabled until it retires
	vertex.ModelClaudeSonnet5: true,
}
