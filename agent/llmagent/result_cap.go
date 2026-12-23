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

package llmagent

import (
	"github.com/redpanda-data/ai-sdk-go/agent/llmagent/internal/tokens"
	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

// Burst division: capping fresh tool results at collection time, before they
// enter the history. Compaction (compaction.go) never touches the unread
// frontier, so the only defense against a parallel burst of oversized results
// is to cap each one as it is collected.

// minimumResultCapTokens keeps a depleted dynamic budget distinct from the
// public zero value, which means uncapped.
const minimumResultCapTokens = 1

// effectiveResultCap divides the remaining budget across a turn's tool calls
// before any tool runs, so a parallel burst cannot assemble an unfittable
// frontier. The same cap applies to every result independently of completion
// order. Without compaction the configured limit applies as-is; zero means
// uncapped.
func (a *LLMAgent) effectiveResultCap(countedRequest, numCalls int) int {
	capTokens := a.config.toolResultLimit

	if a.config.compaction == nil || numCalls == 0 {
		return capTokens
	}

	headroom := a.deriveContextBudget().hardLimit - countedRequest - tokens.PerMessageOverhead

	perCall := headroom / numCalls
	if capTokens == 0 || perCall < capTokens {
		capTokens = perCall
	}

	return max(capTokens, minimumResultCapTokens)
}

// capToolResult prioritizes JSON, then usable attachments and their notes.
// Oversized JSON becomes a truncation marker. A zero cap means uncapped.
func capToolResult(part *llm.ToolResponsePart, capTokens int) *llm.ToolResponsePart {
	if capTokens <= 0 || tokens.Part(part) <= capTokens {
		return part
	}

	out := *part
	out.Attachments = nil

	attachments := part.Attachments
	if tokens.Part(&out) > capTokens {
		out.Result = marshalMarker(part, markerTruncated)
		if tokens.Part(&out) > capTokens {
			out.Result = []byte(`{"truncated":true}`)
		}

		attachments = toolimage.OmitAll(attachments, llm.OmissionTruncated)
	}

	out.Attachments = toolimage.Fit(attachments, capTokens-tokens.Part(&out), llm.OmissionTruncated)

	return &out
}
