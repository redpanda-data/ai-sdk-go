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
	"slices"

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

// capToolResult brings a result over the cap under it: live attachments are
// shed from the end first (marked omitted while preserving each attachment's
// name and MIME type), and a text result still over the cap becomes a
// truncation marker. The part's identity and error flag survive; zero cap
// means uncapped.
func capToolResult(part *llm.ToolResponsePart, capTokens int) *llm.ToolResponsePart {
	if capTokens <= 0 || tokens.Part(part) <= capTokens {
		return part
	}

	if toolimage.CountLive(part.Attachments) > 0 {
		textOnly := *part
		textOnly.Attachments = nil

		attTokens := make([]int, len(part.Attachments))
		total := tokens.Part(&textOnly)

		for i, att := range part.Attachments {
			attTokens[i] = tokens.Attachment(att)
			total += attTokens[i]
		}

		attachments := slices.Clone(part.Attachments)
		for i := len(attachments) - 1; i >= 0 && total > capTokens; i-- {
			if attTokens[i] == 0 {
				continue
			}

			attachments[i] = toolimage.Omit(attachments[i], toolimage.ReasonTruncated)
			total -= attTokens[i]
		}

		if total <= capTokens {
			shed := *part
			shed.Attachments = attachments

			return &shed
		}
	}

	replacement := &llm.ToolResponsePart{
		ID:          part.ID,
		Name:        part.Name,
		Result:      marshalMarker(part, markerTruncated),
		IsError:     part.IsError,
		Attachments: toolimage.OmitAll(part.Attachments, toolimage.ReasonTruncated),
	}
	if tokens.Part(replacement) <= capTokens {
		return replacement
	}

	// The descriptive marker may itself be too large for depleted headroom.
	// Keep valid JSON and the tool pairing while using the smallest useful
	// signal. ID, name and IsError remain on the part outside this payload.
	replacement.Result = []byte(`{"truncated":true}`)

	return replacement
}
