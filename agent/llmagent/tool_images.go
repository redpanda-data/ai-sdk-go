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

// modelAcceptsToolImages reports whether the agent's model can receive image
// attachments. A nil model (only possible in unit tests constructing LLMAgent
// literals directly) defaults to accepting them so helper tests stay concise.
func (a *LLMAgent) modelAcceptsToolImages() bool {
	if a.config.model == nil {
		return true
	}

	return a.config.model.Capabilities().Vision
}

// withoutAttachments returns a copy of part with every live attachment marked
// omitted using reason. Returns part unchanged when it carries no live bytes.
func withoutAttachments(part *llm.ToolResponsePart, reason string) *llm.ToolResponsePart {
	if toolimage.CountLive(part.Attachments) == 0 {
		return part
	}

	out := *part
	out.Attachments = toolimage.OmitAll(part.Attachments, reason)

	return &out
}

// collectAttachments validates and filters a fresh tool result's attachments
// before it is capped or appended to history:
//   - when attachments are disabled, every live attachment is omitted;
//   - when the model lacks Vision, every live attachment is omitted so
//     non-vision models never budget tokens for bytes providers discard;
//   - otherwise, damaged, oversized, unsupported, or over-limit attachments
//     are marked omitted while preserving slice order and attachment names.
func (a *LLMAgent) collectAttachments(part *llm.ToolResponsePart) *llm.ToolResponsePart {
	if toolimage.CountLive(part.Attachments) == 0 {
		return part
	}

	if a.config.toolAttachments.Disabled {
		return withoutAttachments(part, toolimage.ReasonDisabled)
	}

	if !a.modelAcceptsToolImages() {
		return withoutAttachments(part, toolimage.ReasonNoVision)
	}

	collected := toolimage.Collect(part.Attachments, a.config.toolAttachments.MaxPerRequest)
	if slices.EqualFunc(part.Attachments, collected, attachmentsEqual) {
		return part
	}

	out := *part
	out.Attachments = collected

	return &out
}

func attachmentsEqual(a, b llm.Attachment) bool {
	return a.Name == b.Name &&
		a.MIMEType == b.MIMEType &&
		a.Omitted == b.Omitted &&
		a.OmittedReason == b.OmittedReason &&
		slices.Equal(a.Data, b.Data)
}

func countToolAttachments(msgs []llm.Message) int {
	count := 0

	for _, msg := range msgs {
		for _, resp := range msg.ToolResponses() {
			count += toolimage.CountLive(resp.Attachments)
		}
	}

	return count
}

// sentHistory returns msgs as the next model request carries them, applying
// attachment disablement, vision capability, and per-request selection limits
// without mutating msgs. While attachments fit, previously sent history stays
// untouched so prompt-prefix caching and reasoning replay remain stable.
func (a *LLMAgent) sentHistory(msgs []llm.Message) []llm.Message {
	if countToolAttachments(msgs) == 0 {
		return msgs
	}

	if a.config.toolAttachments.Disabled {
		return omitAllToolAttachments(msgs, toolimage.ReasonDisabled)
	}

	if !a.modelAcceptsToolImages() {
		return omitAllToolAttachments(msgs, toolimage.ReasonNoVision)
	}

	sel := toolimage.SelectWithLimit(msgs, a.config.toolAttachments.MaxPerRequest)

	out := msgs
	copied := false

	for i := range msgs {
		var content []llm.Part

		for j, p := range msgs[i].Content {
			part, ok := p.(*llm.ToolResponsePart)
			if !ok || part == nil || toolimage.CountLive(part.Attachments) == 0 {
				continue
			}

			var updated []llm.Attachment

			for k, att := range part.Attachments {
				if !att.HasData() || sel.IsKept(part, k) {
					continue
				}

				if updated == nil {
					updated = slices.Clone(part.Attachments)
				}

				updated[k] = toolimage.Omit(att, toolimage.ReasonLimitExceeded)
			}

			if updated == nil {
				continue
			}

			if content == nil {
				content = slices.Clone(msgs[i].Content)
			}

			clone := *part
			clone.Attachments = updated
			content[j] = &clone
		}

		if content != nil {
			if !copied {
				out, copied = slices.Clone(msgs), true
			}

			out[i].Content = content
		}
	}

	return out
}

func omitAllToolAttachments(msgs []llm.Message, reason string) []llm.Message {
	out := msgs
	copied := false

	for i := range msgs {
		var content []llm.Part

		for j, p := range msgs[i].Content {
			part, ok := p.(*llm.ToolResponsePart)
			if !ok || part == nil || toolimage.CountLive(part.Attachments) == 0 {
				continue
			}

			if content == nil {
				content = slices.Clone(msgs[i].Content)
			}

			content[j] = withoutAttachments(part, reason)
		}

		if content != nil {
			if !copied {
				out, copied = slices.Clone(msgs), true
			}

			out[i].Content = content
		}
	}

	return out
}

// historyTokens estimates msgs as they are sent, so attachments excluded by
// configuration, model capability, or per-request limits never trigger false
// compaction.
func (a *LLMAgent) historyTokens(msgs []llm.Message) int {
	return tokens.History(a.sentHistory(msgs))
}
