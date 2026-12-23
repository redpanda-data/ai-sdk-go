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

// attachmentTypes filters before allocating request slots. Vision alone does
// not imply support for every format or for images inside a tool response.
func (a *LLMAgent) attachmentTypes() ([]string, llm.OmissionReason) {
	if a.config.toolAttachments.Disabled {
		return nil, llm.OmissionDisabled
	}

	model := a.config.model
	if model != nil && !model.Capabilities().Vision {
		return nil, llm.OmissionNoVision
	}

	support, ok := model.(llm.ToolAttachmentSupport)
	if !ok {
		return toolimage.SupportedTypes, ""
	}
	var accepted []string

	for _, mimeType := range toolimage.SupportedTypes {
		if support.SupportsToolAttachment(mimeType) {
			accepted = append(accepted, mimeType)
		}
	}

	if len(accepted) == 0 {
		return nil, llm.OmissionNoVision
	}

	return accepted, ""
}

// withoutAttachments returns a copy of part with every live attachment marked
// omitted using reason.
func withoutAttachments(part *llm.ToolResponsePart, reason llm.OmissionReason) *llm.ToolResponsePart {
	if len(part.Attachments) == 0 {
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
	if len(part.Attachments) == 0 {
		return part
	}

	accepted, reason := a.attachmentTypes()
	if reason != "" {
		return withoutAttachments(part, reason)
	}

	collected := toolimage.Collect(part.Attachments, a.config.toolAttachments.MaxPerRequest, accepted...)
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

func hasToolAttachments(msgs []llm.Message) bool {
	for _, msg := range msgs {
		for _, p := range msg.Content {
			if resp, ok := p.(*llm.ToolResponsePart); ok && resp != nil && len(resp.Attachments) > 0 {
				return true
			}
		}
	}

	return false
}

// sentHistory returns msgs as the next model request carries them, applying
// attachment disablement, vision capability, and per-request selection limits
// without mutating msgs. While attachments fit, previously sent history stays
// untouched so prompt-prefix caching and reasoning replay remain stable.
func (a *LLMAgent) sentHistory(msgs []llm.Message) []llm.Message {
	if !hasToolAttachments(msgs) {
		return msgs
	}

	accepted, reason := a.attachmentTypes()

	var sel toolimage.Selection
	if reason == "" {
		sel = toolimage.SelectWithLimit(msgs, a.config.toolAttachments.MaxPerRequest, accepted...)
		reason = llm.OmissionLimitExceeded
	}

	out := msgs
	copied := false

	for i, msg := range msgs {
		var content []llm.Part

		for j, p := range msg.Content {
			part, ok := p.(*llm.ToolResponsePart)
			if !ok || part == nil || len(part.Attachments) == 0 {
				continue
			}

			var updated []llm.Attachment

			for k, att := range part.Attachments {
				if (att.Omitted != "" && len(att.Data) == 0) || sel.IsKept(part, k) {
					continue
				}

				if updated == nil {
					updated = slices.Clone(part.Attachments)
				}

				updated[k] = att.WithoutData(reason)
			}

			if updated == nil {
				continue
			}

			if content == nil {
				content = slices.Clone(msg.Content)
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

	if copied {
		return a.afterHistoryEdit(msgs, out)
	}

	return out
}

func (a *LLMAgent) checksThinkingPrefix() bool {
	checker, ok := a.config.model.(llm.ThinkingPrefixChecker)
	return ok && checker.ChecksThinkingPrefix()
}

// afterHistoryEdit keeps signed reasoning only through the unchanged prefix.
// Both selection and compaction copy edited parts and share untouched ones.
func (a *LLMAgent) afterHistoryEdit(before, after []llm.Message) []llm.Message {
	if a.checksThinkingPrefix() {
		for i := range after {
			if i >= len(before) || !slices.Equal(before[i].Content, after[i].Content) {
				return discardReasoning(after, i)
			}
		}
	}

	return after
}

// resumeHistory handles the one-time loss of bytes on session reload before
// any new reasoning is generated against the restored conversation.
func (a *LLMAgent) resumeHistory(msgs []llm.Message) []llm.Message {
	msgs = a.sentHistory(msgs)
	if a.checksThinkingPrefix() {
		for i, msg := range msgs {
			for _, resp := range msg.ToolResponses() {
				for _, att := range resp.Attachments {
					if att.Omitted == llm.OmissionNotPersisted {
						return discardReasoning(msgs, i+1)
					}
				}
			}
		}
	}

	return msgs
}

func discardReasoning(msgs []llm.Message, start int) []llm.Message {
	isReasoning := func(p llm.Part) bool {
		_, ok := p.(*llm.ReasoningPart)
		return ok
	}

	out := msgs
	copied := false

	for i := start; i < len(msgs); i++ {
		msg := msgs[i]
		if msg.Role != llm.RoleAssistant || !slices.ContainsFunc(msg.Content, isReasoning) {
			continue
		}

		if !copied {
			out = slices.Clone(msgs)
			copied = true
		}

		content := slices.DeleteFunc(slices.Clone(msg.Content), isReasoning)
		if len(content) == 0 {
			content = []llm.Part{llm.NewTextPart("[reasoning omitted]")}
		}

		out[i].Content = content
	}

	return out
}

// historyTokens estimates msgs as they are sent, so attachments excluded by
// configuration, model capability, or per-request limits never trigger false
// compaction.
func (a *LLMAgent) historyTokens(msgs []llm.Message) int {
	return tokens.History(a.sentHistory(msgs))
}
