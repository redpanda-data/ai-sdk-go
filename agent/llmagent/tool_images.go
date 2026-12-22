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

const (
	defaultToolImageHistory = 2
	keepAllToolImages       = -1
)

// withToolImageWindow returns msgs as they are sent: only the newest keep tool
// responses that carry images keep them, and older ones count them in
// ImagesOmitted instead. Unread results (the frontier) keep theirs unless keep
// is zero. A negative keep keeps every image. msgs is never modified; changed
// messages and parts are copies.
func withToolImageWindow(msgs []llm.Message, keep int) []llm.Message {
	if keep < 0 {
		return msgs
	}

	out := msgs
	copied := false
	seen := 0
	frontier := frontierStart(msgs)

	for i := len(msgs) - 1; i >= 0; i-- {
		var content []llm.Part

		for j := len(msgs[i].Content) - 1; j >= 0; j-- {
			part, ok := msgs[i].Content[j].(*llm.ToolResponsePart)
			if !ok || part == nil || len(part.Images) == 0 {
				continue
			}

			seen++
			if seen <= keep || (keep > 0 && i >= frontier) {
				continue
			}

			if content == nil {
				content = slices.Clone(msgs[i].Content)
			}

			content[j] = withoutImages(part)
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

// withoutImages returns a copy of part with its images counted in
// ImagesOmitted instead of carried.
func withoutImages(part *llm.ToolResponsePart) *llm.ToolResponsePart {
	out := *part
	out.ImagesOmitted += len(part.Images)
	out.Images = nil

	return &out
}

// collectImages drops the images of a fresh result that no request will carry:
// all of them when images are off, else those over a provider limit. It runs
// before the size cap, so they never cost the text or other images their room.
func (a *LLMAgent) collectImages(part *llm.ToolResponsePart) *llm.ToolResponsePart {
	if len(part.Images) == 0 {
		return part
	}

	if a.config.toolImageHistory == 0 {
		return withoutImages(part)
	}

	var kept []llm.ImageData

	for _, img := range part.Images {
		if toolimage.Sendable(img) {
			kept = append(kept, img)
		}
	}

	if len(kept) == len(part.Images) {
		return part
	}

	out := *part
	out.ImagesOmitted += len(part.Images) - len(kept)
	out.Images = kept

	return &out
}

func countToolImages(msgs []llm.Message) int {
	count := 0

	for _, msg := range msgs {
		for _, resp := range msg.ToolResponses() {
			count += len(resp.Images)
		}
	}

	return count
}

// sentHistory returns msgs as the next model request carries them.
func (a *LLMAgent) sentHistory(msgs []llm.Message) []llm.Message {
	return withToolImageWindow(msgs, a.config.toolImageHistory)
}

// historyTokens estimates msgs as they are sent, so images the window leaves
// out do not trigger compaction.
func (a *LLMAgent) historyTokens(msgs []llm.Message) int {
	return tokens.History(a.sentHistory(msgs))
}
