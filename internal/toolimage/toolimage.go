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

// Package toolimage decides which tool result image attachments a request
// carries, estimates their token cost, and words per-attachment notes for the
// rest, so every provider and agent layer behaves consistently.
//
// One set of limits serves every provider, the strictest documented:
//
//   - Bedrock Converse: 20 images per request; 3.75 MB per image.
//   - Anthropic: 100 images per request; 5 MB of base64 (3.75 MB raw) and
//     8000 px a side per image, 2000 px above 20 images (moot at 20).
//   - OpenAI: 20 MB per image.
//   - Gemini: 20 MB per request including inline data, which base64 grows by 4/3.
package toolimage

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"fmt"
	"image"
	_ "image/gif"  // registers GIF for image.DecodeConfig
	_ "image/jpeg" // registers JPEG for image.DecodeConfig
	_ "image/png"  // registers PNG for image.DecodeConfig
	"math"
	"mime"
	"net/http"
	"slices"
	"strings"

	_ "golang.org/x/image/webp" // registers WebP for image.DecodeConfig

	"github.com/redpanda-data/ai-sdk-go/llm"
)

const (
	// MaxImagesPerRequest is the strictest documented per-request image cap
	// across supported providers (Bedrock Converse).
	MaxImagesPerRequest = 20

	// MaxRequestImageBytes is 6 MB raw (~8 MB base64), leaving room for text
	// behind gateways that cap a request body at 10 MB.
	MaxRequestImageBytes = 6_000_000

	// UndecodableImageTokens is charged for an image whose dimensions cannot be read.
	UndecodableImageTokens = 1600

	maxImageBytes = 3_750_000
	maxImageEdge  = 8000

	// maxDecodePixels and decodeSlots bound the memory Collect decodes into: a
	// small file can declare a very large image.
	maxDecodePixels = 25_000_000
	decodeSlots     = 4

	imagePatchEdge    = 28
	maxTokenImageEdge = 2576
	maxImageTokens    = 4784

	maxNoteValueLength = 64
)

// Standard omission reasons stored in [llm.Attachment.OmittedReason].
const (
	ReasonEmpty            = "empty"
	ReasonUnsupportedType  = "unsupported_type"
	ReasonTooLarge         = "too_large"
	ReasonDamaged          = "damaged"
	ReasonLimitExceeded    = "limit_exceeded"
	ReasonDisabled         = "disabled"
	ReasonNoVision         = "model_no_vision"
	ReasonTruncated        = "truncated"
	ReasonCompacted        = "compacted"
	ReasonResponseTooLarge = "response_too_large"
	ReasonNotPersisted     = "not_persisted"
)

var decoding = make(chan struct{}, decodeSlots)

// SupportedTypes are the image types every provider but Gemini accepts.
var SupportedTypes = []string{"image/png", "image/jpeg", "image/gif", "image/webp"}

// SupportedType returns declared, normalized, when it is one of
// SupportedTypes and data sniffs as that type.
func SupportedType(declared string, data []byte) (string, bool) {
	mediaType, _, err := mime.ParseMediaType(declared)
	if err != nil {
		return "", false
	}

	mediaType = strings.ToLower(mediaType)
	if mediaType == "image/jpg" {
		mediaType = "image/jpeg"
	}

	if !slices.Contains(SupportedTypes, mediaType) || http.DetectContentType(data) != mediaType {
		return "", false
	}

	return mediaType, true
}

// EstimateImageTokens estimates an image the way Anthropic bills its
// high-resolution models (Claude 4.7 and later), the most of any tier: one
// token per 28-pixel patch, after scaling to a 2576-pixel long edge, and 4784
// at most.
func EstimateImageTokens(data []byte) int {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 {
		return UndecodableImageTokens
	}

	scale := min(1, maxTokenImageEdge/float64(max(cfg.Width, cfg.Height)))
	patches := func(edge int) int { return int(math.Ceil(float64(edge) * scale / imagePatchEdge)) }

	return min(maxImageTokens, patches(cfg.Width)*patches(cfg.Height))
}

// EstimateAttachmentTokens estimates tokens for one attachment. Omitted or
// empty attachments cost zero tokens.
func EstimateAttachmentTokens(att llm.Attachment) int {
	if !att.HasData() {
		return 0
	}

	return EstimateImageTokens(att.Data)
}

// Omit returns a copy of att without bytes and marked omitted. An already
// omitted attachment keeps its existing reason when present.
func Omit(att llm.Attachment, reason string) llm.Attachment {
	out := att
	out.Data = nil
	out.Omitted = true
	out.OmittedReason = cmp.Or(att.OmittedReason, reason)

	return out
}

// OmitAll returns a copy of attachments with every live attachment marked
// omitted with reason.
func OmitAll(attachments []llm.Attachment, reason string) []llm.Attachment {
	if len(attachments) == 0 {
		return attachments
	}

	out := make([]llm.Attachment, len(attachments))
	for i, att := range attachments {
		out[i] = Omit(att, reason)
	}

	return out
}

// CountLive returns the number of attachments with non-omitted payload bytes.
func CountLive(attachments []llm.Attachment) int {
	n := 0

	for _, att := range attachments {
		if att.HasData() {
			n++
		}
	}

	return n
}

// CountOmitted returns the number of omitted attachments.
func CountOmitted(attachments []llm.Attachment) int {
	n := 0

	for _, att := range attachments {
		if att.Omitted {
			n++
		}
	}

	return n
}

type selectedAttachment struct {
	index int
	att   llm.Attachment
}

// Selection is the tool result image attachments one request carries. The zero
// value carries none, for models that take no images.
type Selection struct {
	kept map[*llm.ToolResponsePart][]selectedAttachment
}

// Select picks the image attachments of msgs' tool results one request carries,
// newest message first, types normalized; accepted narrows SupportedTypes when
// given.
func Select(msgs []llm.Message, accepted ...string) Selection {
	return SelectWithLimit(msgs, 0, accepted...)
}

// SelectWithLimit is like [Select], additionally capping the number of selected
// images to maxImages when positive (always bounded by [MaxImagesPerRequest]).
func SelectWithLimit(msgs []llm.Message, maxImages int, accepted ...string) Selection {
	limit := effectiveMaxImages(maxImages)

	sel := Selection{kept: map[*llm.ToolResponsePart][]selectedAttachment{}}
	visited := map[*llm.ToolResponsePart]bool{}
	count, total := 0, 0

	for i := len(msgs) - 1; i >= 0 && count < limit; i-- {
		for j := len(msgs[i].Content) - 1; j >= 0 && count < limit; j-- {
			part, ok := msgs[i].Content[j].(*llm.ToolResponsePart)
			if !ok || part == nil || visited[part] {
				continue
			}

			visited[part] = true

			for idx, att := range part.Attachments {
				if count == limit {
					break
				}

				if !att.HasData() {
					continue
				}

				mimeType, ok := sendable(att, accepted)
				if !ok || total+len(att.Data) > MaxRequestImageBytes {
					continue
				}

				keptAtt := att
				keptAtt.MIMEType = mimeType
				sel.kept[part] = append(sel.kept[part], selectedAttachment{index: idx, att: keptAtt})
				count++
				total += len(att.Data)
			}
		}
	}

	return sel
}

// Collect validates the attachments of one fresh tool result and returns a
// same-length slice where accepted images keep their bytes (with normalized
// MIME types) and rejected attachments are marked omitted with their reason.
// Images up to maxDecodePixels are decoded in full so damaged payloads are
// dropped once at collection instead of failing retries.
func Collect(attachments []llm.Attachment, maxImages int) []llm.Attachment {
	if len(attachments) == 0 {
		return attachments
	}

	limit := effectiveMaxImages(maxImages)
	out := make([]llm.Attachment, len(attachments))
	kept, total := 0, 0

	for i, att := range attachments {
		if att.Omitted {
			out[i] = Omit(att, "")
			continue
		}

		if len(att.Data) == 0 {
			out[i] = Omit(att, ReasonEmpty)
			continue
		}

		if len(att.Data) > maxImageBytes {
			out[i] = Omit(att, ReasonTooLarge)
			continue
		}

		mimeType, ok := SupportedType(att.MIMEType, att.Data)
		if !ok {
			out[i] = Omit(att, ReasonUnsupportedType)
			continue
		}

		cfg, _, err := image.DecodeConfig(bytes.NewReader(att.Data))
		if err != nil {
			out[i] = Omit(att, ReasonDamaged)
			continue
		}

		if cfg.Width > maxImageEdge || cfg.Height > maxImageEdge {
			out[i] = Omit(att, ReasonTooLarge)
			continue
		}

		if damaged(att.Data, cfg) {
			out[i] = Omit(att, ReasonDamaged)
			continue
		}

		if kept >= limit || total+len(att.Data) > MaxRequestImageBytes {
			out[i] = Omit(att, ReasonLimitExceeded)
			continue
		}

		normalized := att
		normalized.MIMEType = mimeType
		out[i] = normalized
		kept++
		total += len(att.Data)
	}

	return out
}

func effectiveMaxImages(maxImages int) int {
	if maxImages > 0 && maxImages < MaxImagesPerRequest {
		return maxImages
	}

	return MaxImagesPerRequest
}

// damaged reports whether data fails to decode. An image over maxDecodePixels
// with a readable header passes unchecked.
func damaged(data []byte, cfg image.Config) bool {
	if cfg.Width*cfg.Height > maxDecodePixels {
		return false
	}

	decoding <- struct{}{}

	defer func() { <-decoding }()

	_, _, err := image.Decode(bytes.NewReader(data))

	return err != nil
}

// sendable returns att's normalized type when it is accepted and within the
// per-image limits.
func sendable(att llm.Attachment, accepted []string) (string, bool) {
	if !att.HasData() || len(att.Data) > maxImageBytes {
		return "", false
	}

	mimeType, ok := SupportedType(att.MIMEType, att.Data)
	if !ok || (len(accepted) > 0 && !slices.Contains(accepted, mimeType)) {
		return "", false
	}

	cfg, _, err := image.DecodeConfig(bytes.NewReader(att.Data))
	if err != nil || cfg.Width > maxImageEdge || cfg.Height > maxImageEdge {
		return "", false
	}

	return mimeType, true
}

// Images returns the image attachments of part the request carries, in their
// original attachment order.
func (s Selection) Images(part *llm.ToolResponsePart) []llm.Attachment {
	selected := s.kept[part]
	if len(selected) == 0 {
		return nil
	}

	out := make([]llm.Attachment, len(selected))
	for i, item := range selected {
		out[i] = item.att
	}

	return out
}

// IsKept reports whether part's attachment at index was selected.
func (s Selection) IsKept(part *llm.ToolResponsePart, index int) bool {
	for _, item := range s.kept[part] {
		if item.index == index {
			return true
		}
	}

	return false
}

// Notes returns per-attachment notes for part's attachments that are omitted
// or could not be shown by this request, preserving each attachment's name or
// ordinal position.
func (s Selection) Notes(part *llm.ToolResponsePart) []string {
	if part == nil || len(part.Attachments) == 0 {
		return nil
	}

	var notes []string

	for i, att := range part.Attachments {
		if att.Omitted {
			notes = append(notes, OmittedNote(att, i+1))
			continue
		}

		if !s.IsKept(part, i) {
			notes = append(notes, NotShownNote(att, i+1))
		}
	}

	return notes
}

// attachmentLabel builds a safe human-readable identifier for an attachment in
// model-facing notes, preferring its Name and falling back to its 1-based index.
func attachmentLabel(att llm.Attachment, ordinal int) string {
	var label string
	if name := SanitizeNoteValue(att.Name); name != "" {
		label = fmt.Sprintf("attachment %q", name)
	} else {
		label = fmt.Sprintf("attachment %d", ordinal)
	}

	if mimeType := SanitizeNoteValue(att.MIMEType); mimeType != "" {
		return fmt.Sprintf("%s (%s)", label, mimeType)
	}

	return label
}

// NotShownNote tells the model a specific attachment on this tool result could
// not be shown to this model.
func NotShownNote(att llm.Attachment, ordinal int) string {
	return fmt.Sprintf("[%s could not be shown to this model]", attachmentLabel(att, ordinal))
}

// OmittedNote tells the model a specific attachment on this tool result is no
// longer available.
func OmittedNote(att llm.Attachment, ordinal int) string {
	return fmt.Sprintf("[%s is not available]", attachmentLabel(att, ordinal))
}

// SanitizeNoteValue makes an untrusted string (such as an MCP MIME type or
// attachment name) safe to echo in a bracketed model note.
func SanitizeNoteValue(value string) string {
	clean := strings.Map(func(r rune) rune {
		if r < ' ' || r > '~' || r == '[' || r == ']' || r == '"' {
			return -1
		}

		return r
	}, value)

	if len(clean) > maxNoteValueLength {
		clean = clean[:maxNoteValueLength] + "..."
	}

	return clean
}

// CallLabel introduces attachments sent apart from the tool output they came from.
func CallLabel(part *llm.ToolResponsePart) string {
	return fmt.Sprintf("Images from the result of tool call %s (%s):", part.ID, part.Name)
}

// DataURL encodes att as a data URL.
func DataURL(att llm.Attachment) string {
	return "data:" + att.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(att.Data)
}
