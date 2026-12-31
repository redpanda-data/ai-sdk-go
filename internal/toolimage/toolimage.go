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

// OmitAll returns a copy of attachments with every live attachment marked
// omitted with reason.
func OmitAll(attachments []llm.Attachment, reason llm.OmissionReason) []llm.Attachment {
	if len(attachments) == 0 {
		return attachments
	}

	out := make([]llm.Attachment, len(attachments))
	for i, att := range attachments {
		out[i] = att.WithoutData(reason)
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
		if att.Omitted != "" {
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
	// overLimit holds the images left out only for lack of room.
	overLimit map[*llm.ToolResponsePart][]int
}

// Select picks the image attachments of msgs' tool results one request carries,
// newest message first, types normalized; accepted narrows SupportedTypes when
// given.
func Select(msgs []llm.Message, accepted ...string) Selection {
	return selectWithin(msgs, accepted, func(int) (int, int) { return MaxImagesPerRequest, MaxRequestImageBytes })
}

// SelectBatched is [Select] for a history that is sent again on every turn,
// with at most maxImages images when positive. Once the images no longer fit,
// those of messages before unread shrink to half the limits. Dropping only
// what does not fit would rewrite old messages on every turn, and each rewrite
// costs the prompt cache; the freed room makes that rare. Images from unread
// on may use the full limits.
func SelectBatched(msgs []llm.Message, unread, maxImages int, accepted ...string) Selection {
	limit := effectiveMaxImages(maxImages)

	sel := selectWithin(msgs, accepted, func(int) (int, int) { return limit, MaxRequestImageBytes })
	if len(sel.overLimit) == 0 {
		return sel
	}

	return selectWithin(msgs, accepted, func(msg int) (int, int) {
		if msg >= unread {
			return limit, MaxRequestImageBytes
		}

		return (limit + 1) / 2, MaxRequestImageBytes / 2
	})
}

// selectWithin selects newest message first. limits returns the image count
// and total bytes that the selection may reach with an image of message msg.
func selectWithin(msgs []llm.Message, accepted []string, limits func(msg int) (int, int)) Selection {
	sel := Selection{
		kept:      map[*llm.ToolResponsePart][]selectedAttachment{},
		overLimit: map[*llm.ToolResponsePart][]int{},
	}
	visited := map[*llm.ToolResponsePart]bool{}
	count, total := 0, 0

	for i := len(msgs) - 1; i >= 0; i-- {
		maxCount, maxBytes := limits(i)

		for j := len(msgs[i].Content) - 1; j >= 0; j-- {
			part, ok := msgs[i].Content[j].(*llm.ToolResponsePart)
			if !ok || part == nil || visited[part] {
				continue
			}

			visited[part] = true

			for idx, att := range part.Attachments {
				mimeType, ok := sendable(att, accepted)
				if !ok {
					continue
				}

				if count >= maxCount || total+len(att.Data) > maxBytes {
					sel.overLimit[part] = append(sel.overLimit[part], idx)
					continue
				}

				att.MIMEType = mimeType
				sel.kept[part] = append(sel.kept[part], selectedAttachment{index: idx, att: att})
				count++
				total += len(att.Data)
			}
		}
	}

	return sel
}

// Collect validates a fresh tool result before admitting images to the request.
func Collect(attachments []llm.Attachment, maxImages int, accepted ...string) []llm.Attachment {
	limit := effectiveMaxImages(maxImages)
	out := slices.Clone(attachments)
	kept, total := 0, 0

	for i, att := range out {
		if kept >= limit || total+len(att.Data) > MaxRequestImageBytes {
			out[i] = att.WithoutData(llm.OmissionLimitExceeded)
			continue
		}

		out[i] = validate(att, accepted)
		if out[i].HasData() {
			kept++
			total += len(att.Data)
		}
	}

	return out
}

func validate(att llm.Attachment, accepted []string) llm.Attachment {
	if !att.HasData() {
		return att.WithoutData(llm.OmissionEmpty)
	}

	if len(att.Data) > maxImageBytes {
		return att.WithoutData(llm.OmissionTooLarge)
	}

	mimeType, ok := SupportedType(att.MIMEType, att.Data)
	if !ok || (len(accepted) > 0 && !slices.Contains(accepted, mimeType)) {
		return att.WithoutData(llm.OmissionUnsupportedType)
	}

	cfg, _, err := image.DecodeConfig(bytes.NewReader(att.Data))
	if err != nil {
		return att.WithoutData(llm.OmissionDamaged)
	}

	if cfg.Width > maxImageEdge || cfg.Height > maxImageEdge {
		return att.WithoutData(llm.OmissionTooLarge)
	}

	if damaged(att.Data, cfg) {
		return att.WithoutData(llm.OmissionDamaged)
	}

	att.MIMEType = mimeType

	return att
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

// IsOverLimit reports whether part's attachment at index could be sent but did
// not fit the request limits.
func (s Selection) IsOverLimit(part *llm.ToolResponsePart, index int) bool {
	return slices.Contains(s.overLimit[part], index)
}

// Notes identifies images by their position among the images actually sent.
// Bound the text even for direct model callers with many rejected attachments.
func (s Selection) Notes(part *llm.ToolResponsePart) []string {
	if part == nil {
		return nil
	}

	return notes(part.Attachments, func(i int) bool { return s.IsKept(part, i) })
}

const maxOmissionNotes = 6

func imageLabel(att llm.Attachment, shown int) string {
	name := SanitizeNoteValue(att.Name)
	if name == "" {
		return ""
	}

	return fmt.Sprintf("[image %d: %q]", shown, name)
}

func notes(attachments []llm.Attachment, kept func(int) bool) []string {
	var out []string
	shown, omitted := 0, 0

	for i, att := range attachments {
		if kept(i) {
			shown++
			if label := imageLabel(att, shown); label != "" {
				out = append(out, label)
			}

			continue
		}

		omitted++
		if omitted > maxOmissionNotes {
			continue
		}

		if att.Omitted != "" {
			out = append(out, OmittedNote(att, i+1))
		} else {
			out = append(out, NotShownNote(att, i+1))
		}
	}

	if omitted > maxOmissionNotes {
		out = append(out, fmt.Sprintf("[%d more attachments omitted]", omitted-maxOmissionNotes))
	}

	return out
}

// EstimateTokens includes the same labels and omission notes as the wire
// mappers. Use the agent's conservative three bytes per text token.
func EstimateTokens(attachments []llm.Attachment) int {
	total := 0
	for _, att := range attachments {
		total += EstimateAttachmentTokens(att)
	}

	return total + NoteTokens(attachments)
}

// NoteTokens estimates the text added to an already selected result.
func NoteTokens(attachments []llm.Attachment) int {
	total := 0
	for _, note := range notes(attachments, func(i int) bool { return attachments[i].HasData() }) {
		total += (len(note) + 2) / 3
	}

	return total
}

// normalizeOmissions avoids retaining bytes on a record marked as omitted.
func normalizeOmissions(attachments []llm.Attachment) []llm.Attachment {
	var out []llm.Attachment

	for i, att := range attachments {
		if att.HasData() || (att.Omitted != "" && len(att.Data) == 0) {
			continue
		}

		if out == nil {
			out = slices.Clone(attachments)
		}

		out[i] = att.WithoutData(llm.OmissionEmpty)
	}

	if out != nil {
		return out
	}

	return attachments
}

// Fit keeps the earliest images that fit and replaces the rest with omission
// records. If even the notes exceed the budget, prioritize usable images.
func Fit(attachments []llm.Attachment, budget int, reason llm.OmissionReason) []llm.Attachment {
	if len(attachments) == 0 || budget <= 0 {
		return nil
	}

	attachments = normalizeOmissions(attachments)
	if EstimateTokens(attachments) <= budget {
		return attachments
	}

	out := slices.Clone(attachments)
	remaining := budget
	shown := 0

	for i, att := range out {
		if !att.HasData() {
			continue
		}

		cost := EstimateImageTokens(att.Data) + (len(imageLabel(att, shown+1))+2)/3
		// The registry sees unvalidated results. Check candidates before
		// charging them so damaged images cannot displace valid ones.
		if reason == llm.OmissionResponseTooLarge && remaining > 0 {
			out[i] = validate(att, nil)
			if !out[i].HasData() {
				continue
			}
		}

		if cost > remaining {
			out[i] = att.WithoutData(reason)
			continue
		}

		remaining -= cost
		shown++
	}

	if EstimateTokens(out) <= budget {
		return out
	}

	return slices.DeleteFunc(out, func(att llm.Attachment) bool { return !att.HasData() })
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
	var why string

	switch att.Omitted {
	case llm.OmissionTooLarge, llm.OmissionResponseTooLarge, llm.OmissionTruncated:
		why = "exceeded the size limit"
	case llm.OmissionDamaged:
		why = "could not be decoded"
	case llm.OmissionUnsupportedType:
		why = "has an unsupported format"
	case llm.OmissionLimitExceeded:
		why = "exceeded the request limit"
	case llm.OmissionDisabled, llm.OmissionNoVision:
		why = "cannot be shown to this model"
	case llm.OmissionCompacted:
		why = "was removed during compaction"
	case llm.OmissionEmpty:
		why = "was empty"
	case llm.OmissionNotPersisted, llm.OmissionNotRestored:
		why = "was not persisted"
	default:
		why = "is not available"
	}

	return fmt.Sprintf("[%s %s]", attachmentLabel(att, ordinal), why)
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
