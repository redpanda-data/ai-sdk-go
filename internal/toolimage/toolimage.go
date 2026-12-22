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

// Package toolimage decides which tool result images a request carries and
// words the notes for the rest, so every provider sends and tells the same.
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
	"mime"
	"net/http"
	"slices"
	"strings"

	_ "golang.org/x/image/webp" // registers WebP for image.DecodeConfig

	"github.com/redpanda-data/ai-sdk-go/llm"
)

const (
	maxImagesPerRequest = 20
	maxImageBytes       = 3_750_000
	maxImageEdge        = 8000
	// 6 MB raw is 8 MB of base64, leaving room for text behind gateways that
	// cap a request body at 10 MB. Providers allow more.
	maxRequestImageBytes = 6_000_000

	// maxDecodePixels and decodeSlots bound the memory Collect decodes into: a
	// small file can declare a very large image.
	maxDecodePixels = 25_000_000
	decodeSlots     = 4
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

// Selection is the tool result images one request carries. The zero value
// carries none, for models that take no images.
type Selection struct {
	kept map[*llm.ToolResponsePart][]llm.ImageData
}

// Select picks the images of msgs' tool results one request carries, newest
// first, types normalized; accepted narrows SupportedTypes when given.
func Select(msgs []llm.Message, accepted ...string) Selection {
	sel := Selection{kept: map[*llm.ToolResponsePart][]llm.ImageData{}}
	visited := map[*llm.ToolResponsePart]bool{}
	count, total := 0, 0

	for i := len(msgs) - 1; i >= 0 && count < maxImagesPerRequest; i-- {
		for j := len(msgs[i].Content) - 1; j >= 0 && count < maxImagesPerRequest; j-- {
			part, ok := msgs[i].Content[j].(*llm.ToolResponsePart)
			if !ok || part == nil || visited[part] {
				continue
			}

			visited[part] = true

			for _, img := range part.Images {
				if count == maxImagesPerRequest {
					break
				}

				mimeType, ok := sendable(img, accepted)
				if !ok || total+len(img.Data) > maxRequestImageBytes {
					continue
				}

				sel.kept[part] = append(sel.kept[part], llm.ImageData{MIMEType: mimeType, Data: img.Data})
				count++
				total += len(img.Data)
			}
		}
	}

	return sel
}

// Collect returns the images of one fresh result worth keeping: those at least
// one provider can be sent, up to what one request carries. It decodes each up
// to maxDecodePixels in full, since a provider that rejects a damaged image
// fails every retry too; a larger one is kept on its header alone.
func Collect(images []llm.ImageData) []llm.ImageData {
	var kept []llm.ImageData

	total := 0

	for _, img := range images {
		if len(kept) == maxImagesPerRequest {
			break
		}

		if total+len(img.Data) > maxRequestImageBytes {
			continue
		}

		if _, ok := sendable(img, nil); !ok || damaged(img.Data) {
			continue
		}

		kept = append(kept, img)
		total += len(img.Data)
	}

	return kept
}

// damaged reports whether data fails to decode. An image over maxDecodePixels
// with a readable header passes unchecked.
func damaged(data []byte) bool {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return true
	}

	if cfg.Width*cfg.Height > maxDecodePixels {
		return false
	}

	decoding <- struct{}{}

	defer func() { <-decoding }()

	_, _, err = image.Decode(bytes.NewReader(data))

	return err != nil
}

// sendable returns img's normalized type when it is accepted and within the
// per-image limits.
func sendable(img llm.ImageData, accepted []string) (string, bool) {
	if len(img.Data) == 0 || len(img.Data) > maxImageBytes {
		return "", false
	}

	mimeType, ok := SupportedType(img.MIMEType, img.Data)
	if !ok || (len(accepted) > 0 && !slices.Contains(accepted, mimeType)) {
		return "", false
	}

	cfg, _, err := image.DecodeConfig(bytes.NewReader(img.Data))
	if err != nil || cfg.Width > maxImageEdge || cfg.Height > maxImageEdge {
		return "", false
	}

	return mimeType, true
}

// Images returns the images of part the request carries.
func (s Selection) Images(part *llm.ToolResponsePart) []llm.ImageData {
	return s.kept[part]
}

// Notes returns the notes for part's images the request does not carry and
// for those it no longer carries.
func (s Selection) Notes(part *llm.ToolResponsePart) []string {
	var notes []string

	if notShown := len(part.Images) - len(s.kept[part]); notShown > 0 {
		notes = append(notes, NotShownNote(notShown))
	}

	if part.ImagesOmitted > 0 {
		notes = append(notes, OmittedNote(part.ImagesOmitted))
	}

	return notes
}

// NotShownNote tells the model a tool result carried images this request
// does not send.
func NotShownNote(count int) string {
	return fmt.Sprintf("[%d image(s) this tool result says are attached could not be shown to this model]", count)
}

// OmittedNote tells the model a tool result came with images that were dropped
// since, or were never kept.
func OmittedNote(count int) string {
	return fmt.Sprintf("[%d image(s) this tool result says are attached are not available]", count)
}

// CallLabel introduces images sent apart from the tool output they came from.
func CallLabel(part *llm.ToolResponsePart) string {
	return fmt.Sprintf("Images from the result of tool call %s (%s):", part.ID, part.Name)
}

// DataURL encodes img as a data URL.
func DataURL(img llm.ImageData) string {
	return "data:" + img.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(img.Data)
}
