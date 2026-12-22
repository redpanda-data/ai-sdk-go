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

package mcp

import (
	"fmt"
	"strings"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

// extractImages moves result's image blocks out of its content, leaving a
// text note in each one's place so the JSON result stays small and the model
// still knows an image was attached. An image whose type is not supported, or
// whose bytes are not that type, is replaced by a note and not returned.
func extractImages(result *sdkmcp.CallToolResult) []llm.ImageData {
	return takeImages(result, true)
}

// dropImages replaces result's image blocks with text notes, for callers that
// cannot carry images beside the JSON result.
func dropImages(result *sdkmcp.CallToolResult) {
	takeImages(result, false)
}

func countImages(result *sdkmcp.CallToolResult) int {
	count := 0

	for _, content := range result.Content {
		if _, ok := content.(*sdkmcp.ImageContent); ok {
			count++
		}
	}

	return count
}

func takeImages(result *sdkmcp.CallToolResult, keep bool) []llm.ImageData {
	if result == nil {
		return nil
	}

	var (
		images []llm.ImageData
		seen   int
	)

	for i, content := range result.Content {
		img, ok := content.(*sdkmcp.ImageContent)
		if !ok {
			continue
		}

		seen++

		mimeType, supported := toolimage.SupportedType(img.MIMEType, img.Data)

		var note string

		switch {
		case len(img.Data) == 0:
			note = fmt.Sprintf("[image %d was not attached: it is empty]", seen)
		case !supported:
			note = fmt.Sprintf("[image %d (%s) was not attached: unsupported image type]", seen, noteMIMEType(img.MIMEType))
		case !keep:
			note = fmt.Sprintf("[image %d (%s) was not attached to this tool result]", seen, mimeType)
		default:
			images = append(images, llm.ImageData{MIMEType: mimeType, Data: img.Data})
			note = fmt.Sprintf("[image %d (%s) is attached to this tool result]", seen, mimeType)
		}

		result.Content[i] = &sdkmcp.TextContent{Text: note}
	}

	return images
}

const maxNoteMIMETypeLength = 64

// noteMIMEType makes a server's declared type safe to echo in a note.
func noteMIMEType(mimeType string) string {
	clean := strings.Map(func(r rune) rune {
		if r < ' ' || r > '~' || r == '[' || r == ']' {
			return -1
		}

		return r
	}, mimeType)

	if len(clean) > maxNoteMIMETypeLength {
		clean = clean[:maxNoteMIMETypeLength] + "..."
	}

	if clean == "" {
		return "unknown type"
	}

	return clean
}
