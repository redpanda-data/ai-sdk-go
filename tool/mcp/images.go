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
	"mime"
	"net/http"
	"strings"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

// supportedImageTypes are the image types every provider accepts.
var supportedImageTypes = map[string]bool{
	"image/png":  true,
	"image/jpeg": true,
	"image/gif":  true,
	"image/webp": true,
}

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

		mimeType, supported := supportedImageType(img.MIMEType, img.Data)

		var note string

		switch {
		case !supported:
			note = fmt.Sprintf("[image %d (%s) was not attached: unsupported image type]", seen, img.MIMEType)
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

// supportedImageType returns the normalized declared type when it is
// supported and the bytes sniff as that type.
func supportedImageType(declared string, data []byte) (string, bool) {
	mediaType, _, err := mime.ParseMediaType(declared)
	if err != nil {
		return "", false
	}

	mediaType = strings.ToLower(mediaType)
	if mediaType == "image/jpg" {
		mediaType = "image/jpeg"
	}

	if !supportedImageTypes[mediaType] || http.DetectContentType(data) != mediaType {
		return "", false
	}

	return mediaType, true
}
