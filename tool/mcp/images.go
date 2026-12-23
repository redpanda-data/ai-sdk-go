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

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

// extractAttachments moves result's image blocks and binary embedded resources
// out of its content, leaving a named text note in each one's place so the JSON
// result stays small and the model can correlate attached or later-omitted
// attachments back to their position.
func extractAttachments(result *sdkmcp.CallToolResult) []llm.Attachment {
	return takeAttachments(result, true)
}

// dropAttachments replaces result's image blocks and binary embedded resources
// with text notes, for callers that cannot carry attachments beside the JSON
// result.
func dropAttachments(result *sdkmcp.CallToolResult) {
	takeAttachments(result, false)
}

func countAttachments(result *sdkmcp.CallToolResult) int {
	if result == nil {
		return 0
	}

	count := 0

	for _, content := range result.Content {
		switch c := content.(type) {
		case *sdkmcp.ImageContent:
			count++
		case *sdkmcp.EmbeddedResource:
			if c.Resource != nil && len(c.Resource.Blob) > 0 {
				count++
			}
		}
	}

	return count
}

func takeAttachments(result *sdkmcp.CallToolResult, keep bool) []llm.Attachment {
	if result == nil {
		return nil
	}

	var (
		attachments []llm.Attachment
		seen        int
	)

	for i, content := range result.Content {
		var (
			name        string
			declared    string
			data        []byte
			unsupported string
		)

		switch c := content.(type) {
		case *sdkmcp.ImageContent:
			seen++
			name = fmt.Sprintf("image-%d", seen)
			declared = c.MIMEType
			data = c.Data
			unsupported = "unsupported image type"
		case *sdkmcp.EmbeddedResource:
			if c.Resource == nil || len(c.Resource.Blob) == 0 {
				continue
			}

			seen++

			name = toolimage.SanitizeNoteValue(c.Resource.URI)
			if name == "" {
				name = fmt.Sprintf("resource-%d", seen)
			}

			declared = c.Resource.MIMEType
			data = c.Resource.Blob
			unsupported = "unsupported attachment type"
		default:
			continue
		}

		mimeType, supported := toolimage.SupportedType(declared, data)

		var note string

		switch {
		case len(data) == 0:
			note = fmt.Sprintf("[attachment %q was not attached: it is empty]", name)
		case !supported:
			note = fmt.Sprintf("[attachment %q (%s) was not attached: %s]", name, noteMIMEType(declared), unsupported)
		case !keep:
			note = fmt.Sprintf("[attachment %q (%s) was not attached to this tool result]", name, mimeType)
		default:
			attachments = append(attachments, llm.Attachment{Name: name, MIMEType: mimeType, Data: data})
			note = fmt.Sprintf("[attachment %q (%s) is attached to this tool result]", name, mimeType)
		}

		result.Content[i] = &sdkmcp.TextContent{Text: note}
	}

	return attachments
}

// noteMIMEType makes a server's declared type safe to echo in a note.
func noteMIMEType(mimeType string) string {
	clean := toolimage.SanitizeNoteValue(mimeType)
	if clean == "" {
		return "unknown type"
	}

	return clean
}
