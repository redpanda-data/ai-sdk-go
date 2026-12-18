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

	"github.com/redpanda-data/ai-sdk-go/llm"
)

// extractImages moves result's image blocks out of its content, leaving a
// text note in each one's place so the JSON result stays small and the model
// still knows an image was attached.
func extractImages(result *sdkmcp.CallToolResult) []llm.ImageData {
	if result == nil {
		return nil
	}

	var images []llm.ImageData

	for i, c := range result.Content {
		img, ok := c.(*sdkmcp.ImageContent)
		if !ok {
			continue
		}

		images = append(images, llm.ImageData{MIMEType: img.MIMEType, Data: img.Data})
		result.Content[i] = &sdkmcp.TextContent{Text: fmt.Sprintf("[image %d (%s) is attached to this tool result]", len(images), img.MIMEType)}
	}

	return images
}
