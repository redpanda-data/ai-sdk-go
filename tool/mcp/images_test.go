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
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	pngMagic  = "\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
	jpegMagic = "\xff\xd8\xff\xe0\x00\x10JFIF\x00"
	gifMagic  = "GIF89a\x01\x00\x01\x00"
	webpMagic = "RIFF\x24\x00\x00\x00WEBPVP8 "
)

func noteText(t *testing.T, content sdkmcp.Content) string {
	t.Helper()

	text, ok := content.(*sdkmcp.TextContent)
	require.True(t, ok, "%T", content)

	return text.Text
}

func TestExtractAttachments(t *testing.T) {
	t.Parallel()

	result := &sdkmcp.CallToolResult{Content: []sdkmcp.Content{
		&sdkmcp.TextContent{Text: `{"text":"page 1"}`},
		&sdkmcp.ImageContent{MIMEType: "image/png", Data: []byte(pngMagic)},
	}}

	attachments := extractAttachments(result)

	require.Len(t, attachments, 1)
	assert.Equal(t, "image-1", attachments[0].Name)
	assert.Equal(t, "image/png", attachments[0].MIMEType)
	assert.Equal(t, []byte(pngMagic), attachments[0].Data)

	payload, err := json.Marshal(result)
	require.NoError(t, err)
	assert.NotContains(t, string(payload), base64.StdEncoding.EncodeToString([]byte(pngMagic)))
	assert.Contains(t, string(payload), `attachment \"image-1\" (image/png) is attached`)
}

func TestExtractAttachmentsEmbeddedResource(t *testing.T) {
	t.Parallel()

	pdfBytes := []byte("%PDF-1.7\nhello")
	result := &sdkmcp.CallToolResult{Content: []sdkmcp.Content{
		&sdkmcp.EmbeddedResource{Resource: &sdkmcp.ResourceContents{
			URI:      "file:///tmp/before.png",
			MIMEType: "image/png",
			Blob:     []byte(pngMagic),
		}},
		&sdkmcp.EmbeddedResource{Resource: &sdkmcp.ResourceContents{
			URI:      "file:///tmp/notes.txt",
			MIMEType: "text/plain",
			Text:     "keep text resources verbatim",
		}},
		&sdkmcp.EmbeddedResource{Resource: &sdkmcp.ResourceContents{
			URI:      "file:///tmp/report.pdf",
			MIMEType: "application/pdf",
			Blob:     pdfBytes,
		}},
	}}

	attachments := extractAttachments(result)

	require.Len(t, attachments, 1)
	assert.Equal(t, "file:///tmp/before.png", attachments[0].Name)
	assert.Equal(t, "image/png", attachments[0].MIMEType)
	assert.Equal(t, []byte(pngMagic), attachments[0].Data)

	assert.Equal(t, `[attachment "file:///tmp/before.png" (image/png) is attached to this tool result]`, noteText(t, result.Content[0]))

	// Text embedded resource stays untouched.
	textRes, ok := result.Content[1].(*sdkmcp.EmbeddedResource)
	require.True(t, ok)
	assert.Equal(t, "keep text resources verbatim", textRes.Resource.Text)

	// Unsupported binary blob is replaced with a note so base64 never enters JSON.
	assert.Equal(t, `[attachment "file:///tmp/report.pdf" (application/pdf) was not attached: unsupported attachment type]`, noteText(t, result.Content[2]))

	payload, err := json.Marshal(result)
	require.NoError(t, err)
	assert.NotContains(t, string(payload), base64.StdEncoding.EncodeToString([]byte(pngMagic)))
	assert.NotContains(t, string(payload), base64.StdEncoding.EncodeToString(pdfBytes))
}

func TestExtractAttachmentsAllowList(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		mimeType string
		data     string
		want     string
	}{
		{name: "png", mimeType: "image/png", data: pngMagic, want: "image/png"},
		{name: "jpeg", mimeType: "image/jpeg", data: jpegMagic, want: "image/jpeg"},
		{name: "jpg alias", mimeType: "image/jpg", data: jpegMagic, want: "image/jpeg"},
		{name: "gif", mimeType: "image/gif", data: gifMagic, want: "image/gif"},
		{name: "webp", mimeType: "image/webp", data: webpMagic, want: "image/webp"},
		{name: "case and parameters", mimeType: "Image/PNG; charset=binary", data: pngMagic, want: "image/png"},
		{name: "svg", mimeType: "image/svg+xml", data: `<svg xmlns="http://www.w3.org/2000/svg"/>`},
		{name: "bmp", mimeType: "image/bmp", data: "BM\x00\x00"},
		{name: "declared png is jpeg", mimeType: "image/png", data: jpegMagic},
		{name: "declared webp is plain riff", mimeType: "image/webp", data: "RIFF\x24\x00\x00\x00WAVEfmt "},
		{name: "malformed type", mimeType: "image/", data: pngMagic},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			result := &sdkmcp.CallToolResult{Content: []sdkmcp.Content{
				&sdkmcp.ImageContent{MIMEType: tc.mimeType, Data: []byte(tc.data)},
			}}

			attachments := extractAttachments(result)
			text := noteText(t, result.Content[0])

			if tc.want == "" {
				assert.Empty(t, attachments)
				assert.Equal(t, `[attachment "image-1" (`+tc.mimeType+`) was not attached: unsupported image type]`, text)

				return
			}

			require.Len(t, attachments, 1)
			assert.Equal(t, tc.want, attachments[0].MIMEType)
			assert.Equal(t, `[attachment "image-1" (`+tc.want+`) is attached to this tool result]`, text)
		})
	}
}

func TestExtractAttachmentsUnsupportedNotes(t *testing.T) {
	t.Parallel()

	result := &sdkmcp.CallToolResult{Content: []sdkmcp.Content{
		&sdkmcp.ImageContent{MIMEType: "image/png"},
		&sdkmcp.ImageContent{MIMEType: "image/x-\x00evil]\n" + strings.Repeat("a", 100), Data: []byte("data")},
		&sdkmcp.ImageContent{MIMEType: "\x01", Data: []byte("data")},
	}}

	assert.Empty(t, extractAttachments(result))
	assert.Equal(t, `[attachment "image-1" was not attached: it is empty]`, noteText(t, result.Content[0]))
	assert.Equal(t, `[attachment "image-2" (image/x-evil`+strings.Repeat("a", 64-len("image/x-evil"))+`...) was not attached: unsupported image type]`,
		noteText(t, result.Content[1]))
	assert.Equal(t, `[attachment "image-3" (unknown type) was not attached: unsupported image type]`, noteText(t, result.Content[2]))
}

func TestExtractAttachmentsNumbersEveryImage(t *testing.T) {
	t.Parallel()

	result := &sdkmcp.CallToolResult{Content: []sdkmcp.Content{
		&sdkmcp.ImageContent{MIMEType: "image/svg+xml", Data: []byte("<svg/>")},
		&sdkmcp.ImageContent{MIMEType: "image/png", Data: []byte(pngMagic)},
	}}

	attachments := extractAttachments(result)

	require.Len(t, attachments, 1)
	assert.Equal(t, "image-2", attachments[0].Name)
	assert.Equal(t, `[attachment "image-1" (image/svg+xml) was not attached: unsupported image type]`, noteText(t, result.Content[0]))
	assert.Equal(t, `[attachment "image-2" (image/png) is attached to this tool result]`, noteText(t, result.Content[1]))
}

func TestDropAttachments(t *testing.T) {
	t.Parallel()

	result := &sdkmcp.CallToolResult{Content: []sdkmcp.Content{
		&sdkmcp.ImageContent{MIMEType: "image/png", Data: []byte(pngMagic)},
		&sdkmcp.ImageContent{MIMEType: "image/bmp", Data: []byte("BM")},
	}}

	dropAttachments(result)

	payload, err := json.Marshal(result)
	require.NoError(t, err)
	assert.NotContains(t, string(payload), base64.StdEncoding.EncodeToString([]byte(pngMagic)))
	assert.Contains(t, string(payload), `attachment \"image-1\" (image/png) was not attached to this tool result`)
	assert.Contains(t, string(payload), `attachment \"image-2\" (image/bmp) was not attached: unsupported image type`)
}

func TestExtractAttachmentsNone(t *testing.T) {
	t.Parallel()

	assert.Nil(t, extractAttachments(nil))
	assert.Nil(t, extractAttachments(&sdkmcp.CallToolResult{Content: []sdkmcp.Content{&sdkmcp.TextContent{Text: "x"}}}))
}
