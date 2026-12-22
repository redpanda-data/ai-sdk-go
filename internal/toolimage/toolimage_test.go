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

package toolimage

import (
	"bytes"
	"encoding/json"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

func resultWith(id string, images ...llm.ImageData) *llm.ToolResponsePart {
	part := llm.NewToolResponsePart(id, "read", json.RawMessage(`{}`), false)
	part.Images = images

	return part
}

func pngImage() llm.ImageData {
	return llm.ImageData{MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}
}

func TestSupportedType(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		declared string
		data     []byte
		want     string
	}{
		{name: "png", declared: "image/png", data: toolimagetest.PNG(1, 1), want: "image/png"},
		{name: "jpg alias with params", declared: "Image/JPG; q=1", data: toolimagetest.JPEG(1, 1), want: "image/jpeg"},
		{name: "gif", declared: "image/gif", data: toolimagetest.GIF(1, 1), want: "image/gif"},
		{name: "webp", declared: "image/webp", data: toolimagetest.WebP(), want: "image/webp"},
		{name: "declared type lies", declared: "image/png", data: toolimagetest.JPEG(1, 1)},
		{name: "svg", declared: "image/svg+xml", data: []byte("<svg/>")},
		{name: "empty", declared: "image/png"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			got, ok := SupportedType(tt.declared, tt.data)
			assert.Equal(t, tt.want, got)
			assert.Equal(t, tt.want != "", ok)
		})
	}
}

func TestSelectRejectsBadImages(t *testing.T) {
	t.Parallel()

	part := resultWith("call_1",
		llm.ImageData{MIMEType: "image/jpg", Data: toolimagetest.JPEG(2, 2)},
		llm.ImageData{MIMEType: "image/svg+xml", Data: []byte("<svg/>")},
		llm.ImageData{MIMEType: "image/png"},
		llm.ImageData{MIMEType: "image/png", Data: toolimagetest.PNG(maxImageEdge+1, 1)},
		llm.ImageData{MIMEType: "image/png", Data: append(toolimagetest.PNG(1, 1), bytes.Repeat([]byte{0}, maxImageBytes)...)},
		llm.ImageData{MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
	)
	part.ImagesOmitted = 2

	sel := Select([]llm.Message{{Role: llm.RoleUser, Content: []llm.Part{part}}}, "image/png", "image/jpeg", "image/webp")

	require.Len(t, sel.Images(part), 1)
	assert.Equal(t, "image/jpeg", sel.Images(part)[0].MIMEType)
	assert.Equal(t, []string{
		"[5 image(s) this tool result says are attached could not be shown to this model]",
		"[2 image(s) this tool result says are attached are not available]",
	}, sel.Notes(part))
}

func TestSelectKeepsNewestWithinRequestLimits(t *testing.T) {
	t.Parallel()

	oldest := resultWith("oldest", pngImage())

	newer := make([]*llm.ToolResponsePart, 0, maxImagesPerRequest)
	newerParts := make([]llm.Part, 0, maxImagesPerRequest)

	for range maxImagesPerRequest - 1 {
		part := resultWith("newer", pngImage())
		newer = append(newer, part)
		newerParts = append(newerParts, part)
	}

	newest := resultWith("newest", pngImage(), pngImage())
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{oldest}},
		{Role: llm.RoleUser, Content: newerParts},
		{Role: llm.RoleUser, Content: []llm.Part{newest}},
	}

	sel := Select(msgs)
	assert.Len(t, sel.Images(newest), 2)
	assert.Empty(t, sel.Images(newer[0]))
	assert.Len(t, sel.Images(newer[1]), 1)
	assert.Empty(t, sel.Images(oldest))
	assert.Equal(t, []string{NotShownNote(1)}, sel.Notes(oldest))

	big := func() llm.ImageData {
		return llm.ImageData{MIMEType: "image/png", Data: append(toolimagetest.PNG(1, 1), bytes.Repeat([]byte{0}, maxImageBytes/2)...)}
	}
	first, second := resultWith("first", big(), big(), big(), big()), resultWith("second", big(), big(), big(), big())
	sel = Select([]llm.Message{{Role: llm.RoleUser, Content: []llm.Part{first, second}}})
	kept := len(sel.Images(first)) + len(sel.Images(second))
	assert.Len(t, sel.Images(second), 3)
	assert.Empty(t, sel.Images(first))
	assert.Equal(t, maxRequestImageBytes/(maxImageBytes/2), kept)
}

func TestCollect(t *testing.T) {
	t.Parallel()

	repeat := func(count int, img llm.ImageData) []llm.ImageData {
		return slices.Repeat([]llm.ImageData{img}, count)
	}
	padded := llm.ImageData{MIMEType: "image/png", Data: append(toolimagetest.PNG(1, 1), make([]byte, 3_000_000)...)}
	jpeg := toolimagetest.JPEG(64, 64)

	for name, tt := range map[string]struct {
		images []llm.ImageData
		want   int
	}{
		"every supported type": {want: 4, images: []llm.ImageData{
			pngImage(),
			{MIMEType: "image/jpeg", Data: jpeg},
			{MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
			{MIMEType: "image/webp", Data: toolimagetest.WebP()},
		}},
		"cut off after the header": {images: []llm.ImageData{
			{MIMEType: "image/png", Data: toolimagetest.PNG(64, 64)[:33]},
			{MIMEType: "image/jpeg", Data: jpeg[:len(jpeg)-20]},
		}},
		"too large to check":           {want: 1, images: []llm.ImageData{{MIMEType: "image/png", Data: toolimagetest.PNG(6000, 5000)}}},
		"more than a request's images": {want: maxImagesPerRequest, images: repeat(300, pngImage())},
		"more than a request's bytes":  {want: 1, images: repeat(10, padded)},
		"bytes left for a small one":   {want: 2, images: append(repeat(10, padded), pngImage())},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			assert.Len(t, Collect(tt.images), tt.want)
		})
	}
}

func TestZeroSelectionCarriesNothing(t *testing.T) {
	t.Parallel()

	part := resultWith("call_1", pngImage())

	var sel Selection
	assert.Empty(t, sel.Images(part))
	assert.Equal(t, []string{NotShownNote(1)}, sel.Notes(part))
}
