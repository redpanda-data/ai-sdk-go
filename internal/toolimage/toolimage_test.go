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

func resultWith(id string, atts ...llm.Attachment) *llm.ToolResponsePart {
	part := llm.NewToolResponsePart(id, "read", json.RawMessage(`{}`), false)
	part.Attachments = atts

	return part
}

func pngAttachment(name string) llm.Attachment {
	return llm.Attachment{Name: name, MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)}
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

func TestSelectRejectsBadImagesAndPreservesIdentity(t *testing.T) {
	t.Parallel()

	part := resultWith("call_1",
		llm.Attachment{Name: "photo.jpg", MIMEType: "image/jpg", Data: toolimagetest.JPEG(2, 2)},
		llm.Attachment{Name: "vector.svg", MIMEType: "image/svg+xml", Data: []byte("<svg/>")},
		llm.Attachment{Name: "empty.png", MIMEType: "image/png"},
		llm.Attachment{Name: "wide.png", MIMEType: "image/png", Data: toolimagetest.PNG(maxImageEdge+1, 1)},
		llm.Attachment{Name: "huge.png", MIMEType: "image/png", Data: append(toolimagetest.PNG(1, 1), bytes.Repeat([]byte{0}, maxImageBytes)...)},
		llm.Attachment{Name: "anim.gif", MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
		llm.Attachment{Name: "before.png", MIMEType: "image/png", Omitted: llm.OmissionCompacted},
	)

	sel := Select([]llm.Message{{Role: llm.RoleUser, Content: []llm.Part{part}}}, "image/png", "image/jpeg", "image/webp")

	require.Len(t, sel.Images(part), 1)
	assert.Equal(t, "photo.jpg", sel.Images(part)[0].Name)
	assert.Equal(t, "image/jpeg", sel.Images(part)[0].MIMEType)
	assert.Equal(t, []string{
		`[image 1: "photo.jpg"]`,
		`[attachment "vector.svg" (image/svg+xml) could not be shown to this model]`,
		`[attachment "empty.png" (image/png) could not be shown to this model]`,
		`[attachment "wide.png" (image/png) could not be shown to this model]`,
		`[attachment "huge.png" (image/png) could not be shown to this model]`,
		`[attachment "anim.gif" (image/gif) could not be shown to this model]`,
		`[attachment "before.png" (image/png) was removed during compaction]`,
	}, sel.Notes(part))
}

func TestSelectPreservesIdentityWhenPartialDrop(t *testing.T) {
	t.Parallel()

	part := resultWith("call_1",
		llm.Attachment{Name: "before.png", MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
		llm.Attachment{Name: "after.png", MIMEType: "image/png", Data: toolimagetest.PNG(1, 1)},
	)

	// Gemini rejects GIF: before.png is dropped while after.png survives.
	sel := Select([]llm.Message{{Role: llm.RoleUser, Content: []llm.Part{part}}}, "image/png", "image/jpeg", "image/webp")

	require.Len(t, sel.Images(part), 1)
	assert.Equal(t, "after.png", sel.Images(part)[0].Name)
	assert.Equal(t, []string{`[attachment "before.png" (image/gif) could not be shown to this model]`, `[image 1: "after.png"]`}, sel.Notes(part))
}

func TestSelectKeepsNewestWithinRequestLimits(t *testing.T) {
	t.Parallel()

	oldest := resultWith("oldest", pngAttachment("old.png"))

	newer := make([]*llm.ToolResponsePart, 0, MaxImagesPerRequest)
	newerParts := make([]llm.Part, 0, MaxImagesPerRequest)

	for range MaxImagesPerRequest - 1 {
		part := resultWith("newer", pngAttachment(""))
		newer = append(newer, part)
		newerParts = append(newerParts, part)
	}

	newest := resultWith("newest", pngAttachment("n1.png"), pngAttachment("n2.png"))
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
	assert.Equal(t, []string{`[attachment "old.png" (image/png) could not be shown to this model]`}, sel.Notes(oldest))

	big := func() llm.Attachment {
		return llm.Attachment{MIMEType: "image/png", Data: append(toolimagetest.PNG(1, 1), bytes.Repeat([]byte{0}, maxImageBytes/2)...)}
	}
	first, second := resultWith("first", big(), big(), big(), big()), resultWith("second", big(), big(), big(), big())
	sel = Select([]llm.Message{{Role: llm.RoleUser, Content: []llm.Part{first, second}}})
	kept := len(sel.Images(first)) + len(sel.Images(second))
	assert.Len(t, sel.Images(second), 3)
	assert.Empty(t, sel.Images(first))
	assert.Equal(t, MaxRequestImageBytes/(maxImageBytes/2), kept)
}

func TestCollect(t *testing.T) {
	t.Parallel()

	repeat := func(count int, att llm.Attachment) []llm.Attachment {
		return slices.Repeat([]llm.Attachment{att}, count)
	}
	padded := llm.Attachment{MIMEType: "image/png", Data: append(toolimagetest.PNG(1, 1), make([]byte, 3_000_000)...)}
	jpeg := toolimagetest.JPEG(64, 64)

	for name, tt := range map[string]struct {
		attachments []llm.Attachment
		wantLive    int
	}{
		"every supported type": {wantLive: 4, attachments: []llm.Attachment{
			pngAttachment("a.png"),
			{Name: "b.jpg", MIMEType: "image/jpeg", Data: jpeg},
			{Name: "c.gif", MIMEType: "image/gif", Data: toolimagetest.GIF(1, 1)},
			{Name: "d.webp", MIMEType: "image/webp", Data: toolimagetest.WebP()},
		}},
		"cut off after the header": {attachments: []llm.Attachment{
			{Name: "bad.png", MIMEType: "image/png", Data: toolimagetest.PNG(64, 64)[:33]},
			{Name: "bad.jpg", MIMEType: "image/jpeg", Data: jpeg[:len(jpeg)-20]},
		}},
		"too large to check":           {wantLive: 1, attachments: []llm.Attachment{{MIMEType: "image/png", Data: toolimagetest.PNG(6000, 5000)}}},
		"more than a request's images": {wantLive: MaxImagesPerRequest, attachments: repeat(300, pngAttachment(""))},
		"more than a request's bytes":  {wantLive: 1, attachments: repeat(10, padded)},
		"bytes left for a small one":   {wantLive: 2, attachments: append(repeat(10, padded), pngAttachment("tiny.png"))},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			got := Collect(tt.attachments, 0)
			assert.Len(t, got, len(tt.attachments), "Collect must preserve slice positions")
			assert.Equal(t, tt.wantLive, CountLive(got))
			assert.Equal(t, len(tt.attachments)-tt.wantLive, CountOmitted(got))
		})
	}
}

func TestZeroSelectionCarriesNothing(t *testing.T) {
	t.Parallel()

	part := resultWith("call_1", pngAttachment(""))

	var sel Selection
	assert.Empty(t, sel.Images(part))
	assert.Equal(t, []string{`[attachment 1 (image/png) could not be shown to this model]`}, sel.Notes(part))
}
