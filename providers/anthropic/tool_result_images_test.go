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

package anthropic

import (
	"encoding/base64"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage/toolimagetest"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

func TestToolResultImages(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	pngBytes := toolimagetest.PNG(1, 1)
	resp.Attachments = []llm.Attachment{
		{Name: "page.png", MIMEType: "image/png", Data: pngBytes},
		{Name: "icon.svg", MIMEType: "image/svg+xml", Data: []byte("<svg/>")},
		{Name: "broken.png", MIMEType: "image/png", Data: []byte("not a png")},
	}

	apiReq := mapCachedRequest(t, []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("read it")}},
		{Role: llm.RoleAssistant, Content: []llm.Part{llm.NewToolRequestPart("call_1", "read_page", json.RawMessage(`{}`))}},
		{Role: llm.RoleUser, Content: []llm.Part{resp}},
	})

	body, err := json.Marshal(apiReq.Messages[len(apiReq.Messages)-1])
	require.NoError(t, err)
	assert.Contains(t, string(body), `"type":"image"`)
	assert.Contains(t, string(body), `"media_type":"image/png"`)
	assert.Contains(t, string(body), `"data":"`+base64.StdEncoding.EncodeToString(pngBytes)+`"`)
	assert.NotContains(t, string(body), base64.StdEncoding.EncodeToString([]byte("<svg/>")))
	assert.Contains(t, string(body), `[attachment \"icon.svg\" (image/svg+xml) could not be shown to this model]`)
	assert.Contains(t, string(body), `[attachment \"broken.png\" (image/png) could not be shown to this model]`)
}

func TestToolResultImagesOmitted(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", json.RawMessage(`{"text":"page"}`), false)
	resp.Attachments = []llm.Attachment{
		{Name: "before.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
		{Name: "after.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
	}

	apiReq := mapCachedRequest(t, []llm.Message{
		{Role: llm.RoleUser, Content: []llm.Part{llm.NewTextPart("read it")}},
		{Role: llm.RoleAssistant, Content: []llm.Part{llm.NewToolRequestPart("call_1", "read_page", json.RawMessage(`{}`))}},
		{Role: llm.RoleUser, Content: []llm.Part{resp}},
	})

	result := apiReq.Messages[len(apiReq.Messages)-1].Content[0].OfToolResult
	require.NotNil(t, result)
	require.Len(t, result.Content, 3)
	assert.JSONEq(t, `{"text":"page"}`, result.Content[0].OfText.Text)
	assert.Equal(t, `[attachment "before.png" (image/png) was not persisted]`, result.Content[1].OfText.Text)
	assert.Equal(t, `[attachment "after.png" (image/png) was not persisted]`, result.Content[2].OfText.Text)
}
