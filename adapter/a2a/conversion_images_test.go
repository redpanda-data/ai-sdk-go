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

package a2a

import (
	"encoding/base64"
	"encoding/json"
	"testing"

	"github.com/a2aproject/a2a-go/a2a"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/agent"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

func TestToolResponseAttachmentBytesNeverReachA2A(t *testing.T) {
	t.Parallel()

	imageBytes := []byte("\x89PNG\r\n\x1a\nscreenshot-bytes")
	part := &llm.ToolResponsePart{
		ID:          "call_1",
		Name:        "screenshot",
		Result:      json.RawMessage(`{"ok":true}`),
		Attachments: []llm.Attachment{{Name: "page.png", MIMEType: "image/png", Data: imageBytes}},
	}
	encoded := base64.StdEncoding.EncodeToString(imageBytes)

	converted := MessageFromLLM(llm.NewMessage(llm.RoleUser, part))
	require.Len(t, converted.Parts, 1)

	data, ok := converted.Parts[0].(a2a.DataPart)
	require.True(t, ok)

	attachments, ok := data.Data["attachments"].([]any)
	require.True(t, ok)
	require.Len(t, attachments, 1)

	first, ok := attachments[0].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "page.png", first["name"])
	assert.Equal(t, "image/png", first["mime_type"])
	assert.Equal(t, "not_persisted", first["omitted"])
	assert.NotContains(t, first, "data")

	wire, err := json.Marshal(converted)
	require.NoError(t, err)
	assert.NotContains(t, string(wire), encoded)

	event, err := json.Marshal(agent.ToolResponseEvent{Response: *part})
	require.NoError(t, err)
	assert.NotContains(t, string(event), encoded)
	assert.Contains(t, string(event), `"omitted":"not_persisted"`)
}
