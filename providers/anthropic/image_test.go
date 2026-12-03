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
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

func mapMessagesJSON(t *testing.T, messages ...llm.Message) string {
	t.Helper()

	rm := NewRequestMapper(&Config{ModelName: ModelClaudeOpus5, MaxTokens: 1024})

	apiReq, err := rm.ToProvider(&llm.Request{Messages: messages})
	require.NoError(t, err)

	raw, err := json.Marshal(apiReq.Messages)
	require.NoError(t, err)

	return string(raw)
}

func TestMapToolResultWithImage(t *testing.T) {
	t.Parallel()

	got := mapMessagesJSON(t,
		llm.NewMessage(llm.RoleUser, llm.NewTextPart("look")),
		llm.NewMessage(llm.RoleAssistant, llm.NewToolRequestPart("call_1", "screenshot", json.RawMessage(`{}`))),
		llm.NewMessage(llm.RoleUser, &llm.ToolResponsePart{
			ID:     "call_1",
			Name:   "screenshot",
			Result: json.RawMessage(`{"ok":true}`),
			Content: []llm.Part{
				llm.NewImagePart("image/png", []byte("abc")),
				&llm.ImagePart{URL: "https://example.com/a.png"},
			},
		}),
	)

	assert.JSONEq(t, `[
		{"role":"user","content":[{"type":"text","text":"look"}]},
		{"role":"assistant","content":[{"type":"tool_use","id":"call_1","name":"screenshot","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","is_error":false,"content":[
			{"type":"text","text":"{\"ok\":true}"},
			{"type":"image","source":{"type":"base64","media_type":"image/png","data":"YWJj"}},
			{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}
		]}]}
	]`, got)
}

func TestMapUserImageMessage(t *testing.T) {
	t.Parallel()

	got := mapMessagesJSON(t, llm.NewMessage(llm.RoleUser,
		llm.NewTextPart("what is this?"),
		llm.NewImagePart("image/jpeg", []byte("abc")),
	))

	assert.JSONEq(t, `[{"role":"user","content":[
		{"type":"text","text":"what is this?"},
		{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"YWJj"}}
	]}]`, got)
}

func TestMapImageErrors(t *testing.T) {
	t.Parallel()

	rm := NewRequestMapper(&Config{ModelName: ModelClaudeOpus5, MaxTokens: 1024})

	cases := []struct {
		name string
		msg  llm.Message
	}{
		{"assistant image", llm.NewMessage(llm.RoleAssistant, llm.NewImagePart("image/png", []byte("x")))},
		{"invalid image", llm.NewMessage(llm.RoleUser, &llm.ImagePart{})},
		{"unsupported tool content", llm.NewMessage(llm.RoleUser, &llm.ToolResponsePart{
			ID: "c", Name: "n", Content: []llm.Part{llm.NewReasoningPart("r")},
		})},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, err := rm.ToProvider(&llm.Request{Messages: []llm.Message{tc.msg}})
			require.ErrorIs(t, err, llm.ErrRequestMapping)
		})
	}
}
