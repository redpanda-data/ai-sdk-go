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

package llm_test

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

func TestImagePart_RoundTrip(t *testing.T) {
	t.Parallel()

	cases := []llm.Part{
		llm.NewImagePart("image/png", []byte{0x89, 'P', 'N', 'G'}),
		&llm.ImagePart{URL: "https://example.com/a.png"},
		&llm.ToolResponsePart{
			ID:     "call_1",
			Name:   "screenshot",
			Result: json.RawMessage(`{"ok":true}`),
			Content: []llm.Part{
				llm.NewTextPart("caption"),
				llm.NewImagePart("image/png", []byte("png-bytes")),
				&llm.ImagePart{URL: "https://example.com/b.png"},
			},
		},
	}

	for _, part := range cases {
		raw, err := llm.MarshalPart(part)
		require.NoError(t, err)

		got, err := llm.UnmarshalPart(raw)
		require.NoError(t, err)
		assert.Equal(t, part, got)

		msg := llm.NewMessage(llm.RoleUser, part)
		raw, err = json.Marshal(msg)
		require.NoError(t, err)

		var decoded llm.Message
		require.NoError(t, json.Unmarshal(raw, &decoded))
		assert.Equal(t, msg, decoded)
	}
}

func TestImagePart_WireShape(t *testing.T) {
	t.Parallel()

	raw, err := llm.MarshalPart(llm.NewImagePart("image/png", []byte("abc")))
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"image","media_type":"image/png","data":"YWJj"}`, string(raw))

	raw, err = llm.MarshalPart(&llm.ToolResponsePart{
		ID: "c", Name: "n", Result: json.RawMessage(`1`),
		Content: []llm.Part{llm.NewImagePart("image/png", []byte("abc"))},
	})
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"tool_response","id":"c","name":"n","result":1,"content":[{"type":"image","media_type":"image/png","data":"YWJj"}]}`, string(raw))
}

func TestToolResponsePart_PlainJSONWithoutContentUnchanged(t *testing.T) {
	t.Parallel()

	raw, err := json.Marshal(llm.ToolResponsePart{ID: "c", Name: "n", Result: json.RawMessage(`{}`), IsError: true})
	require.NoError(t, err)
	assert.JSONEq(t, `{"id":"c","name":"n","result":{},"is_error":true}`, string(raw))
}

func TestImagePart_Validate(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		part    *llm.ImagePart
		wantErr bool
	}{
		{"data", llm.NewImagePart("image/png", []byte("x")), false},
		{"url", &llm.ImagePart{URL: "https://example.com/a.png"}, false},
		{"empty", &llm.ImagePart{}, true},
		{"both", &llm.ImagePart{MediaType: "image/png", Data: []byte("x"), URL: "https://example.com/a.png"}, true},
		{"data without media type", &llm.ImagePart{Data: []byte("x")}, true},
		{"nil", nil, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			err := tc.part.Validate()
			if tc.wantErr {
				require.Error(t, err)

				return
			}

			require.NoError(t, err)
		})
	}
}

func TestToolResponsePart_ValidateContent(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		content []llm.Part
		wantErr bool
	}{
		{"none", nil, false},
		{"text and image", []llm.Part{llm.NewTextPart("a"), llm.NewImagePart("image/png", []byte("x"))}, false},
		{"tool request", []llm.Part{llm.NewToolRequestPart("1", "n", nil)}, true},
		{"reasoning", []llm.Part{llm.NewReasoningPart("r")}, true},
		{"invalid image", []llm.Part{&llm.ImagePart{}}, true},
		{"nil part", []llm.Part{nil}, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			part := &llm.ToolResponsePart{ID: "c", Name: "n", Content: tc.content}

			err := part.Validate()
			if tc.wantErr {
				require.Error(t, err)

				_, merr := llm.MarshalPart(part)
				require.Error(t, merr)

				return
			}

			require.NoError(t, err)
		})
	}
}

func TestClonePart_ImageAndToolContent(t *testing.T) {
	t.Parallel()

	orig := &llm.ToolResponsePart{
		ID: "c", Name: "n",
		Content: []llm.Part{llm.NewImagePart("image/png", []byte("abc"))},
	}

	clone, ok := llm.ClonePart(orig).(*llm.ToolResponsePart)
	require.True(t, ok)
	assert.Equal(t, orig, clone)

	img, ok := clone.Content[0].(*llm.ImagePart)
	require.True(t, ok)

	img.Data[0] = 'z'
	origImg, ok := orig.Content[0].(*llm.ImagePart)
	require.True(t, ok)
	assert.Equal(t, []byte("abc"), origImg.Data)
}
