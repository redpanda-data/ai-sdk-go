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

package llm

import (
	"encoding/base64"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var testImageBytes = []byte("\x89PNG\r\n\x1a\nsecret-image-bytes")

func attachmentPart() *ToolResponsePart {
	return &ToolResponsePart{
		ID:     "t1",
		Name:   "read",
		Result: json.RawMessage(`{}`),
		Attachments: []Attachment{
			{Name: "before.png", MIMEType: "image/png", Omitted: "compacted"},
			{Name: "after.png", MIMEType: "image/png", Data: testImageBytes},
		},
	}
}

func TestToolResponseJSONPreservesAttachmentMetadataNotBytes(t *testing.T) {
	t.Parallel()

	encoded := base64.StdEncoding.EncodeToString(testImageBytes)

	encoders := map[string]func() ([]byte, error){
		"message": func() ([]byte, error) {
			return json.Marshal(Message{Role: RoleUser, Content: []Part{attachmentPart()}})
		},
		"marshalPart": func() ([]byte, error) { return MarshalPart(attachmentPart()) },
		"pointer":     func() ([]byte, error) { return json.Marshal(attachmentPart()) },
		"value":       func() ([]byte, error) { return json.Marshal(*attachmentPart()) },
		"event": func() ([]byte, error) {
			return json.Marshal(ContentPartEvent{Part: attachmentPart()})
		},
	}

	for name, encode := range encoders {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			b, err := encode()
			require.NoError(t, err)
			assert.NotContains(t, string(b), encoded)
			assert.NotContains(t, string(b), `"data"`)
			assert.Contains(t, string(b), `"before.png"`)
			assert.Contains(t, string(b), `"after.png"`)
			assert.Contains(t, string(b), `"omitted":"not_persisted"`)
			assert.Contains(t, string(b), `"omitted":"compacted"`)
		})
	}

	b, err := json.Marshal(Message{Role: RoleUser, Content: []Part{attachmentPart()}})
	require.NoError(t, err)

	var back Message
	require.NoError(t, json.Unmarshal(b, &back))
	tr, ok := back.Content[0].(*ToolResponsePart)
	require.True(t, ok)
	require.Len(t, tr.Attachments, 2)
	assert.Equal(t, Attachment{Name: "before.png", MIMEType: "image/png", Omitted: "compacted"}, tr.Attachments[0])
	assert.Equal(t, Attachment{Name: "after.png", MIMEType: "image/png", Omitted: OmissionNotPersisted}, tr.Attachments[1])

	plain := ToolResponsePart{Attachments: []Attachment{{Data: testImageBytes}}}
	require.NoError(t, json.Unmarshal([]byte(`{"id":"t1","attachments":[{"name":"shot.png","mime_type":"image/png","data":"AAAA"}]}`), &plain))
	require.Len(t, plain.Attachments, 1)
	assert.Empty(t, plain.Attachments[0].Data)
	assert.Equal(t, OmissionEmpty, plain.Attachments[0].Omitted)
}

func TestClonePartCopiesAttachmentBytes(t *testing.T) {
	t.Parallel()

	original := attachmentPart()
	original.Attachments[1].Data = []byte("abc")

	clone, ok := ClonePart(original).(*ToolResponsePart)
	require.True(t, ok)

	clone.Attachments[1].Data[0] = 'z'
	assert.Equal(t, []byte("abc"), original.Attachments[1].Data)
	assert.Equal(t, original.Attachments[0], clone.Attachments[0])
}
