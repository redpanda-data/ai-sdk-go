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

func imagePart() *ToolResponsePart {
	return &ToolResponsePart{
		ID: "t1", Name: "read", Result: json.RawMessage(`{}`), ImagesOmitted: 1,
		Images: []ImageData{{MIMEType: "image/png", Data: testImageBytes}},
	}
}

func TestToolResponseJSONStoresImageCountNotBytes(t *testing.T) {
	t.Parallel()

	encoded := base64.StdEncoding.EncodeToString(testImageBytes)

	encoders := map[string]func() ([]byte, error){
		"message":     func() ([]byte, error) { return json.Marshal(Message{Role: RoleUser, Content: []Part{imagePart()}}) },
		"marshalPart": func() ([]byte, error) { return MarshalPart(imagePart()) },
		"pointer":     func() ([]byte, error) { return json.Marshal(imagePart()) },
		"value":       func() ([]byte, error) { return json.Marshal(*imagePart()) },
		"event": func() ([]byte, error) {
			return json.Marshal(ContentPartEvent{Part: imagePart()})
		},
	}

	for name, encode := range encoders {
		t.Run(name, func(t *testing.T) {
			t.Parallel()

			b, err := encode()
			require.NoError(t, err)
			assert.NotContains(t, string(b), encoded)
			assert.NotContains(t, string(b), `"images"`)
			assert.Contains(t, string(b), `"images_omitted":2`)
		})
	}

	b, err := json.Marshal(Message{Role: RoleUser, Content: []Part{imagePart()}})
	require.NoError(t, err)

	var back Message
	require.NoError(t, json.Unmarshal(b, &back))
	tr, ok := back.Content[0].(*ToolResponsePart)
	require.True(t, ok)
	assert.Equal(t, 2, tr.ImagesOmitted)
	assert.Empty(t, tr.Images)

	var plain ToolResponsePart
	require.NoError(t, json.Unmarshal([]byte(`{"id":"t1","images":[{"mime_type":"image/png","data":"AAAA"}]}`), &plain))
	assert.Empty(t, plain.Images)
}

func TestClonePartCopiesImageBytes(t *testing.T) {
	t.Parallel()

	original := imagePart()
	original.Images[0].Data = []byte("abc")

	clone, ok := ClonePart(original).(*ToolResponsePart)
	require.True(t, ok)

	clone.Images[0].Data[0] = 'z'
	assert.Equal(t, []byte("abc"), original.Images[0].Data)
}
