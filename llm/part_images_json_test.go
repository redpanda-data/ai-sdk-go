package llm

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestToolResponseJSONStoresImageCountNotBytes(t *testing.T) {
	t.Parallel()

	msg := Message{Role: RoleUser, Content: []Part{&ToolResponsePart{
		ID: "t1", Result: json.RawMessage(`{}`), ImagesOmitted: 1,
		Images: []ImageData{{MIMEType: "image/png", Data: []byte("\x89PNG")}},
	}}}
	b, err := json.Marshal(msg)
	require.NoError(t, err)
	assert.NotContains(t, string(b), "iVBO")
	assert.Contains(t, string(b), `"images_omitted":2`)

	var back Message
	require.NoError(t, json.Unmarshal(b, &back))
	tr, ok := back.Content[0].(*ToolResponsePart)
	require.True(t, ok)
	assert.Equal(t, 2, tr.ImagesOmitted)
	assert.Empty(t, tr.Images)
}
