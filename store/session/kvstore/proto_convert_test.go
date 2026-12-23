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

package kvstore

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/llm"
	"github.com/redpanda-data/ai-sdk-go/store/session"
	llmpb "github.com/redpanda-data/ai-sdk-go/store/session/kvstore/proto/gen/go/redpanda/llm/v1"
)

// TestProtoSessionState_ConversationIDRoundTrip guards the Schema Registry
// persistence path: the protobuf conversion is field-by-field, so a State
// field that is not wired through both converters silently disappears after a
// save/load.
func TestProtoSessionState_ConversationIDRoundTrip(t *testing.T) {
	t.Parallel()

	orig := &session.State{
		ID:             "agent-tool-child-1",
		ConversationID: "root-conv",
		Messages: []llm.Message{
			llm.NewMessage(llm.RoleUser, llm.NewTextPart("hello")),
		},
		Metadata: map[string]any{"locale": "en"},
	}

	pb, err := toProtoSessionState(orig)
	require.NoError(t, err)
	assert.Equal(t, "root-conv", pb.ConversationId)

	got, err := FromProtoSessionState(pb)
	require.NoError(t, err)

	assert.Equal(t, orig.ID, got.ID)
	assert.Equal(t, "root-conv", got.ConversationID)
	assert.Equal(t, orig.Metadata, got.Metadata)
	require.Len(t, got.Messages, 1)
}

func TestProtoSessionState_EmptyConversationID(t *testing.T) {
	t.Parallel()

	orig := &session.State{ID: "root-1"}

	pb, err := toProtoSessionState(orig)
	require.NoError(t, err)
	assert.Empty(t, pb.ConversationId)

	got, err := FromProtoSessionState(pb)
	require.NoError(t, err)
	assert.Empty(t, got.ConversationID)
	assert.Equal(t, "root-1", session.ConversationID(got))
}

// TestProtoPart_ReplayableReasoningRoundTrip guards the fields providers need
// to replay Claude thinking: a signature with no text, and a redacted block's
// payload with its Metadata["redacted"] marker and producing provider.
func TestProtoPart_ReplayableReasoningRoundTrip(t *testing.T) {
	t.Parallel()

	for _, part := range []*llm.ReasoningPart{
		{Signature: "sig-omitted"},
		{
			Text:      "[redacted thinking]",
			Signature: "opaque-data",
			Metadata:  map[string]any{"redacted": true, "redacted_provider": "anthropic"},
		},
	} {
		encoded, err := toProtoPart(part)
		require.NoError(t, err)

		restored, err := fromProtoPart(encoded)
		require.NoError(t, err)
		assert.Equal(t, part, restored)
	}
}

func TestProtoPart_ToolResponseAttachmentsBecomeOmitted(t *testing.T) {
	t.Parallel()

	resp := llm.NewToolResponsePart("call_1", "read_page", []byte(`{"page":1}`), false)
	resp.Attachments = []llm.Attachment{
		{Name: "before.png", MIMEType: "image/png", Omitted: true, OmittedReason: toolimage.ReasonCompacted},
		{Name: "after.png", MIMEType: "image/png", Data: []byte("png")},
		{Name: "thumb.jpg", MIMEType: "image/jpeg", Data: []byte("jpeg")},
	}

	orig := &session.State{ID: "s", Messages: []llm.Message{llm.NewMessage(llm.RoleUser, resp)}}

	pb, err := toProtoSessionState(orig)
	require.NoError(t, err)

	wire, err := proto.Marshal(pb)
	require.NoError(t, err)

	decoded := &llmpb.SessionState{}
	require.NoError(t, proto.Unmarshal(wire, decoded))

	got, err := FromProtoSessionState(decoded)
	require.NoError(t, err)
	require.Len(t, got.Messages, 1)

	parts := got.Messages[0].ToolResponses()
	require.Len(t, parts, 1)
	assert.Equal(t, []llm.Attachment{
		{Name: "before.png", MIMEType: "image/png", Omitted: true, OmittedReason: toolimage.ReasonCompacted},
		{Name: "after.png", MIMEType: "image/png", Omitted: true, OmittedReason: toolimage.ReasonNotPersisted},
		{Name: "thumb.jpg", MIMEType: "image/jpeg", Omitted: true, OmittedReason: toolimage.ReasonNotPersisted},
	}, parts[0].Attachments)
	assert.JSONEq(t, `{"page":1}`, string(parts[0].Result))
}
