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

func TestToolDefinitionReadOnlyJSON(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		readOnly *bool
		want     string
	}{
		{name: "unknown is omitted", readOnly: nil, want: `{"name":"t","description":"","parameters":null}`},
		{name: "write", readOnly: new(false), want: `{"name":"t","description":"","parameters":null,"read_only":false}`},
		{name: "read-only", readOnly: new(true), want: `{"name":"t","description":"","parameters":null,"read_only":true}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			data, err := json.Marshal(llm.ToolDefinition{Name: "t", ReadOnly: tt.readOnly})
			require.NoError(t, err)
			assert.JSONEq(t, tt.want, string(data))

			var decoded llm.ToolDefinition
			require.NoError(t, json.Unmarshal(data, &decoded))
			assert.Equal(t, tt.readOnly, decoded.ReadOnly)
		})
	}
}
