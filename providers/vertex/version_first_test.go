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

package vertex

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestVersionFirst(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name, in, want string
	}{
		{"empty object", `{}`, `{"anthropic_version":"` + anthropicVersion + `"}`},
		{"spaced empty object", " {  }", `{"anthropic_version":"` + anthropicVersion + `"  }`},
		{"adds default", `{"a":1}`, `{"anthropic_version":"` + anthropicVersion + `","a":1}`},
		{"moves caller value", `{"a":1,"anthropic_version":"x"}`, `{"anthropic_version":"x","a":1}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			got, err := versionFirst([]byte(tt.in))
			require.NoError(t, err)
			assert.Equal(t, tt.want, string(got))
			assert.True(t, gjson.ValidBytes(got))
		})
	}

	for _, in := range []string{"", "  ", "[]", "null", "\"s\""} {
		_, err := versionFirst([]byte(in))
		require.Error(t, err, "body %q", in)
	}
}
