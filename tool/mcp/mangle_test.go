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

package mcp

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// queryGeneratorTools are tool names of a real gateway server whose long ID
// pushes most of its namespaced names over 64 characters. The hash-first form
// gave most of those a leading digit, which Gemini refuses.
var queryGeneratorTools = []string{
	"automatic_feedback_loop", "execute_bigquery_sql", "explain_sql", "generate_sql",
	"get_query_job", "get_query_reasoning", "om_find_context", "om_find_join_path",
	"om_find_related_terms", "om_find_tables_for_term", "om_get_article",
	"om_get_attached_knowledge", "om_get_domain_assets", "om_get_entity_context",
	"om_get_glossary_term", "om_get_lineage", "om_get_pk_fk_constraints",
	"om_get_table_metadata", "om_list_articles", "om_list_domains",
	"om_search_column_descriptions", "om_search_columns", "om_search_glossary_terms",
	"om_search_table_descriptions", "om_submit_feedback", "run_query_job",
	"search_metadata", "submit_feedback", "submit_query",
}

const queryGeneratorServer = "pandaplatform-analytics-query-generator-service"

// assertProviderSafe checks what every provider needs of a function name.
func assertProviderSafe(t *testing.T, name string, maxLen int) {
	t.Helper()

	assert.LessOrEqual(t, len(name), maxLen, "%q is longer than %d", name, maxLen)

	if assert.NotEmpty(t, name) {
		assert.True(t, validLead(name[0]), "%q must start with a letter or an underscore", name)
	}
}

func TestNamespacedToolName(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		serverID string
		tool     string
		want     string // exact result; empty to check only the shape
		keepTool bool   // the result ends in __{tool}
	}{
		{
			name:     "short name passes through",
			serverID: "github",
			tool:     "create-issue",
			want:     "github__create-issue",
		},
		{
			name:     "exactly maxLen passes through",
			serverID: strings.Repeat("a", 30),
			tool:     strings.Repeat("b", 32),
			want:     strings.Repeat("a", 30) + "__" + strings.Repeat("b", 32),
		},
		{
			name:     "one over keeps the tool and most of the server",
			serverID: strings.Repeat("a", 30),
			tool:     strings.Repeat("b", 33),
			keepTool: true,
		},
		{
			name:     "long server ID keeps the tool",
			serverID: queryGeneratorServer,
			tool:     "get_query_reasoning",
			keepTool: true,
		},
		{
			name:     "server ID starting with a digit gets a letter",
			serverID: "1password-" + strings.Repeat("x", 40),
			tool:     "list_vault_items",
			keepTool: true,
		},
		{
			name:     "tool too long for the readable form falls back",
			serverID: "servicenow-catalog",
			tool:     "post_api_sn_sc_servicecatalog_items_by_sys_id_versioning_checkout",
		},
		{
			name:     "tool longer than maxLen falls back",
			serverID: "s",
			tool:     strings.Repeat("x", 100),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			got := namespacedToolName(tt.serverID, tt.tool, maxToolNameLen)
			assertProviderSafe(t, got, maxToolNameLen)
			assert.Equal(t, got, namespacedToolName(tt.serverID, tt.tool, maxToolNameLen), "deterministic")

			if tt.want != "" {
				assert.Equal(t, tt.want, got)
				return
			}

			assert.Len(t, got, maxToolNameLen, "a shortened name uses the whole budget")

			if tt.keepTool {
				assert.True(t, strings.HasSuffix(got, namespaceSep+tt.tool), "%q should keep the tool name whole", got)
			}

			assert.False(t, strings.HasPrefix(got, tt.serverID+namespaceSep),
				"%q must not route as the plain server ID", got)
		})
	}
}

func TestNamespacedToolNameReadableForm(t *testing.T) {
	t.Parallel()

	got := namespacedToolName(queryGeneratorServer, "get_query_reasoning", maxToolNameLen)

	head := maxToolNameLen - len(namespaceSep) - len("get_query_reasoning") - serverHashLen
	assert.Equal(t, queryGeneratorServer[:head], got[:head], "keeps the start of the server ID")
	assert.Equal(t, namespaceSep+"get_query_reasoning", got[head+serverHashLen:])
}

func TestNamespacedToolNameFallbackForm(t *testing.T) {
	t.Parallel()

	tool := "post_api_sn_sc_servicecatalog_items_by_sys_id_versioning_checkout"
	got := namespacedToolName("servicenow-catalog", tool, maxToolNameLen)

	assert.Equal(t, byte(leadLetter), got[0])
	assert.Equal(t, byte('_'), got[1+headHashLen])
	assert.True(t, strings.HasSuffix(got, "sys_id_versioning_checkout"), "%q should end with the tail of the tool", got)
}

// TestNamespacedToolNameQueryGenerator is the regression: every name of a
// real server must be one Gemini accepts, and no two may collide.
func TestNamespacedToolNameQueryGenerator(t *testing.T) {
	t.Parallel()

	seen := map[string]string{}
	shortened := 0

	for _, tool := range queryGeneratorTools {
		got := namespacedToolName(queryGeneratorServer, tool, maxToolNameLen)
		assertProviderSafe(t, got, maxToolNameLen)

		if prev, ok := seen[got]; ok {
			t.Errorf("%q and %q both became %q", prev, tool, got)
		}

		seen[got] = tool
		if got != queryGeneratorServer+namespaceSep+tool {
			shortened++

			assert.True(t, strings.HasSuffix(got, namespaceSep+tool), "%q should keep the tool name whole", got)
		}
	}

	require.Positive(t, shortened, "test setup: some of these names are over 64 characters")
}

func TestNamespacedToolNameShortBudgets(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		maxLen int
	}{
		{"zero", 0},
		{"one", 1},
		{"tiny", 5},
		{"just the fallback hash", 1 + headHashLen},
		{"room for one tail character", 1 + headHashLen + 2},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			got := namespacedToolName("server", strings.Repeat("x", 100), tt.maxLen)
			if tt.maxLen == 0 {
				assert.Empty(t, got)
				return
			}

			assertProviderSafe(t, got, tt.maxLen)
		})
	}
}

func TestNamespacedToolNameDistinct(t *testing.T) {
	t.Parallel()

	// Same kept server prefix and same tool: only the hash tells them apart.
	a := namespacedToolName(strings.Repeat("a", 40)+"-one", "tool_name_long_enough", maxToolNameLen)
	b := namespacedToolName(strings.Repeat("a", 40)+"-two", "tool_name_long_enough", maxToolNameLen)
	assert.NotEqual(t, a, b)

	c := namespacedToolName("servicenow-catalog", "delete_api_sn_sc_servicecatalog_cart_by_sys_id_empty", maxToolNameLen)
	d := namespacedToolName("servicenow-catalog", "post_api_sn_sc_servicecatalog_items_by_sys_id_versioning_checkout", maxToolNameLen)
	assert.NotEqual(t, c, d)
}

func TestNamespaceToolMangling(t *testing.T) {
	t.Parallel()

	t.Run("short names are prefixed normally", func(t *testing.T) {
		t.Parallel()

		c := &clientImpl{serverID: "github"}
		result := c.namespaceTool("create-issue")
		assert.Equal(t, "github__create-issue", result)
		assert.LessOrEqual(t, len(result), maxToolNameLen)
	})

	t.Run("long names get mangled to fit", func(t *testing.T) {
		t.Parallel()

		c := &clientImpl{serverID: "servicenow-catalog"}
		name := "delete_api_sn_sc_servicecatalog_cart_by_sys_id_empty"

		full := "servicenow-catalog__" + name
		require.Greater(t, len(full), maxToolNameLen, "test setup: full name should exceed limit")

		result := c.namespaceTool(name)
		assert.LessOrEqual(t, len(result), maxToolNameLen)
		assert.NotEqual(t, full, result, "should be mangled")
	})

	t.Run("mangling is deterministic", func(t *testing.T) {
		t.Parallel()

		c := &clientImpl{serverID: "servicenow-catalog"}
		a := c.namespaceTool("post_api_sn_sc_servicecatalog_items_by_sys_id_versioning_checkout")
		b := c.namespaceTool("post_api_sn_sc_servicecatalog_items_by_sys_id_versioning_checkout")
		assert.Equal(t, a, b)
	})
}
