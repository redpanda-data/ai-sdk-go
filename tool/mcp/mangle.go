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
	"crypto/sha256"
	"math/big"
)

const (
	// maxToolNameLen is the maximum allowed length for tool names sent to LLM
	// providers. Bedrock enforces 64 characters; this appears to be a common
	// limit across providers.
	maxToolNameLen = 64

	// namespaceSep separates the server ID from the tool name.
	namespaceSep = "__"

	// serverHashLen is the hash that ends a shortened server ID. It only has
	// to tell apart names that share the same kept server prefix and the same
	// tool name, within one agent's tool set: 36^5 is about 60 million.
	serverHashLen = 5

	// minServerHead is the least of the server ID kept in the readable form.
	// A tool name too long to leave this much room falls back to the
	// hash-first form.
	minServerHead = 8

	// headHashLen is the hash that leads the fallback form.
	headHashLen = 10

	// leadLetter starts a shortened name that would otherwise start with a
	// character a provider refuses.
	leadLetter = 't'
)

// namespacedToolName returns serverID__tool, shortened to at most maxLen
// characters when it is longer.
//
// A shortened name is still accepted by every provider: it is at most maxLen
// long and starts with a letter or an underscore. Gemini refuses a function
// name that starts with a digit, and the hash-first form this replaced
// usually did (a base36 SHA-256 has a strong leading-digit bias), so a Gemini
// agent rejected every request to a server with one over-long tool name.
//
// The usual form keeps the whole tool name, the part the model chooses by,
// and as much of the server ID as fits, ending that with a hash of the full
// name:
//
//	{server ID prefix}{5-char hash}__{tool}
//
// e.g. pandaplatform-analytics-query-generator-service__get_query_reasoning
// becomes pandaplatform-analytics-query-generat<hash>__get_query_reasoning.
// The hash sits inside the server part, so the name does not start with its
// own server ID followed by "__", the prefix callers route a call by, and
// starts with another server's only if that ID ends in the same hash.
//
// When the tool name alone leaves less than minServerHead characters of the
// server ID, it falls back to the hash-first form, behind a letter:
//
//	t{10-char hash}_{tail}
//
// The hash is of the full original name, so the mapping is stable.
//
// Assumes ASCII input (MCP tool names are restricted to [a-zA-Z0-9_-]);
// slicing is byte-based and would split a multi-byte rune.
func namespacedToolName(serverID, tool string, maxLen int) string {
	full := serverID + namespaceSep + tool

	if maxLen <= 0 {
		return ""
	}

	if len(full) <= maxLen {
		return full
	}

	// The first base36 character carries the leading-digit bias, so the
	// hashes are taken from the characters after it.
	hash := base36String(sha256Sum(full))[1:]

	// full is longer than maxLen, so the server ID is longer than head.
	if head := maxLen - len(namespaceSep) - len(tool) - serverHashLen; head >= minServerHead {
		prefix := serverID[:head]
		if !validLead(prefix[0]) {
			prefix = string(leadLetter) + prefix[:head-1]
		}

		return prefix + hash[:serverHashLen] + namespaceSep + tool
	}

	prefix := string(leadLetter) + hash[:headHashLen]
	if maxLen <= len(prefix) {
		return prefix[:maxLen]
	}

	available := maxLen - len(prefix) - 1 // -1 for the separator

	return prefix + "_" + full[len(full)-available:]
}

// validLead reports whether every provider accepts c as the first character
// of a tool name. Gemini's grammar is the narrowest: a letter or an
// underscore.
func validLead(c byte) bool {
	return c == '_' || ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z')
}

func sha256Sum(s string) []byte {
	sum := sha256.Sum256([]byte(s))
	return sum[:]
}

func base36String(b []byte) string {
	n := new(big.Int).SetBytes(b)
	return n.Text(36)
}
