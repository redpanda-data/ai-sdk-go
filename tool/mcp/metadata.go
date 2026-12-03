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
	"encoding/json"

	sdkmcp "github.com/modelcontextprotocol/go-sdk/mcp"
)

// Metadata keys of the tool definitions a Registry discovers.
const (
	// MetadataServer is the registry's server ID.
	MetadataServer = "mcp_server"
	// MetadataTool is the tool's name on the server, before namespacing.
	MetadataTool = "mcp_tool"
	// MetadataAnnotations holds the tool's MCP annotations as their JSON
	// object (readOnlyHint, destructiveHint, idempotentHint, openWorldHint,
	// title), when the server sent any. Annotations are hints from the
	// server, not guarantees.
	MetadataAnnotations = "mcp_annotations"
)

func discoveredToolMetadata(serverID string, remote *sdkmcp.Tool) map[string]any {
	metadata := map[string]any{MetadataServer: serverID, MetadataTool: remote.Name}
	if remote.Annotations == nil {
		return metadata
	}

	raw, err := json.Marshal(remote.Annotations)
	if err != nil {
		return metadata
	}

	var annotations map[string]any
	if json.Unmarshal(raw, &annotations) == nil {
		metadata[MetadataAnnotations] = annotations
	}

	return metadata
}
