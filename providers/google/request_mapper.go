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

package google

import (
	"encoding/json"
	"errors"
	"fmt"

	"google.golang.org/genai"

	"github.com/redpanda-data/ai-sdk-go/internal/toolimage"
	"github.com/redpanda-data/ai-sdk-go/llm"
)

const (
	mimeTypeJSON                = "application/json"
	metadataKeyThoughtSignature = "gemini_thought_signature"
)

// RequestMapper handles conversion from unified Request to Google API format.
type RequestMapper struct {
	config       *Config
	schemaMapper *SchemaMapper

	// inlineToolImages is set for Gemini 1.x and 2.x, which reject images
	// inside a function response; their images follow it as inline parts.
	inlineToolImages bool
	noImageInput     bool
}

// NewRequestMapper creates a new RequestMapper with the given configuration.
func NewRequestMapper(config *Config) *RequestMapper {
	return &RequestMapper{
		config:       config,
		schemaMapper: NewSchemaMapper(),
	}
}

// ToProvider converts our unified Request to Google API format.
func (rm *RequestMapper) ToProvider(req *llm.Request) ([]*genai.Content, *genai.GenerateContentConfig, error) {
	// Map messages to Content
	contents, systemInstruction, err := rm.mapMessages(req.Messages)
	if err != nil {
		return nil, nil, fmt.Errorf("%w: message mapping failed: %w", llm.ErrRequestMapping, err)
	}

	// Create base config
	config := &genai.GenerateContentConfig{}

	// Set system instruction if present
	if systemInstruction != nil {
		config.SystemInstruction = systemInstruction
	}

	// Apply configuration parameters
	if rm.config.Temperature != nil {
		temp := float32(*rm.config.Temperature)
		config.Temperature = &temp
	}

	if rm.config.TopP != nil {
		topP := float32(*rm.config.TopP)
		config.TopP = &topP
	}

	if rm.config.TopK != nil {
		topK := float32(*rm.config.TopK)
		config.TopK = &topK
	}

	if rm.config.MaxTokens != nil {
		config.MaxOutputTokens = *rm.config.MaxTokens
	}

	if len(rm.config.Stop) > 0 {
		config.StopSequences = rm.config.Stop
	}

	if rm.config.PresencePenalty != nil {
		config.PresencePenalty = rm.config.PresencePenalty
	}

	if rm.config.FrequencyPenalty != nil {
		config.FrequencyPenalty = rm.config.FrequencyPenalty
	}

	// Apply response format from request
	if req.ResponseFormat != nil {
		switch req.ResponseFormat.Type {
		case llm.ResponseFormatJSONObject:
			config.ResponseMIMEType = mimeTypeJSON

		case llm.ResponseFormatJSONSchema:
			if req.ResponseFormat.JSONSchema != nil {
				config.ResponseMIMEType = mimeTypeJSON
				// Convert JSONSchema.Schema (json.RawMessage) to interface{}
				var schemaMap map[string]any
				if err := json.Unmarshal(req.ResponseFormat.JSONSchema.Schema, &schemaMap); err != nil {
					return nil, nil, fmt.Errorf("%w: failed to parse response schema: %w", llm.ErrRequestMapping, err)
				}

				config.ResponseJsonSchema = schemaMap
			}
		}
	}

	// Apply thinking config if enabled
	if rm.config.EnableThinking {
		config.ThinkingConfig = &genai.ThinkingConfig{
			IncludeThoughts: true,
			ThinkingBudget:  rm.config.ThinkingBudget,
		}
		if rm.config.ReasoningEffort != nil {
			config.ThinkingConfig.ThinkingLevel = geminiThinkingLevels[*rm.config.ReasoningEffort]
		}
	}

	// Apply tool definitions if provided
	if len(req.Tools) > 0 {
		tools, err := rm.mapToolDefinitions(req.Tools)
		if err != nil {
			return nil, nil, fmt.Errorf("%w: tool mapping failed: %w", llm.ErrRequestMapping, err)
		}

		config.Tools = tools

		// Apply tool choice if specified
		if req.ToolChoice != nil {
			toolConfig, err := rm.mapToolChoice(req.ToolChoice)
			if err != nil {
				return nil, nil, fmt.Errorf("%w: tool choice mapping failed: %w", llm.ErrRequestMapping, err)
			}

			config.ToolConfig = toolConfig
		}
	}

	return contents, config, nil
}

// mapMessages converts our unified messages to Gemini Content format.
// It separates system messages from user/assistant messages.
func (rm *RequestMapper) mapMessages(messages []llm.Message) ([]*genai.Content, *genai.Content, error) {
	var contents []*genai.Content
	var systemInstruction *genai.Content

	var images toolimage.Selection
	if !rm.noImageInput {
		images = toolimage.Select(messages, geminiImageTypes...)
	}

	for _, msg := range messages {
		switch msg.Role {
		case llm.RoleSystem:
			// System messages go into the system instruction
			parts, err := rm.mapParts(msg.Content, images)
			if err != nil {
				return nil, nil, err
			}

			systemInstruction = &genai.Content{
				Role:  "", // System instruction doesn't have a role
				Parts: parts,
			}

		case llm.RoleUser:
			parts, err := rm.mapParts(msg.Content, images)
			if err != nil {
				return nil, nil, err
			}

			contents = append(contents, &genai.Content{
				Role:  genai.RoleUser,
				Parts: parts,
			})

		case llm.RoleAssistant:
			parts, err := rm.mapParts(msg.Content, images)
			if err != nil {
				return nil, nil, err
			}

			// A truncated turn can reach us with no content parts (e.g. a
			// max_tokens cut whose only block was a partial tool_use the
			// streaming finalizer dropped, or a reasoning-only turn — reasoning
			// parts are skipped in mapParts). Gemini rejects a Content with
			// empty Parts, so replaying such a persisted turn fails the whole
			// request. Substitute a single minimal text block, matching the
			// anthropic mapper. The placeholder is non-whitespace for the same
			// robustness reasons (whitespace-only text can be stripped back to
			// empty).
			if len(parts) == 0 {
				parts = append(parts, genai.NewPartFromText("(truncated)"))
			}

			contents = append(contents, &genai.Content{
				Role:  genai.RoleModel,
				Parts: parts,
			})

		default:
			return nil, nil, fmt.Errorf("unsupported message role: %s", msg.Role)
		}
	}

	return contents, systemInstruction, nil
}

// mapParts converts unified Parts to Gemini Parts.
// TODO: only text/tool/reasoning parts are mapped. The catalog
// advertises image (and on some models audio/video/document) input
// because the models accept it; llm.Part has no binary part yet.
func (rm *RequestMapper) mapParts(parts []llm.Part, images toolimage.Selection) ([]*genai.Part, error) {
	geminiParts := make([]*genai.Part, 0, len(parts))

	var trailing []*genai.Part

	for _, part := range parts {
		switch p := part.(type) {
		case *llm.TextPart:
			geminiParts = append(geminiParts, genai.NewPartFromText(p.Text))

		case *llm.ToolRequestPart:
			// Parse arguments as map for function call
			var args map[string]any
			if err := json.Unmarshal(p.Arguments, &args); err != nil {
				return nil, fmt.Errorf("failed to parse tool arguments: %w", err)
			}

			geminiPart := genai.NewPartFromFunctionCall(p.Name, args)

			// Restore thought signature preserved from previous response (required for Gemini 3 Pro)
			if p.Metadata != nil {
				if sig, ok := p.Metadata[metadataKeyThoughtSignature].([]byte); ok {
					geminiPart.ThoughtSignature = sig
				}
			}

			geminiParts = append(geminiParts, geminiPart)

		case *llm.ToolResponsePart:
			// Parse result as map for function response
			var response map[string]any
			if err := json.Unmarshal(p.Result, &response); err != nil {
				// If unmarshaling fails, wrap the raw result
				response = map[string]any{
					"result": string(p.Result),
				}
			}

			sendable := images.Images(p)

			if notes := images.Notes(p); len(notes) > 0 {
				if _, taken := response[imageNotesKey]; taken {
					response = map[string]any{"result": response}
				} else if response == nil {
					response = map[string]any{}
				}

				response[imageNotesKey] = notes
			}

			if len(sendable) == 0 {
				geminiParts = append(geminiParts, genai.NewPartFromFunctionResponse(p.ID, response))
				continue
			}

			if rm.inlineToolImages {
				geminiParts = append(geminiParts, genai.NewPartFromFunctionResponse(p.ID, response))

				trailing = append(trailing, genai.NewPartFromText(toolimage.CallLabel(p)))
				for _, img := range sendable {
					trailing = append(trailing, genai.NewPartFromBytes(img.Data, img.MIMEType))
				}

				continue
			}

			images := make([]*genai.FunctionResponsePart, 0, len(sendable))
			for _, img := range sendable {
				images = append(images, genai.NewFunctionResponsePartFromBytes(img.Data, img.MIMEType))
			}

			geminiParts = append(geminiParts, genai.NewPartFromFunctionResponseWithParts(p.ID, response, images))

		case *llm.ToolSearchPart:
			continue

		case *llm.ReasoningPart:
			// Gemini thinking is handled automatically by the ThinkingConfig
			// and returned in the response. We don't need to include it in the request.
			// Skip reasoning parts in the input.
			_ = p
			continue

		default:
			return nil, fmt.Errorf("unsupported part type: %T", part)
		}
	}

	return append(geminiParts, trailing...), nil
}

// imageNotesKey holds a function response's image notes beside its result.
const imageNotesKey = "image_notes"

// geminiImageTypes are the tool image types Gemini accepts; it takes no GIF.
var geminiImageTypes = []string{"image/png", "image/jpeg", "image/webp"}

// mapToolDefinitions converts our tool definitions to Gemini format.
func (rm *RequestMapper) mapToolDefinitions(tools []llm.ToolDefinition) ([]*genai.Tool, error) {
	functionDeclarations := make([]*genai.FunctionDeclaration, 0, len(tools))

	for _, tool := range tools {
		// Parse the JSON schema
		var schemaMap map[string]any
		if err := json.Unmarshal(tool.Parameters, &schemaMap); err != nil {
			return nil, fmt.Errorf("failed to parse tool schema for %s: %w", tool.Name, err)
		}

		// Adapt the schema for Google (though Google uses standard JSON Schema)
		schema := rm.schemaMapper.AdaptSchemaForGoogle(schemaMap)

		funcDecl := &genai.FunctionDeclaration{
			Name:        tool.Name,
			Description: tool.Description,
			// Use JSON Schema format (preferred for flexibility)
			ParametersJsonSchema: schema,
		}

		functionDeclarations = append(functionDeclarations, funcDecl)
	}

	// Gemini expects tools to be wrapped in a Tool struct
	return []*genai.Tool{
		{
			FunctionDeclarations: functionDeclarations,
		},
	}, nil
}

// mapToolChoice converts our tool choice to Gemini format.
func (rm *RequestMapper) mapToolChoice(choice *llm.ToolChoice) (*genai.ToolConfig, error) {
	config := &genai.ToolConfig{}

	switch choice.Type {
	case llm.ToolChoiceAuto:
		config.FunctionCallingConfig = &genai.FunctionCallingConfig{
			Mode: genai.FunctionCallingConfigModeAuto,
		}

	case llm.ToolChoiceRequired:
		config.FunctionCallingConfig = &genai.FunctionCallingConfig{
			Mode: genai.FunctionCallingConfigModeAny,
		}

	case llm.ToolChoiceNone:
		config.FunctionCallingConfig = &genai.FunctionCallingConfig{
			Mode: genai.FunctionCallingConfigModeNone,
		}

	case llm.ToolChoiceSpecific:
		if choice.Name == nil || *choice.Name == "" {
			return nil, errors.New("tool name required for ToolChoiceSpecific")
		}

		config.FunctionCallingConfig = &genai.FunctionCallingConfig{
			Mode:                 genai.FunctionCallingConfigModeAny,
			AllowedFunctionNames: []string{*choice.Name},
		}

	default:
		return nil, fmt.Errorf("unsupported tool choice type: %s", choice.Type)
	}

	return config, nil
}
