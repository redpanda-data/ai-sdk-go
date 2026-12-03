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

package openai

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
	"github.com/openai/openai-go/v3/shared"
	"github.com/openai/openai-go/v3/shared/constant"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

// RequestMapper handles conversion from unified Request to OpenAI API format.
type RequestMapper struct {
	config             *Config
	schemaMapper       *SchemaMapper
	encryptedReasoning bool
}

// NewRequestMapper creates a new RequestMapper with the given configuration.
func NewRequestMapper(config *Config) *RequestMapper {
	return &RequestMapper{
		config:       config,
		schemaMapper: NewSchemaMapper(),
	}
}

// ToProvider converts our unified Request to OpenAI Responses API format.
func (rm *RequestMapper) ToProvider(req *llm.Request) (responses.ResponseNewParams, error) {
	// Create base request for Responses API
	apiReq := responses.ResponseNewParams{
		Model: rm.config.ModelName,
	}

	// Map input using message format
	inputItems, err := rm.mapMessagesToInputItems(req.Messages)
	if err != nil {
		return apiReq, fmt.Errorf("%w: message mapping failed: %w", llm.ErrRequestMapping, err)
	}

	apiReq.Input = responses.ResponseNewParamsInputUnion{
		OfInputItemList: inputItems,
	}

	// Apply configuration parameters
	if rm.config.Temperature != nil {
		apiReq.Temperature = openai.Float(*rm.config.Temperature)
	}

	if rm.config.MaxTokens != nil {
		apiReq.MaxOutputTokens = openai.Int(int64(*rm.config.MaxTokens))
	}

	if rm.config.Store != nil {
		apiReq.Store = openai.Bool(*rm.config.Store)
		if !*rm.config.Store && rm.encryptedReasoning {
			apiReq.Include = []responses.ResponseIncludable{responses.ResponseIncludableReasoningEncryptedContent}
		}
	}

	// Apply reasoning parameters for reasoning models
	// The OpenAI SDK uses awkward discriminated unions - we need to initialize
	// the OfReasoning struct once and then set both fields on it
	if rm.config.ReasoningEffort != nil || rm.config.ReasoningSummary != nil {
		reasoningConfig := shared.ReasoningParam{}

		if rm.config.ReasoningEffort != nil {
			// The field expects a param.Opt[string]. We use param.NewOpt to wrap our value.
			reasoningConfig.Effort = shared.ReasoningEffort(*rm.config.ReasoningEffort)
		}

		if rm.config.ReasoningSummary != nil {
			reasoningConfig.Summary = shared.ReasoningSummary(*rm.config.ReasoningSummary)
		}

		apiReq.Reasoning = reasoningConfig
	}

	// The SDK's canonical tier names are OpenAI's wire values.
	if rm.config.ServiceTier != nil {
		apiReq.ServiceTier = responses.ResponseNewParamsServiceTier(*rm.config.ServiceTier)
	}

	// Apply tool definitions if provided
	if len(req.Tools) > 0 {
		tools, err := rm.mapToolDefinitions(req.Tools)
		if err != nil {
			return apiReq, fmt.Errorf("%w: tool mapping failed: %w", llm.ErrRequestMapping, err)
		}

		if req.ToolSearch {
			tools = nativeSearchTools(req.Tools, tools)
		}

		apiReq.Tools = tools

		// Apply tool choice if specified
		if req.ToolChoice != nil {
			toolChoice, err := rm.mapToolChoice(req.ToolChoice)
			if err != nil {
				return apiReq, fmt.Errorf("%w: tool choice mapping failed: %w", llm.ErrRequestMapping, err)
			}

			apiReq.ToolChoice = toolChoice
		}
	}

	// Apply response format for structured output
	if req.ResponseFormat != nil {
		textConfig, err := rm.mapResponseFormat(req.ResponseFormat)
		if err != nil {
			return apiReq, fmt.Errorf("%w: response format mapping failed: %w", llm.ErrRequestMapping, err)
		}

		apiReq.Text = textConfig
	}

	return apiReq, nil
}

// mapMessagesToInputItems converts messages to the Responses API input format.
// This method handles all message types including regular messages, tool requests, and tool responses.
// Only text, image, tool and reasoning parts are mapped. The catalog
// advertises audio/video/document input on some models, but llm.Part has no
// part for them yet.
func (rm *RequestMapper) mapMessagesToInputItems(messages []llm.Message) ([]responses.ResponseInputItemUnionParam, error) {
	items := make([]responses.ResponseInputItemUnionParam, 0, len(messages)*2) // Pre-allocate for potential expansion

	for _, msg := range messages {
		var pending responses.ResponseInputMessageContentListParam

		flush := func() error {
			if len(pending) == 0 {
				return nil
			}

			item, err := rm.mapContentListMessage(pending, msg.Role)
			if err != nil {
				return err
			}

			items = append(items, item)
			pending = nil

			return nil
		}

		withImages := hasImagePart(msg)

		// Process each part in the message content
		for _, part := range msg.Content {
			switch part.(type) {
			case *llm.TextPart, *llm.ImagePart:
			default:
				if err := flush(); err != nil {
					return nil, err
				}
			}

			switch p := part.(type) {
			case *llm.ToolSearchPart:
				if p != nil && p.Provider == ProviderName {
					items = append(items, param.Override[responses.ResponseInputItemUnionParam](p.Data))
				}

			case *llm.TextPart:
				if withImages {
					pending = append(pending, responses.ResponseInputContentUnionParam{
						OfInputText: &responses.ResponseInputTextParam{Text: p.Text},
					})

					continue
				}

				item, err := rm.mapTextMessage(p, msg.Role)
				if err != nil {
					return nil, err
				}

				items = append(items, item)

			case *llm.ImagePart:
				if msg.Role != llm.RoleUser {
					return nil, fmt.Errorf("%w: image parts require RoleUser, got %s", llm.ErrRequestMapping, msg.Role)
				}

				if err := p.Validate(); err != nil {
					return nil, fmt.Errorf("%w: %w", llm.ErrRequestMapping, err)
				}

				pending = append(pending, responses.ResponseInputContentUnionParam{
					OfInputImage: &responses.ResponseInputImageParam{
						Detail:   responses.ResponseInputImageDetailAuto,
						ImageURL: param.NewOpt(imageURL(p)),
					},
				})

			case *llm.ToolRequestPart:
				// Tool requests must be in RoleAssistant messages
				if msg.Role != llm.RoleAssistant {
					return nil, fmt.Errorf("%w: tool request parts require RoleAssistant, got %s", llm.ErrRequestMapping, msg.Role)
				}

				item, err := rm.mapToolRequestMessage(p)
				if err != nil {
					return nil, err
				}

				items = append(items, item)

			case *llm.ToolResponsePart:
				// Tool responses must be in RoleUser messages
				if msg.Role != llm.RoleUser {
					return nil, fmt.Errorf("%w: tool response parts require RoleUser, got %s", llm.ErrRequestMapping, msg.Role)
				}

				item, err := rm.mapToolResponseMessage(p)
				if err != nil {
					return nil, err
				}

				items = append(items, item)

			case *llm.ReasoningPart:
				items = appendReasoningItem(items, p)

			default:
				return nil, fmt.Errorf("failed mapping unknown part type: %T", part)
			}
		}

		if err := flush(); err != nil {
			return nil, err
		}
	}

	return items, nil
}

func hasImagePart(msg llm.Message) bool {
	for _, part := range msg.Content {
		if _, ok := part.(*llm.ImagePart); ok {
			return true
		}
	}

	return false
}

func imageURL(p *llm.ImagePart) string {
	if p.URL != "" {
		return p.URL
	}

	return "data:" + p.MediaType + ";base64," + base64.StdEncoding.EncodeToString(p.Data)
}

// mapContentListMessage converts a run of text and image parts to one message
// input item with a content list.
func (rm *RequestMapper) mapContentListMessage(content responses.ResponseInputMessageContentListParam, role llm.MessageRole) (responses.ResponseInputItemUnionParam, error) {
	apiRole, err := rm.mapRoleToAPI(role)
	if err != nil {
		return responses.ResponseInputItemUnionParam{}, err
	}

	return responses.ResponseInputItemUnionParam{
		OfMessage: &responses.EasyInputMessageParam{
			Role:    apiRole,
			Content: responses.EasyInputMessageContentUnionParam{OfInputItemContentList: content},
		},
	}, nil
}

// mapTextMessage converts a text part to an API message input item.
func (rm *RequestMapper) mapTextMessage(part *llm.TextPart, role llm.MessageRole) (responses.ResponseInputItemUnionParam, error) {
	apiRole, err := rm.mapRoleToAPI(role)
	if err != nil {
		return responses.ResponseInputItemUnionParam{}, err
	}

	apiMsg := responses.EasyInputMessageParam{
		Role: apiRole,
		Content: responses.EasyInputMessageContentUnionParam{
			OfString: param.NewOpt(part.Text),
		},
	}

	return responses.ResponseInputItemUnionParam{
		OfMessage: &apiMsg,
	}, nil
}

// mapToolRequestMessage converts a tool request part to a function call input item.
func (*RequestMapper) mapToolRequestMessage(part *llm.ToolRequestPart) (responses.ResponseInputItemUnionParam, error) {
	if part == nil {
		return responses.ResponseInputItemUnionParam{}, errors.New("nil ToolRequestPart")
	}

	functionCall := &responses.ResponseFunctionToolCallParam{
		CallID:    part.ID,
		Name:      part.Name,
		Arguments: string(part.Arguments),
		Type:      constant.FunctionCall(""),
	}

	if namespace, ok := part.Metadata["openai_namespace"].(string); ok {
		functionCall.Namespace = param.NewOpt(namespace)
	}

	return responses.ResponseInputItemUnionParam{
		OfFunctionCall: functionCall,
	}, nil
}

// mapToolResponseMessage converts a tool response part to a function call output input item.
func (*RequestMapper) mapToolResponseMessage(part *llm.ToolResponsePart) (responses.ResponseInputItemUnionParam, error) {
	if part == nil {
		return responses.ResponseInputItemUnionParam{}, errors.New("nil ToolResponsePart")
	}

	output := responses.ResponseInputItemFunctionCallOutputOutputUnionParam{
		OfString: param.NewOpt(string(part.Result)),
	}

	if len(part.Content) > 0 {
		list, err := mapToolOutputContent(part)
		if err != nil {
			return responses.ResponseInputItemUnionParam{}, err
		}

		output = responses.ResponseInputItemFunctionCallOutputOutputUnionParam{
			OfResponseFunctionCallOutputItemArray: list,
		}
	}

	functionOutput := &responses.ResponseInputItemFunctionCallOutputParam{
		CallID: part.ID,
		Output: output,
		Type:   constant.FunctionCallOutput(""),
	}

	return responses.ResponseInputItemUnionParam{
		OfFunctionCallOutput: functionOutput,
	}, nil
}

// mapToolOutputContent builds the array form of a function call output: the
// result as input_text, then one item per content part.
func mapToolOutputContent(part *llm.ToolResponsePart) (responses.ResponseFunctionCallOutputItemListParam, error) {
	if err := part.Validate(); err != nil {
		return nil, fmt.Errorf("%w: %w", llm.ErrRequestMapping, err)
	}

	list := responses.ResponseFunctionCallOutputItemListParam{
		{OfInputText: &responses.ResponseInputTextContentParam{Text: string(part.Result)}},
	}

	for _, c := range part.Content {
		switch v := c.(type) {
		case *llm.TextPart:
			list = append(list, responses.ResponseFunctionCallOutputItemUnionParam{
				OfInputText: &responses.ResponseInputTextContentParam{Text: v.Text},
			})

		case *llm.ImagePart:
			list = append(list, responses.ResponseFunctionCallOutputItemUnionParam{
				OfInputImage: &responses.ResponseInputImageContentParam{
					Detail:   responses.ResponseInputImageContentDetailAuto,
					ImageURL: param.NewOpt(imageURL(v)),
				},
			})
		}
	}

	return list, nil
}

// appendReasoningItem adds a reasoning part to items as part of the
// reasoning item OpenAI issued: a part whose item ID matches the reasoning
// item just before it joins that item as its next summary. OpenAI looks a
// replayed reasoning item up by ID, so the ID must be the issued one, and a
// part with no item ID (for example another provider's thinking) has nothing
// to reference and is skipped.
func appendReasoningItem(items []responses.ResponseInputItemUnionParam, part *llm.ReasoningPart) []responses.ResponseInputItemUnionParam {
	id := reasoningItemID(part)
	if id == "" {
		return items
	}

	summaries := []responses.ResponseReasoningItemSummaryParam{}
	if part.Text != "" {
		summaries = append(summaries, responses.ResponseReasoningItemSummaryParam{
			Text: part.Text,
			Type: constant.SummaryText(""),
		})
	}

	if last := len(items) - 1; last >= 0 && items[last].OfReasoning != nil && items[last].OfReasoning.ID == id {
		items[last].OfReasoning.Summary = append(items[last].OfReasoning.Summary, summaries...)
		if part.Signature != "" && !items[last].OfReasoning.EncryptedContent.Valid() {
			items[last].OfReasoning.EncryptedContent = param.NewOpt(part.Signature)
		}

		return items
	}

	reasoning := &responses.ResponseReasoningItemParam{
		ID:      id,
		Type:    constant.Reasoning(""),
		Summary: summaries,
	}
	if part.Signature != "" {
		reasoning.EncryptedContent = param.NewOpt(part.Signature)
	}

	return append(items, responses.ResponseInputItemUnionParam{OfReasoning: reasoning})
}

// reasoningItemID returns the ID of the reasoning item a part came from.
// Sessions saved before parts kept the item ID hold "<item id>-<summary
// index>"; the suffix is dropped when it matches the part's recorded index.
func reasoningItemID(part *llm.ReasoningPart) string {
	if idx, ok := summaryIndex(part.Metadata[reasoningMetadataSummaryIndex]); ok {
		return strings.TrimSuffix(part.ID, "-"+strconv.Itoa(idx))
	}

	return part.ID
}

// summaryIndex reads a summary index recorded in memory (int, int64) or
// read back from JSON (float64).
func summaryIndex(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), n == float64(int(n))
	default:
		return 0, false
	}
}

// mapResponseFormat converts unified ResponseFormat to OpenAI Responses API format.
func (rm *RequestMapper) mapResponseFormat(format *llm.ResponseFormat) (responses.ResponseTextConfigParam, error) {
	textConfig := responses.ResponseTextConfigParam{}

	switch format.Type {
	case llm.ResponseFormatText:
		// Default is text format
		textParam := shared.NewResponseFormatTextParam()
		textConfig.Format = responses.ResponseFormatTextConfigUnionParam{
			OfText: &textParam,
		}

	case llm.ResponseFormatJSONObject:
		// JSON Mode - generates valid JSON but without schema constraints
		jsonObjectParam := shared.NewResponseFormatJSONObjectParam()
		textConfig.Format = responses.ResponseFormatTextConfigUnionParam{
			OfJSONObject: &jsonObjectParam,
		}

	case llm.ResponseFormatJSONSchema:
		// Structured Outputs - generates JSON matching exact schema
		// NOTE: OpenAI requires all parameters to be "required" and uses union types like ["string", "null"]
		// for optional fields. We automatically transform standard JSON schemas to meet these requirements.
		// See: https://platform.openai.com/docs/guides/structured-outputs#all-fields-must-be-required
		if format.JSONSchema == nil {
			return responses.ResponseTextConfigParam{}, errors.New("JSONSchema is required when Type is json_schema")
		}

		// Parse the original schema
		var originalSchema map[string]any

		err := json.Unmarshal(format.JSONSchema.Schema, &originalSchema)
		if err != nil {
			return responses.ResponseTextConfigParam{}, fmt.Errorf("invalid JSON schema: %w", err)
		}

		// Transform the schema for OpenAI compatibility using the schema mapper
		schemaMap := rm.schemaMapper.AdaptSchemaForOpenAI(originalSchema)

		textConfig.Format = responses.ResponseFormatTextConfigUnionParam{
			OfJSONSchema: &responses.ResponseFormatTextJSONSchemaConfigParam{
				Type:        "json_schema",
				Name:        format.JSONSchema.Name,
				Schema:      schemaMap, // Use the transformed schema
				Description: param.NewOpt(format.JSONSchema.Description),
				Strict:      param.NewOpt(true), // Always enable strict mode for maximum reliability
			},
		}

	default:
		return responses.ResponseTextConfigParam{}, fmt.Errorf("unsupported response format type: %s", format.Type)
	}

	return textConfig, nil
}

func (*RequestMapper) mapRoleToAPI(role llm.MessageRole) (responses.EasyInputMessageRole, error) {
	switch role {
	case llm.RoleUser:
		return responses.EasyInputMessageRoleUser, nil
	case llm.RoleAssistant:
		return responses.EasyInputMessageRoleAssistant, nil
	case llm.RoleSystem:
		return responses.EasyInputMessageRoleSystem, nil
	default:
		return "", fmt.Errorf("unsupported message role for OpenAI Responses API: %s", role)
	}
}

// mapToolDefinitions converts unified tool definitions to OpenAI Responses API function tools.
// Each tool definition is mapped to a FunctionTool variant in the ToolUnionParam.
func (rm *RequestMapper) mapToolDefinitions(tools []llm.ToolDefinition) ([]responses.ToolUnionParam, error) {
	apiTools := make([]responses.ToolUnionParam, 0, len(tools))

	for _, tool := range tools {
		// Parse the parameters JSON schema
		var parametersMap map[string]any
		if len(tool.Parameters) > 0 {
			err := json.Unmarshal(tool.Parameters, &parametersMap)
			if err != nil {
				return nil, fmt.Errorf("invalid parameters JSON for tool %s: %w", tool.Name, err)
			}
		} else {
			// If no parameters provided, use an empty object schema
			parametersMap = map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			}
		}

		// Apply OpenAI schema transformation to ensure compatibility
		// This ensures all properties are marked as required and uses union types for optional fields
		adaptedSchema := rm.schemaMapper.AdaptSchemaForOpenAI(parametersMap)

		// Create function tool parameter
		functionTool := &responses.FunctionToolParam{
			Type:        constant.Function(""),
			Name:        tool.Name,
			Description: param.NewOpt(tool.Description),
			Parameters:  adaptedSchema,      // Use the OpenAI-adapted schema
			Strict:      param.NewOpt(true), // Enable strict parameter validation for reliability
		}

		// Create the tool union parameter with the function variant
		toolUnion := responses.ToolUnionParam{
			OfFunction: functionTool,
		}

		apiTools = append(apiTools, toolUnion)
	}

	return apiTools, nil
}

// mapToolChoice converts unified ToolChoice to OpenAI Responses API format.
func (*RequestMapper) mapToolChoice(choice *llm.ToolChoice) (responses.ResponseNewParamsToolChoiceUnion, error) {
	var toolChoice responses.ResponseNewParamsToolChoiceUnion

	switch choice.Type {
	case llm.ToolChoiceAuto:
		toolChoice.OfToolChoiceMode = param.NewOpt(responses.ToolChoiceOptionsAuto)
	case llm.ToolChoiceNone:
		toolChoice.OfToolChoiceMode = param.NewOpt(responses.ToolChoiceOptionsNone)
	case llm.ToolChoiceRequired:
		toolChoice.OfToolChoiceMode = param.NewOpt(responses.ToolChoiceOptionsRequired)
	case llm.ToolChoiceSpecific:
		if choice.Name == nil {
			return toolChoice, errors.New("tool name is required when ToolChoice type is 'specific'")
		}
		// For specific tool choice, we need to use the OfFunctionTool variant
		toolChoice.OfFunctionTool = &responses.ToolChoiceFunctionParam{
			Type: "function",
			Name: *choice.Name,
		}
	default:
		return toolChoice, fmt.Errorf("unsupported tool choice type: %s", choice.Type)
	}

	return toolChoice, nil
}
