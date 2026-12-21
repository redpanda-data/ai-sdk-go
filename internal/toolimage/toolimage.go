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

// Package toolimage holds the wording providers use when a tool result's
// images are not sent with it, so every provider tells the model the same.
package toolimage

import (
	"encoding/base64"
	"fmt"

	"github.com/redpanda-data/ai-sdk-go/llm"
)

// NotShownNote tells the model a tool result carried images this model
// cannot be sent.
func NotShownNote(count int) string {
	return fmt.Sprintf("[%d image(s) from this tool result could not be shown to this model]", count)
}

// OmittedNote tells the model a tool result once carried images that are no
// longer available.
func OmittedNote(count int) string {
	return fmt.Sprintf("[%d image(s) from this tool result are no longer available]", count)
}

// Notes returns the notes for part's omitted images and, when imagesSent is
// false, for its images that will not be sent.
func Notes(part *llm.ToolResponsePart, imagesSent bool) []string {
	var notes []string

	if !imagesSent && len(part.Images) > 0 {
		notes = append(notes, NotShownNote(len(part.Images)))
	}

	if part.ImagesOmitted > 0 {
		notes = append(notes, OmittedNote(part.ImagesOmitted))
	}

	return notes
}

// CallLabel introduces images sent apart from the tool output they came from.
func CallLabel(part *llm.ToolResponsePart) string {
	return fmt.Sprintf("Images from the result of tool call %s (%s):", part.ID, part.Name)
}

// DataURL encodes img as a data URL.
func DataURL(img llm.ImageData) string {
	return "data:" + img.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(img.Data)
}
