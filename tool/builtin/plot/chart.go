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

package plot

import (
	"github.com/redpanda-data/ai-sdk-go/tool"
	"github.com/redpanda-data/ai-sdk-go/tool/builtin/chart"
)

// ChartMediaType identifies validated, declarative charts for client-owned rendering.
//
// Deprecated: use chart.MediaType.
const ChartMediaType = chart.MediaType

// MaxChartInputBytes bounds chart input before JSON decoding.
//
// Deprecated: use chart.MaxInputBytes.
const MaxChartInputBytes = chart.MaxInputBytes

// MaxChartOutputBytes bounds the encoded chart output.
//
// Deprecated: use chart.MaxOutputBytes.
const MaxChartOutputBytes = chart.MaxOutputBytes

// ChartInput is the input contract of NewChart.
//
// Deprecated: use chart.Input.
type ChartInput = chart.Input

// ChartOutput is the result of NewChart.
//
// Deprecated: use chart.Output.
type ChartOutput = chart.Output

// NewChart returns the plot tool with validated chart-data output.
//
// Deprecated: use chart.New, which does not import this package's PNG renderer.
func NewChart() tool.Tool { return chart.New() }
