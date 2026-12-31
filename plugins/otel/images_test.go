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

package otel_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"

	"github.com/redpanda-data/ai-sdk-go/agent"
	"github.com/redpanda-data/ai-sdk-go/llm"
	pluginotel "github.com/redpanda-data/ai-sdk-go/plugins/otel"
	"github.com/redpanda-data/ai-sdk-go/store/session"
)

func TestTracingInterceptor_CountsDroppedAttachments(t *testing.T) {
	t.Parallel()

	reader := sdkmetric.NewManualReader()
	interceptor := pluginotel.New(pluginotel.WithMeterProvider(sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))))
	inv := agent.NewInvocationMetadata(&session.State{ID: "s1"}, agent.Info{})

	for _, event := range []agent.Event{
		agent.ToolResponseEvent{Response: llm.ToolResponsePart{ID: "c1"}},
		agent.ToolResponseEvent{Response: llm.ToolResponsePart{
			ID: "c2",
			Attachments: []llm.Attachment{
				{Name: "a.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
				{Name: "b.png", MIMEType: "image/png", Omitted: llm.OmissionNotPersisted},
			},
		}},
		agent.CompactionEvent{Report: agent.CompactionReport{DroppedAttachments: 3}},
		agent.StatusEvent{Stage: agent.StatusStageTurnCompleted, EvictedAttachments: 4},
	} {
		interceptor.ObserveEvent(t.Context(), inv, event)
	}

	var got metricdata.ResourceMetrics
	require.NoError(t, reader.Collect(t.Context(), &got))
	require.Len(t, got.ScopeMetrics, 1)
	require.Len(t, got.ScopeMetrics[0].Metrics, 1)

	metric := got.ScopeMetrics[0].Metrics[0]
	assert.Equal(t, pluginotel.DroppedAttachmentsMetricName, metric.Name)

	sum, ok := metric.Data.(metricdata.Sum[int64])
	require.True(t, ok)

	counts := map[string]int64{}

	for _, point := range sum.DataPoints {
		reason, _ := point.Attributes.Value("reason")
		counts[reason.AsString()] = point.Value
	}

	assert.Equal(t, map[string]int64{"collection": 2, "compaction": 3, "limit": 4}, counts)
}
