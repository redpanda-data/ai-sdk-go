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

package otel

import (
	"context"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
)

// DroppedAttachmentsMetricName counts tool result attachments removed before
// the model saw them, or removed from the session later. Its "reason"
// attribute is "collection" (attachments turned off, non-vision model,
// damaged, over a provider, request or result limit, or already omitted by the
// tool), "limit" (older attachments evicted to fit newer ones in a request) or
// "compaction". It does not count attachments an MCP error result or
// unsupported type loses, a provider rejects, or a session store does not save.
const DroppedAttachmentsMetricName = "redpanda.tool_attachments.dropped"

const (
	droppedAtCollection = "collection"
	droppedByLimit      = "limit"
	droppedByCompaction = "compaction"
)

func newDroppedAttachmentsCounter(mp metric.MeterProvider) metric.Int64Counter {
	if mp == nil {
		mp = otel.GetMeterProvider()
	}

	counter, err := mp.Meter(DefaultTracerName).Int64Counter(DroppedAttachmentsMetricName,
		metric.WithDescription("Tool result attachments dropped by the agent."),
		metric.WithUnit("{attachment}"))
	if err != nil {
		otel.Handle(err)
	}

	return counter
}

func (t *TracingInterceptor) countDroppedAttachments(ctx context.Context, count int, reason string) {
	if count > 0 {
		t.droppedAttachments.Add(ctx, int64(count), metric.WithAttributes(attribute.String("reason", reason)))
	}
}
