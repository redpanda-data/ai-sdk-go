# Plot tool

## Existing PNG output (unchanged)

```go
registry.Register(plot.New())
```

`New()` and the exported `Tool`, `Input`, and `Output` types keep their existing
contract: `chart_type` plus `line_data`, `bar_data`, `scatter_data`, or
`histogram_data` produces base64 PNG bytes with `mime_type: image/png`.
This remains the default. No global mode or shared configuration changes it.

## Interactive chart data

`plot.NewChart()` is deprecated. Use [`chart.New()`](../chart/README.md), the
same validated chart-data tool without the PNG renderer's dependencies.
Register `plot.New()` or `chart.New()`, never both: both tools are named `plot`.

## Output flow

![The default plot tool still renders PNG; the opt-in constructor validates and returns chart data for the client to render.](../../../docs/diagrams/plot-output.png)

[Editable diagram](../../../docs/diagrams/plot-output.excalidraw).
Source: `New`/`Tool.Execute` in `tool.go`, and `chart.New` in
[`../chart`](../chart).
