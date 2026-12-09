---
name: figures
description: Make publication-quality figures in the lab style and display them in the chat. Use whenever a result is better shown as a plot.
---

# Figures

Display a figure by printing one line from `run_python`:

```python
import json
fig = {
    "data": [
        {"type": "scatter", "mode": "lines+markers", "name": "VF096", "x": xs, "y": ys},
    ],
    "layout": {
        "title": {"text": "Error rate across Task sessions"},
        "xaxis": {"title": {"text": "Session"}},
        "yaxis": {"title": {"text": "Error rate (%)"}, "ticksuffix": "%"},
    },
}
print("PLOTLY_FIGURE:" + json.dumps(fig, default=float))
```

Convert NumPy arrays with `.tolist()` and replace NaN by `None`. Several figures = several lines.

Lab style (the page applies the dashboard theme automatically):
- Short title stating the message; axis titles with units; percentages with `ticksuffix: "%"`.
- One color per mouse or per group, consistent across figures; the mean as a darker, thicker line; SEM as a shaded band or error bars.
- Group comparisons: box or violin plus individual points (one per mouse); never a bar alone.
- Keep under ~20 000 points per figure: aggregate or downsample otherwise.
- After displaying, describe in one or two sentences what the figure shows. Never describe a figure you did not display.

For small data already in hand (for example from query_database), call `show_figure` with the same JSON object instead.
