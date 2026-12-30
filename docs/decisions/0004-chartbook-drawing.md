# 0004 Chartbook drawing approach (Phase 1c spike)

Date: 2026-12-09. Status: accepted, subject to the owner's browser check in the Phase 1c pull request.

## Choice

Option 1 of ARCHITECTURE.md §5.4: Streamlit with a plain Plotly chart. The owner drags a box on the chart (Plotly's box select, which Streamlit returns as the box's time and price range). A small form under the chart turns the box into a zone (the box itself), a level (its middle price) or, since Phase 3.2, a time window (its dates), with the prices prefilled and editable before saving. Saved drawings are drawn back on the chart as ordinary Plotly traces.

## Why

- It needs no JavaScript build, no custom component and no new dependency beyond Streamlit and Plotly, which the stack already names (decision 0001). Options 2 and 3 each need a hand-built front-end component that Codex would write and nobody could easily maintain.
- Box selection gives both coordinates a zone needs, and the edit form gives exact prices, which a mouse drag never does. For saved analysis, typed exact prices matter more than freehand drawing.
- Drawings are stored as data (anchor type, times and prices in `tt.duckdb`), not as chart shapes, so the drawing layer can be replaced later without touching saved scenarios.

## Limits accepted

- Drawing is select-then-confirm, not freehand: no dragging an existing line to move it. To change a drawing before saving, clear the drawings and draw them again. Drawings filled in from a signal can be edited in a form.
- Trendlines and points are stored by the scenario record but not yet drawable in the page; they need two clicks or a form and come when a method needs them. Time windows were added in Phase 3.2: drag a box, choose "window", and adjust its dates.
- On a log price axis Streamlit reports the box's prices in price units, not log10 values (found in Codex's browser smoke test). The page uses them as they are; the owner's browser test confirms it, and the prefilled form shows the prices before saving.

## Revisit when

The owner finds select-then-confirm too slow in Phase 3 use. Then try option 2 (a small component returning Plotly `relayout` shape events) before option 3.

## Dependencies added

- **streamlit**: the dashboard (stack, decision 0001); also used by `tt dashboard`. Usage statistics are turned off on launch.
- **plotly**: chart figures (stack, decision 0001).
