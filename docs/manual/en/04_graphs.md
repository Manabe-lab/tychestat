# 4. Graphs and layouts

[Contents](README.md) | Previous: [3. Analyses](03_analyses.md) | Next: [5. Saving, importing and exporting](05_files.md)

## Opening a graph

A new data table gets a graph of the same name under "Graphs" in the Navigator. The first time you open it, you choose the type of graph.

![Graph type](img/graph_type.png)

Choose a family with the tabs (Individual values, Box and violin, Mean/median & error) and click a thumbnail. "Plot" sets what the line and error bars show (mean with SD, mean with SEM, median with interquartile range and so on). The preview below is drawn from your data.

"Graph Type" changes the type later. To make another graph from the same data, use "New ▾" → "New Graph of Existing Data...".

## The graph sheet

![Graph](img/graph.png)

Double-click the graph to open the dialog for the place you clicked.

- Inside the graph: Format Graph
- On an axis: Format Axes
- At the title: titles and fonts

## Format Graph

![Format Graph](img/format_graph.png)

- **Color scheme**: the default is a colorblind-safe scheme (Okabe-Ito). "Color Scheme ▾" in the toolbar changes it too.
- **Data set**: with "Change ALL data sets" the settings apply to every data set; choose one to change only that data set. Choose one to change its color and symbol shape.
- **Appearance**: scatter dot plot, bar, box and whiskers, violin plot.
- **Symbols, Bars and boxes, Error bars, Lines**: size, thickness, fill, direction and so on.

## Format Axes

![Format Axes](img/format_axes.png)

- **Frame and Origin**: width and height of the whole graph (mm), thickness of axes and ticks, frame, grid lines, resolution of PNG files. Width and height are the size of the whole figure, including labels and legend.
- **X axis / Left Y axis**: range, tick interval, scale, angle of the labels and so on. Leave the angle of the X-axis labels blank to have them slanted only when names would overlap; enter 0 to keep them horizontal.
- **Titles & Fonts**: graph title, axis titles, font and font sizes.

## Showing significant differences: Pairwise Comparisons

When an analysis of the table includes multiple comparisons, "Pairwise Comparisons ✱" draws its results on the graph.

![Pairwise Comparisons](img/pairwise.png)

- "Show the comparisons of this analysis" chooses the analysis.
- Show P values as numbers or as asterisks.
- Show all P values, or only those below 0.05.

The lines stay linked to the analysis. When the data or the parameters change, the lines update.

## Layouts: several graphs on one page

"New ▾" → "New Layout..." asks for the paper (A4 / Letter, portrait / landscape) and the rows × columns. "Fill the placeholders with graphs, starting with" starts the layout with graphs already placed.

![New layout](img/layout_new.png)

![Layout](img/layout.png)

- "Format Layout" on the left sets the paper, the page title, the margin and the space between graphs, the rows × columns and the graph of each place.
- To put a graph in a place, choose it in the list, double-click the place on the page, or drag a graph from the Navigator.
- **Keep each graph's own size / Stretch graphs to fill their places**: the first keeps the size set on the graph sheet; the second scales each graph to its place.
- **Panel labels**: A, B, C … / a, b, c … / None.
- PDF / SVG / PNG at the top right export the page. Text and lines in the PDF and SVG stay editable in Illustrator and similar programs.

## Exporting a graph

On a graph sheet, press "Export ▾" and choose SVG, PDF or PNG. Text in the SVG and PDF is exported as editable text.

![Export](img/export_menu.png)
