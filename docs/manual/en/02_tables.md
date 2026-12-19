# 2. Data tables: kinds and entering data

[Contents](README.md) | Previous: [1. Getting started](01_start.md) | Next: [3. Analyses](03_analyses.md)

## Creating a data table

Choose "New ▾" → "New Data Table With Graph..." and pick the kind of table in the list on the left. "Start with sample data to follow a tutorial" creates a table that already holds an example of that kind.

![New data table](img/new_table.png)

The kind of table follows from the design of the experiment. It also decides which analyses are available.

| Kind | For data like this | How to enter it |
|---|---|---|
| XY | A Y for each X (dose-response, time course, standard curve) | One row per X. One Y column per group, with replicates in side-by-side subcolumns. |
| Column | One grouping variable (control and treatments) | One column per group, replicates stacked down the column. For matched data, one row per subject. |
| Grouped | Two grouping variables (treatment × time) | Rows are the first factor, columns the second. Replicates go in subcolumns. |
| Contingency | Counts (positive / negative × group) | The count for each combination of row and column. |
| Survival | Time to an event | One row per subject. The time in X, and 1 (death / event) or 0 (censored) in the column of the subject's group; the other group columns stay empty. |
| Parts of whole | The breakdown of a whole | A value for each category. |
| Multiple variables | One row per subject, one column per variable | For regression, correlation matrices, PCA and so on. |
| Nested | Several measurements from each subject (several cells from each animal) | Columns are groups, subcolumns are subjects. The measurements of a subject are stacked down its subcolumn. |

In an XY table, X can be numbers with error values, dates or elapsed times. In XY and Grouped tables, Y can also be entered as already calculated values such as mean, SD and N.

## Entering values

![Data table](img/table.png)

- Select a cell and type. Column titles go in the column headings.
- A range copied from Excel or another program is pasted with Ctrl+V. Ctrl+Shift+V pastes it with rows and columns swapped.
- Ctrl+Z undoes, Ctrl+Y redoes.
- "Table Format" changes the kind of table, the number of subcolumns, whether row titles are shown, and so on.

## Excluding values

Select a cell and press "Exclude". The value is left out of analyses and graphs. It is not deleted: it is shown in blue italics with an asterisk. Press "Exclude" again to bring it back.

## Importing from a file

"Import file" reads Excel (.xlsx), CSV, tab-separated text and Prism files (.pzfx). You can also drop a file on the screen. See [chapter 5](05_files.md).

## Calculated tables

These items under "Transform, Normalize..." in "Analyze" create a new data table that stays linked to the original one.

- Transform (logarithms and others), Transform Concentrations (X)
- Normalize
- Prune rows
- Remove baseline and column math
- Transpose X and Y
- Fraction of total

The new table can be graphed and analyzed like any other data table. When the original table changes, the calculated table updates.

## Info sheets

"New ▾" → "New Info..." creates a sheet for the experiment date, experiment ID, notebook ID, project, experimenter and protocol, with free notes. You can add rows for your own items (constants).
