# 5. Saving, importing and exporting

[Contents](README.md) | Previous: [4. Graphs and layouts](04_graphs.md)

## Saving and opening a project

- **Save**: saves the whole project (data tables, info sheets, the settings of the analyses, graphs and layouts) as one `.sbj` file. The file goes to your browser's downloads folder.
- **Open**: opens a `.sbj` file.
- **New**: starts a new project. Save the current project first.
- **Automatic saving**: the project you are working on is also kept in the browser, so you can continue the next time. This copy exists only in that browser. Use "Save" to keep important data in a file.

## Importing data

Use "Import file", or drop a file on the screen.

| Format | What is read |
|---|---|
| Excel (.xlsx) | Choose a sheet; it becomes a data table. |
| CSV, tab-separated text | Read as a data table. |
| Prism file (.pzfx) | The data tables (titles, row titles, subcolumns, excluded values) and info sheets. Analyses and graphs cannot be read: redo them in TycheStat. The binary .pzf format cannot be read; save the file as .pzfx in Prism first. |

You can also paste a copied range straight into a data table (Ctrl+V).

## Exporting

The items of "Export ▾" depend on the sheet that is open.

| Sheet | What can be exported |
|---|---|
| Graph | SVG, PDF, PNG |
| Layout | PDF, SVG, PNG |
| Data table | Long-format CSV (one value per line), ready for R or Python. |
| Results | Copy as tab-separated text |

## Exporting a notebook

"Notebook" writes a Jupyter notebook (`.ipynb`) that re-runs every analysis and graph of the project.

- The code calls scipy, statsmodels, pingouin and the other libraries directly. It runs without TycheStat.
- It shows exactly which function and which settings produced each result on the screen. Use it as supplementary material for a paper or as a record of the analysis.
- An analysis that uses R is included as an R script and needs R to run.

## Keys

| Key | Action |
|---|---|
| Ctrl+Z / Ctrl+Y | Undo / redo (data tables) |
| Ctrl+V | Paste |
| Ctrl+Shift+V | Paste with rows and columns swapped |
| F2 | Rename the sheet |
| Esc | Close a dialog |
