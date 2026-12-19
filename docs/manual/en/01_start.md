# 1. Getting started: starting the app and the screen

[Contents](README.md) | Next: [2. Data tables](02_tables.md)

## Starting the app

- **Windows / macOS package**: start it from its icon. The screen opens in your browser.
- **From the source**: as below. `http://127.0.0.1:8770/` opens.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
./run.sh
```

The calculations run on your own computer. No data are sent anywhere.

## The first five minutes: open an example

The quickest start is an example from the Analysis Advisor.

1. Press "Advisor" in the toolbar.
2. Choose the card that matches your experiment (for example "One-way ANOVA").
3. Press "Open an example". A sample data table is created and the parameters of the analysis open.
4. Press "OK". The results sheet is created.

![Analysis Advisor](img/guide.png)

To start with your own data, choose "New ▾" → "New Data Table With Graph..." and pick the kind of table ([chapter 2](02_tables.md)).

## The parts of the screen

![The whole screen](img/result.png)

- **Toolbar** (top): the buttons that apply to the sheet you have open. The buttons on the right change with the kind of sheet (data table, results, graph).
- **Navigator** (left): the sheets of the project, in five sections: Data Tables, Info, Results, Graphs and Layouts. Click a name to open that sheet.
- **Family** (bottom left): the sheets linked to the current one (its data table, the analyses of that table, its graphs).
- **Bottom bar**: show or hide the Navigator, go to the previous or next sheet, go back to the sheet you viewed before, choose a sheet, zoom in and out.
- **Language** (top right): switches between English and Japanese.

## The five kinds of sheet

| Kind | Contents |
|---|---|
| Data table | The table you enter values in. A new table gets a graph of the same name. |
| Info | A record of the experiment (date, experimenter, protocol and so on) and free notes. |
| Results | The results of an analysis. They are recalculated when the data change. |
| Graph | A figure made from a data table or from results. |
| Layout | Several graphs arranged on one page. |

"Rename" (F2) changes the name of a sheet. "Delete" cannot be undone.

## Data and results stay linked

When you change a value in a data table, the results and graphs that use the table update by themselves. The same happens when you change the parameters of an analysis. The lines that show significant differences on a graph are redrawn from the new results.
