<p align="center">
  <img src="docs/branding/tychestat-github-900.png" alt="TycheStat" width="560">
</p>

# TycheStat

[English](README.md) | 日本語

実験データの表を入力し、統計解析と論文用のグラフを作るデスクトップアプリです。
Python だけで動き、Windows / macOS / Linux で同じコードを使います(計算エンジンをローカルで起動し、画面はブラウザ)。

使い方は[マニュアル](docs/manual/README.md)にあります([English](docs/manual/en/README.md))。アプリの「マニュアル」ボタンからも開けます。

プロジェクトの解析とグラフは、Jupyter ノートブックとして書き出せます。コードは統計ライブラリ(scipy、statsmodels、pingouin など)を直接呼ぶので、TycheStat がなくても結果を再実行して確かめられます。

## ダウンロード

Windows 版と macOS 版(Apple silicon)は[リリースのページ](https://github.com/Manabe-lab/tychestat/releases/latest)にあります。Python を同梱しているので、ほかに入れるものはありません。0.1.0 の配布版はこのソースより古く、入っていない解析はリリースのページに書いてあります。

## 起動

```bash
# 初回のみ
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt      # Windows は .venv\Scripts\python.exe

./run.sh            # Windows は run.bat。http://127.0.0.1:8770/ が開きます
```

`--port 8771` でポート変更、`--no-browser` でブラウザを開かずに起動します。

## Windows 版(インストーラ)

`dist/TycheStat-<版>-setup.exe` を実行すると、管理者権限なしで `%LOCALAPPDATA%\Programs\TycheStat` に入り、デスクトップとスタートメニューにアイコンができます。
Python は同梱しているので、別に入れる必要はありません。アイコンから起動するとブラウザで開き、最小化された黒いウィンドウを閉じると終了します(もう一度アイコンを押すと、起動中ならブラウザだけ開きます)。
署名していないため、初回は Windows の SmartScreen が警告を出します(「詳細情報」→「実行」)。R を使う機能は、R を通常どおり入れて `tools\install_r_packages.R` を実行すると使えます(`C:\Program Files\R` の R を自動で探します)。

作り方(Linux で作れます): `tools/windows/build_windows.sh`。Windows 用の公式「埋め込み用 Python」と、手元で試験した版の Windows 用ライブラリをダウンロードして、NSIS でインストーラにします。

## 画面の構成

右上のボタンで日本語と英語を切り替えられます。

- **ナビゲータ**(左): データ表 / 情報 / 結果 / グラフ / レイアウトの 5 区分。下の「ファミリー」に、いまのシートとつながったシートが出ます。
- **データ表**: 「新しいデータ表とグラフ」で種類(8 種: XY / Column / Grouped / Contingency / Survival / Parts of whole / Multiple variables / Nested)を選びます。XY では X を誤差つきの数値・日付・経過時間で、XY と Grouped では Y を平均・SD・N などの計算済みの値で入力することもできます。サンプルデータも選べます。表を作ると、同じ名前のグラフが自動で付きます。
  値のセルを選んで「除外」を押すと、その値は解析とグラフから外れます(青い斜体と * で表示)。
  Ctrl+Z / Ctrl+Y で元に戻す / やり直す、Ctrl+Shift+V で行と列を入れ替えて貼り付けができます。
- **解析**: 「解析 (Analyze)」→ 解析とデータセットを選ぶ → タブつきの「パラメータ」ダイアログ → 結果シート。
  結果シートの左上のボタンでパラメータを変更できます。データを直すと結果とグラフは自動で更新されます。
- **グラフ**: 初めて開くときに種類を選びます。グラフをダブルクリックすると「グラフの書式」、軸をダブルクリックすると「軸の書式」が開きます。
  「対比較の線」で、解析結果の有意差を線と記号で描きます。SVG / PDF / PNG で書き出せます(SVG と PDF の文字は編集可能)。
- **レイアウト**: 複数のグラフを 1 ページ(A4 / Letter、縦 / 横)に行 × 列で並べ、パネル記号(A, B, C …)を付けて PDF / SVG / PNG で書き出せます。グラフは自分の大きさのまま置くか、枠いっぱいに広げるかを選べます。ページ上の枠をダブルクリックするか、ナビゲータのグラフをドラッグして置きます。PDF と SVG の文字と線は編集できるままです。
- **計算した表**: 変換・X の変換・正規化・行の間引き・ベースライン除去・入れ替えは、元の表に連動する新しいデータ表になります(グラフにも解析にも使え、元の表を変えると更新)。
- **Prism のファイル (.pzfx)**: XY・Column・Grouped・Contingency・Survival・Parts of whole・Multiple variables・Nested のデータ表(タイトル、行のタイトル、副列、除外した値)と情報シートを読み込めます。Prism の解析とグラフ、三元配置の表、平均±SD で入力した表は読めません。バイナリ形式の .pzf は、Prism で .pzfx として保存し直してください。
- **統計解析の文章**: 結果シートのボタンで、論文の「統計解析」の段落の下書き(使った検定、関数とバージョン、文献)を日本語または英語で作ります。結果に出ている内容だけから作り、計算はしません。
- **そのほか**: Excel / CSV の読み込み(ドロップも可)、プロジェクトの保存(`.sbj`)、ブラウザへの自動保存、ノートブック出力、縦持ち CSV の書き出し。

## 解析

| 表の種類 | 解析 |
|---|---|
| Column | t 検定(対応なし / Welch / 対応あり / 比の対応あり)、Mann-Whitney、Kolmogorov-Smirnov、Wilcoxon、一元配置 ANOVA、Brown-Forsythe と Welch の ANOVA、Kruskal-Wallis、反復測定の一元配置 ANOVA、Friedman、多重比較、記述統計、正規性の検定 |
| XY | 非線形回帰(4 パラメータ用量反応 2 種、Michaelis-Menten、指数減衰、指数会合、パラメータ固定)、線形回帰 |
| Column(続き) | 1 標本の t 検定と Wilcoxon 検定、度数分布、ROC 曲線、Bland-Altman、外れ値(Grubbs)、P 値の束の解析(FDR / Holm-Šídák など)、相関 |
| XY(続き) | スプライン / LOWESS、平滑化・微分・積分、曲線下面積、Deming 回帰、標準曲線からの内挿、行の平均、相関 |
| Grouped | 二元配置 ANOVA、反復測定の二元配置 ANOVA(3 種の対応づけ)、単純主効果の多重比較、三元配置 ANOVA(2×2×k)、行の平均、行ごとの t 検定(Multiple t tests。割合には logit 変換)、Beta 回帰(割合の比較) |
| Contingency | χ² 検定(Yates の補正)、Fisher の正確検定、傾向の χ² 検定、相対危険度・オッズ比・割合の差と NNT・感度と特異度、合計に対する割合 |
| Survival | Kaplan-Meier(log-log の信頼区間)、log-rank 検定、Gehan-Breslow-Wilcoxon 検定、生存期間の中央値、ハザード比(Cox) |
| Parts of whole | 合計に対する割合(信頼区間)、観測分布と期待分布の比較(二項検定 / χ² 適合度検定)、円グラフ |
| Multiple variables | 相関行列、重回帰、多重ロジスティック回帰、記述統計、外れ値 |
| Nested | 入れ子の t 検定、入れ子の一元配置 ANOVA(混合効果モデル、REML) |
| 平均・SD・N で入力した表 | 対応のない t 検定(Welch を含む)、一元配置 ANOVA と多重比較、行ごとの t 検定 |
| Column(追加) | 同等性の検定 (TOST)、推定プロット(平均の差とブートストラップ信頼区間)、級内相関係数 (ICC)、Fleiss の κ。t 検定と Pearson 相関には Bayes 因子を添えられます |
| XY(追加) | 非線形回帰の 2 つのモデルの比較(AIC / BIC、入れ子のモデルの F 検定)、ロバスト回帰 |
| Grouped(追加) | 行ごとの t 検定のボルケーノプロット |
| Contingency(追加) | Cohen の κ(重みつきを含む) |
| Survival(追加) | 競合リスクの累積発生率 |
| Multiple variables(追加) | ロバスト回帰、負の二項回帰、順序ロジスティック回帰、偏相関、メタ解析(フォレストプロット)、級内相関係数、Fleiss の κ |
| Nested(追加) | SuperPlot(生物学的な反復ごとに色分けしたグラフ) |
| データ表なし | サンプルサイズと検出力(t 検定、一元配置 ANOVA、2 つの割合、相関)。ツールバーの「検出力」から |

## 統計の方針

- 計算は scipy / statsmodels / pingouin / scikit-posthocs / lmfit / scikit-learn / scikit-survival の関数で行い、自作の計算式は使いません。結果の画面に、使った関数とバージョン、手法の原著を表示します。
- 正確な P 値を使う範囲など、ライブラリの既定と違う設定を使う所には、ライブラリの既定に合わせる選択肢があります。
- **R(任意)**: R と `emmeans` / `lme4` / `lmerTest` が入っていると、反復測定・二元配置のあとの Tukey / Dunnett、分散分析のモデルの誤差を使う多重比較、欠損がある反復測定の混合効果モデル、分散の F 検定が使えます。R がなくても、ほかはすべて動きます。

- **Bayes の混合効果モデル(任意)**: `.venv/bin/python -m pip install -r backend/requirements-bayes.txt`(Bambi・PyMC・nutpie・ArviZ)を入れると、入れ子の表と列の表で使えます。入れなくても、ほかはすべて動きます。

## R(任意)

1. R を入れる(https://cran.r-project.org/)か、アプリのフォルダに `R/` として置く(同梱。Windows は R をこのフォルダに入れる、または R-Portable を `R-Portable/` として置く)。
2. パッケージを入れる: `Rscript tools/install_r_packages.R`(同梱の場合は `R/bin/Rscript tools/install_r_packages.R`)。
3. アプリを再起動する。使える機能は解析の設定画面に出ます。

使う R は、`TYCHESTAT_RSCRIPT` → アプリのフォルダの `R/bin/Rscript` → PATH の `Rscript` の順に探します。
- **ノートブック出力**: 解析を、一般のライブラリ(scipy、statsmodels、pingouin、scikit-posthocs、lmfit)を直接呼ぶコードで書き出します。TycheStat がなくても実行できます(R を使う解析は R スクリプトとして入り、R が必要です)。
- `backend/tests/test_against_r.py` で全解析を R の結果と照合しています。

## 未対応(今後)

ROUT 法の外れ値検出・傾向の log-rank 検定・一部の信頼区間(Baptista-Pike、Wilson/Brown など)のように Python のライブラリにないもの、表の範囲選択、グラフ上での文字の直接編集。Windows 版と macOS 版は Linux 上で作っており、実機での確認はまだ十分ではありません。

## 開発

```bash
.venv/bin/python -m pip install -r backend/requirements-dev.txt
cd backend && ../.venv/bin/python -m pytest -q
```

## 名前の由来

TycheStat の名前は、ギリシャ神話の偶然と幸運の女神テュケー(Tyche)にちなみます。ローマ神話ではフォルトゥナ(Fortuna)にあたります。テュケーは、守護する都市を表す城壁冠と、豊かさを表す豊穣の角を持つ姿で描かれます。フォルトゥナは、運の浮き沈みを表す運命の輪を回します。

## ライセンス

TycheStat は GNU General Public License v3.0 以降(GPL-3.0-or-later)で公開しています。全文は [LICENSE](LICENSE) にあります。
依存ライブラリのうち pingouin と scikit-survival が GPL-3.0 のため、このライセンスにしています。無保証です。

名前について: 表示名は TycheStat です(Tyche は運命と偶然の女神)。Python パッケージ名とフォルダ名は開発開始時の `statbench` のままです。

構成: `backend/statbench/`(`tables.py` 表→縦持ち、`column.py` / `repeated.py` / `grouped.py` / `xy.py` 解析、`mc.py` 多重比較の補正、`plots.py` 作図、`lang.py` 言語、`notebook.py` ノートブック、`server.py` API、`static/` 画面: `app.js` 骨組み、`table.js`、`analyze.js`、`graph.js`、`core.js`、`i18n.js`)。
サーバは状態を持ちません。プロジェクトはブラウザが持ち、表を毎回送ります。
