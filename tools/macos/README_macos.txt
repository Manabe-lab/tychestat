TycheStat for macOS (Apple silicon: M1 or later)
================================================

[日本語]
1. zip を展開し、TycheStat.app を「アプリケーション」フォルダへ移します。
2. 初回だけ、「ターミナル」で次の 1 行を実行します(Apple の署名がないアプリのため)。
       xattr -dr com.apple.quarantine /Applications/TycheStat.app
   これをしないと「開けません」「壊れています」と表示されます。
3. TycheStat.app をダブルクリックすると、ブラウザで TycheStat が開きます。
   ブラウザで TycheStat のタブを閉じると、5 分後に自動で終了します。
   もう一度アイコンを押すと、起動中ならブラウザだけが開きます。

- 作業中の内容はブラウザに自動保存されます。「保存」で .sbj ファイルにもできます。
- うまく起動しないときは ~/Library/Logs/TycheStat.log を見てください。
- R を使う機能は、R(https://cran.r-project.org/)を入れたうえで、ターミナルで
       Rscript /Applications/TycheStat.app/Contents/Resources/tools/install_r_packages.R
  を実行すると使えます。

[English]
1. Unzip and move TycheStat.app to the Applications folder.
2. Once, run this line in Terminal (the app is not signed by Apple):
       xattr -dr com.apple.quarantine /Applications/TycheStat.app
   Without it macOS says the app "cannot be opened" or "is damaged".
3. Double-click TycheStat.app: TycheStat opens in your browser. It stops by itself
   5 minutes after you close the TycheStat tab. Starting it again while it runs
   just opens the browser.

- Your work is saved automatically in the browser; "Save" also writes a .sbj file.
- If it does not start, see ~/Library/Logs/TycheStat.log.
- For the R-based features install R (https://cran.r-project.org/) and run
       Rscript /Applications/TycheStat.app/Contents/Resources/tools/install_r_packages.R
