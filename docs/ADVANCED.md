# 詳細ドキュメント（上級者向け）

このページでは、内部仕様・ベンチマーク・設定ファイル・OS ごとの細かい注意点をまとめています。

## アーキテクチャと動作要件

- **辞書エンジン**: Mozc OSS 辞書＋SudachiDict 語彙のラティス探索（Viterbi / N-best、平均 約 0.13 ms）。
- **オンデバイス AI 変換（`zenz` / `sweet-zenz`）**: Rust ネイティブの GPT-2 推論。INT8（Q8）量子化行列積、AVX2+FMA / SSE4.1 / SSE2 / NEON カーネル、プレフィックス KV キャッシュ、読みガード付きニューラル生成ハイブリッドを採用し、ライブ変換中はバックグラウンドで動作します。
- **GGUF 互換**: F32/F16/BF16、Q8_0、Q4/Q5 系、Q4_K/Q5_K/Q6_K、IQ4_XS を読み込めます。GPT-2 の FFN 幅は `gpt2.feed_forward_length` に従うため、Wanda などで 2560 に枝刈りしたモデルも扱えます。IQ4_XS と Q8_0 は F32 展開や `.q8` キャッシュを介さずネイティブの量子化ブロックのまま推論でき、その他の量子化形式は読み込み後に既存の INT8（Q8）推論形式へ変換されます。
- **推奨 CPU**: 64bit CPU（`x86_64` / `aarch64`）全般で動作しますが、ライブ変換を低遅延で使うには 4 コア以上・**AVX2 + FMA**（Intel Haswell / AMD Excavator 以降）または **ARM64 NEON** 対応 CPU を推奨します。x86_64 の GPT-2 Q8 行列積では、CPU に応じて SSE2、SSSE3、SSE4.1、AVX、AVX2 + FMA、AVX-VNNI、AVX-512BW、AVX-512 VNNI を自動選択します。AVX-512 対応 CPU でも、処理する行が少ない場合は 256 ビットの命令を使います。GGUF の Q8_0・IQ4_XS のネイティブ推論は、AVX2 がないと SIMD を使いません。環境変数 `SWEET_ZENZ_SIMD`（`generic`・`sse2`・`ssse3`・`sse41`（`sse`）・`avx`・`avx2`・`avx512bw`・`avxvnni`・`avx512`）で、使う命令セットを CPU の上限より下げて試せます。
- **メモリ・ストレージ目安**: 辞書のみ空き約 100 MB、`xsmall` はメモリ約 250 MB / ストレージ約 200 MB、`sweet-zenz-v1.2-small` はメモリ空き 512 MB 以上 / ストレージ約 500 MB。

### 変換精度・速度ベンチマーク

Windows（`x86_64` AVX2+FMA 環境）での Q8 量子化 `zenz` 実測値:

| 構成 | `eval/everyday.tsv`（206 件） | 平均変換時間 | 最大変換時間 |
|---|---|---|---|
| ラティスのみ | 99.0% | 約 0.13 ms | 約 3.0 ms |
| **+ zenz v3.1 xsmall（既定）** | **97.6%** | **約 4.6 ms** | **約 19.2 ms** |
| **+ sweet-zenz v1.2 small** | **99.0%** | **約 14.2 ms** | **約 81.5 ms** |

Mozc `evaluation.tsv`（397 件）では、ラティスのみ **76.8%** に対し `zenz` 併用で **89.7%**（参考: Mozc OSS **74.6%**）を達成しています。[AJIMEE-Bench](https://github.com/azooKey/AJIMEE-Bench) の評価も `sweet-cli data/system.dict eval-ajimee <evaluation_items.json>`（`SWEET_ZENZ` 指定可）で実行できます。

#### Capitata IME Benchmark System

[公開キット](https://github.com/Capitata-dev/ime-benchmark-system) の c3 を使い、通常入力とライブ変換を別々に測定できます。Python 3.10 以上と、信頼できるキットのチェックアウトが必要です。次は Windows での実行例です。

```powershell
git clone https://github.com/Capitata-dev/ime-benchmark-system target/capitata
git -C target/capitata checkout 9ef7f83271df1d1d0534a4d4b2d320ba6efe5d54
cargo build --locked --release -p sweet-engine --example replay_keys
python scripts/eval-capitata.py target/capitata target/release/examples/replay_keys.exe data/system.dict
python scripts/eval-capitata.py target/capitata target/release/examples/replay_keys.exe data/system.dict --groups ja --live
```

各行で新しいセッションを作り、前文とキー列だけを渡します。学習、予測候補、ニューラル変換を無効にし、通常は Space と Enter、ライブ変換は Enter で確定します。英語も同一の入力モードで測ります。環境変数 `SWEET_CONTEXT_STATS` を設定するとローカル統計表を読み込みます。

`ja`、`mix`（空白あり）、`mixrun`（空白なし）、`en` ごとに公開キットの採点処理と既存の判定を使います。`exact_pct` はサイト基準の一致率、`fair_bounds_pct` は未判定の全件を不正解または正解とした下限・上限です。AJIMEE の独自基準は `sets.ajimee.acc1`（正解数）と `mincer` にも出力します。

この測定は開発用です。Windows のキー配送、入力欄からの前文取得、非同期処理の待ち時間は再現しません。[公開順位](https://capitata-dev.github.io/ime-benchmark-system/)との正式な比較にはキットの ImeBench を使い、未判定の出力の審査も受けてください。

## プラットフォーム別の補足

### Windows
- **ホットスワップ更新**: 起動中のアプリごとに 1 回まで、アプリを再起動せずに新しいコアへ切り替えられます（それ以降の更新はアプリ再起動で反映）。
- **インストーラーのプレビュー**: `SweetIME-Setup.exe --preview` でシステムを変更せずに画面を確認できます。
- **無人インストール（winget など）**: `SweetIME-Setup.exe --silent` は画面を出さずに、`--passive` は進行状況だけを表示してインストールします。`--log <path>` でログを追記し（管理者権限へ再起動した後は、そのプロセスはこのパスへ書きません）、`--no-keyboard`・`--no-shortcut` で手順を省き、`--model` で AI 変換モデルもダウンロードします。インストール済みの場合は、`--update` と同じく今の選択を引き継ぎます。アンインストールは `"C:\Program Files\SweetIME\uninstall.exe" --uninstall --silent` です（`--remove-data` で学習データと設定も削除）。終了コードは成功で `0`、失敗で `1`、キャンセルや管理者権限の確認を拒否したときは `1223` です。管理者権限がない場合は自分で権限を求め、その実行が終わるまで待ってから同じ終了コードを返します。

### Linux

- **IBus**: 候補ウィンドウの見た目は IBus またはデスクトップ環境が管理します。
- **IBus のコンポーネントの場所**: 標準インストールでは通常 `/usr/share/ibus/component` に `sweetime.xml` を置きます。配置先を指定するには `sudo ./install.sh --ibus-component-dir /path/to/ibus/component` を使います。`--prefix` で標準以外のインストール先を指定した場合、XML の既定の配置先はその配下の `share/ibus/component` です。IBus の検索先に合わせて `--ibus-component-dir` を指定するか、セッションの `IBUS_COMPONENT_PATH` に標準の検索先と追加のディレクトリをコロン区切りで設定してください。アンインストール時はインストール時のオプションに `--uninstall` を加えます。

- **`.deb` / `.rpm` パッケージ・APT / DNF リポジトリ**: `/usr` 配下（fcitx5 アドオンは Ubuntu 24.04+ / Debian 13+ で `/usr/lib/<multiarch>/fcitx5`、Fedora 41+ など 64bit RPM 系で `/usr/lib64/fcitx5`、IBus エンジンは `/usr/libexec/ibus-engine-sweetime`）に配置されます。安定版リリースは GPG 署名付きの APT / DNF リポジトリ（`https://frost-1256.github.io/sweet-ime/`、公開鍵 `sweet-ime.gpg` / `sweet-ime.asc`）でも配信され、`apt upgrade` / `dnf upgrade` で更新できます。アプリ側の自動更新はパッケージマネージャー管理のファイルを上書きしないよう通知のみ行います。
- **インストーラーのオプション（`.tar.gz`）**: `install.sh` は `--prefix <dir>`、`--addon-dir <dir>`（fcitx5）、`--ibus-component-dir <dir>`、`--uninstall` に対応しています。
- **自動更新（`.tar.gz`）**: fcitx5 または Sweet IME の IBus エンジンの起動時に 1 日 1 回まで新しいリリースを確認し、デスクトップ通知（`notify-send`）で知らせます。通知または設定アプリの **更新する** を選ぶと、アーカイブの署名付き SHA-256 を検証し、`pkexec`（polkit）経由で `install.sh` を実行して同じ場所にインストールします。実行中の fcitx5 は自動で再起動します。IBus は再ログインすると更新が反映されます。
- **Nix Flake / NixOS**: Flake と Cachix の設定は [README](../README.md#インストール) を参照してください。NixOS 以外で Nix を使う場合は `cachix use sweet-ime && nix build github:frost-1256/sweet-ime` で `./result` にビルドできます。Nix ビルドはリリース通知のみ行い自動更新はしません。

### Linux (fcitx5)

- **GNOME（Wayland）**: GNOME には `wlr-layer-shell` がないため、候補ウィンドウは Sweet IME 独自のものではなく [Input Method Panel (KIMPanel)](https://extensions.gnome.org/extension/261/kimpanel/) GNOME Shell 拡張機能または fcitx5 の classicui で表示されます。そのため Sweet IME の候補ウィンドウテーマは適用されません。
- **Ubuntu（Snap 版 Firefox）**: 既定の Snap 版 Firefox では、どの fcitx5 IME でも変換中文字列や確定文字が出ない・候補がウィンドウ左上に寄る問題が起きることがあります。[Mozilla の APT リポジトリ](https://support.mozilla.org/kb/install-firefox-linux) から `.deb` 版を導入してください。
- **Niri での最初の 1 文字の診断**: Niri で入力欄にフォーカスした直後、最初の文字が直接入力になる場合は、`fcitx5 -r --verbose default=4,sweetime=5` で起動してログを確認できます。`First letter after input-context activation` のログには入力モード・修飾キーの状態・Sweet IME がキーを処理したかが出ます（入力した文字自体は含まれません）。

### Android
- **Simeji クラウド変換**: 任意機能（既定オフ、パスワード欄・シークレット欄では無効。[Simeji プライバシーポリシー](https://simeji.me/privacy/)）。
- **カスタムフォント**: 端末内の TTF / OTF フォントを指定できます。
- **フリック配列**: [フリック配列ガイド](../assets/android/flick-guide.png)を参照してください。
- **かな12キー**: 小゛゜の左フリックで濁点、右で半濁点、下で同じかなの小文字に切り替えます（つ・づ → っ、う・ゔ → ぅ）。タップで順に切り替えることもできます。や行の左右フリックは「キーボード」設定で「」・（）・『』から選べます。
- **QWERTY の上フリック**: 「数字の段」がオフのとき、q〜p を上にはじくと数字を入力できます。「キーの記号」をオンにすると、キーに表示された記号も上フリックで入力できます。

## 外部辞書

ユーザー辞書とは別に、単語リストを「外部辞書」として追加できます。設定の「辞書」ページで、ユーザー辞書と同じ形式のファイル（タブ区切りの `読み・単語・品詞`。Mozc、Google 日本語入力、Microsoft IME から書き出したファイルを含む）を選んで追加すると、Sweet IME 用の辞書ファイル（`.dict`）に変換して `dictionaries` フォルダに保存します。辞書ごとにオン・オフや削除ができます。

- 外部辞書は、システム辞書と同じくメモリに割り当てて（mmap）使い、最初に変換するときに読み込みます。フォルダや設定を変えると、次の変換から反映します。
- 外部辞書の単語は、ユーザー辞書の単語より後ろに並びます。システム辞書にもある単語は、システム辞書の重みを使います。
- 品詞を「サジェストのみ」にした単語は、予測変換にだけ出ます。
- 品詞を「短縮よみ」にした単語（あり → ありがとうございます。）は、その読みだけを入力して Space で変換したときに最初の候補になります。ライブ変換や、ほかの読みが続く変換（ありだと思います）には使いません。文の途中でも、その文節の候補一覧には出ます。
- プライベートモードの間は、ユーザー辞書と同じく外部辞書も使いません。
- コマンドラインでは `sweet-dictc --external <単語リスト> <出力.dict>` で作れます。できたファイルを `dictionaries` フォルダに置くと使われます。
- Windows では、辞書を使っているアプリがファイルを開いたままにします。設定で削除できないときはオフにして、アプリを再起動してから削除してください。

## sweet-server（karukan-server 互換の HTTP サーバー）

IME 以外のプログラム（SKK クライアントなど）から Sweet IME の変換を使うためのサーバーです。[karukan](https://github.com/togatoga/karukan) の karukan-server と同じ API を話すので、karukan-server のクライアントはそのまま使えます。[goda-skk.vim](https://github.com/Shougo/goda-skk.vim) からの使い方（設定、インストール用のスクリプト、候補の並べ替え）は、goda-skk.vim のヘルプ `:help goda-skk-sweet`（[doc/goda_skk.txt](https://github.com/Shougo/goda-skk.vim/blob/main/doc/goda_skk.txt)）を見てください。学習はせず、受け取った読みや文章はログに残しません。

### ログイン時に起動

Windows・Linux・macOS の配布物には `sweet-server` が同梱されています。設定アプリの **情報 → HTTP サーバーを使う** をオンにすると、次回のログインから `127.0.0.1:3000` で起動します。既定はオフで、オフに戻した場合も次回のログインから反映されます。Linux では XDG 自動起動に対応したデスクトップセッションが必要です。Nix を使う場合は Sweet IME をシステムまたはユーザープロファイルに入れると、パッケージを更新しても自動起動の登録を使い続けられます。

- スイッチがオンのとき、設定画面に `127.0.0.1:3000` で動いているかどうかを表示します。karukan-server など別のプログラムがポートを使っているときは、そのことを表示します。
- 起動時のメッセージ（ポートが使用中など）は、Windows では `%LOCALAPPDATA%\SweetIME\sweet-server.log`、macOS では `~/Library/Application Support/SweetIME/sweet-server.log` に残ります。Linux ではデスクトップセッションのログに出ます。
- Linux の `install.sh --uninstall` は、そのインストール先のサーバーを起動する自動起動の登録も削除します。macOS でアプリを削除するときは、先にスイッチをオフにするか、`~/Library/LaunchAgents/io.github.sweetime.server.plist` を削除してください。

### ビルドと手動起動
```sh
cargo build --release --locked -p sweet-server
target/release/sweet-server [<system.dict>] [--listen 127.0.0.1:3000] [--zenz <.swz>]
```
- **辞書**: 省略すると、`SWEET_IME_DICT`、ユーザーのデータディレクトリ、実行ファイルと同じ場所またはパッケージに同梱された辞書、`XDG_DATA_DIRS` の下の `sweet-ime/system.dict` の順に探します。自分で作る場合は、Mozc OSS 辞書と SudachiDict の両方が必要です（SudachiDict がないと `cost_adjustments.tsv` の語が見つからず失敗します）。版は CI の `MOZC_REF` と `scripts/package-linux.sh` に合わせてください。
  ```sh
  cargo build --release --locked -p sweet-dictc
  target/release/sweet-dictc third_party/mozc-data/src/data/dictionary_oss data/system.dict third_party/sudachidict
  ```
- **待ち受け**: 既定は `127.0.0.1:3000`（karukan-server と同じ）です。`--listen` で変えられます。ループバック以外を指定すると、起動時に警告を出します。
- **zenz モデル（任意）**: `--zenz`、環境変数 `SWEET_ZENZ`、インストール済みのもの（`scripts/get-zenz.sh` で入る `~/.local/share/sweet-ime/zenz.swz` など）の順に探し、見つからなければモデルなしで変換します。
- **文脈統計表（任意）** は IME と同じデータディレクトリの `system.ctx`（Linux では通常 `~/.local/share/sweet-ime/system.ctx`）を読み込みます。環境変数 `SWEET_CONTEXT_STATS` に別のファイルのパスを指定できます。空文字を指定した場合や読み込めない場合は、統計表なしで変換します。起動ログの `context stats` に読み込んだパスまたは `none` が表示されます。

systemd のユーザーユニットにする例:
```ini
# ~/.config/systemd/user/sweet-server.service
[Unit]
Description=sweet-server (Sweet IME over HTTP)

[Service]
ExecStart=%h/src/sweet-ime/target/release/sweet-server
Restart=on-failure

[Install]
WantedBy=default.target
```
```sh
systemctl --user daemon-reload
systemctl --user enable --now sweet-server
```

### API
```sh
curl -s -X POST -d '{"hiragana":"かんじ","num_candidates":5}' http://127.0.0.1:3000/api/kanji/convert
# {"candidates":["感じ","漢字","幹事","かんじ","監事"]}
```
- `POST /api/kanji/convert`: `hiragana`（読み、256 文字まで）、`context`（前の文、任意。末尾 256 文字を使います）、`num_candidates`（既定 1、1〜20。karukan-server と同じ）。候補は `sweet-cli eval` と同じく、モデルで並べ替えた最良のものの後に、ラティスの N-best を重複なく続けたものです。karukan-server の `model`・`beam_search_type` は受け取って無視します。
  変換中にモデルが対数確率を計算した候補は `candidate_tokens` に含まれます。各要素の `index` は `candidates` 内の 0 始まりの位置、`text` は候補の文字列、`score` は zenz の対数確率（終端トークンを含む）です。候補順には辞書コストなども反映されるため、スコアの降順になるとは限りません。スコアがない場合、`candidate_tokens` は省略されます。

  ```json
  {
    "candidates": ["漢字", "感じ", "幹事"],
    "candidate_tokens": [
      {"index": 0, "text": "漢字", "score": -0.7},
      {"index": 1, "text": "感じ", "score": -2.1}
    ]
  }
  ```
- `GET /api/health`: `{"status":"ok","server":"sweet-server"}`（`server` は karukan-server にない項目です）

### 制限
汎用の HTTP サーバーではありません。ブラウザからの DNS リバインディングや CSRF を避けるため、次の要求は拒否します。
- `Origin` ヘッダーの付いた要求（403）
- `Host` のない要求、またはループバックで待ち受けているときに `Host` が `localhost` やループバック IP アドレスを指さない要求（403）
- `Content-Length` のない POST（411）、`Transfer-Encoding` の付いた要求（501）、本文が 64 KiB を超える要求（413）、ヘッダーが 8 KiB を超える要求（431）

リクエストのヘッダーと本文は、受信待ちを開始してから合計 10 秒までに読み取ります。変換を処理する同時接続は 16 本までです。超過した接続には同時に最大 16 本まで 503 を返し、それを超える分は接続を閉じます。

## 設定ファイル一覧・`config.toml` リファレンス

ユーザー設定は単一の `config.toml` に統合されています。旧バージョンの `.txt` 設定ファイル（`config.txt`、`keymap.txt`、`apps.txt`、`candidate-font.txt`、`user_theme.txt`、`user_themes.txt`、`dictionaries.txt`、`alpha-feedback-consent.txt`、`settings-app.txt`、`update.txt`）が存在する場合は初回読み込み・保存時に自動で `config.toml` へ移行され、元のファイルは `legacy/` サブフォルダに退避されます。設定アプリや IME から設定を保存すると `config.toml` が再整形されるため、手動で追記した `#` コメントは保存時に取り除かれます（未知のキーやセクションは保持されます）。

| ファイル | Windows (`%APPDATA%\SweetIME\`) | Linux (`$XDG_CONFIG_HOME/sweet-ime/`) | macOS (`~/Library/Application Support/SweetIME/`) |
|---|---|---|---|
| `config.toml` | 全設定（`[options]`・`[keymap]`・`[apps]`・`[candidate]`・`[user_theme]`・`[[user_themes]]`・`[dictionaries]`・`[feedback]`・`[settings_app]`・`[update]`） | 同じ（`[apps]`・`[candidate]` を除く） | 同じ（`[apps]`・`[candidate]`・ユーザーテーマを除く） |
| `romaji.tsv` | ローマ字テーブル（Mozc 形式） | ローマ字テーブル | ローマ字テーブル |
| `history.tsv` | 学習履歴 | 学習履歴 | 学習履歴 |
| `user_dict.tsv` | ユーザー辞書（Mozc / MS IME 形式インポート対応） | ユーザー辞書 | ユーザー辞書 |
| `reports.tsv` | 誤変換レポート | 誤変換レポート | 誤変換レポート |
| `legacy/` | 旧 `.txt` 設定ファイルの自動退避先 | 同じ | 同じ |
| `mode-icon-on.png`・`mode-icon-off.png` | タスクバーの入力モードのアイコン「あ」「A」に使う画像（`mode_icon_style = "custom"`） | なし | なし |
| `app-icon.png` | 設定アプリのアイコンに使う画像（`app_icon_style = "custom"`） | 同じ | なし |
| `dictionaries\*.dict` | 外部辞書（`%LOCALAPPDATA%\SweetIME\dictionaries\`） | 外部辞書（`$XDG_DATA_HOME/sweet-ime/dictionaries/`） | 外部辞書（`~/Library/Application Support/SweetIME/dictionaries/`） |
| `zenz.swz` | `%LOCALAPPDATA%\SweetIME\` | `$XDG_DATA_HOME/sweet-ime/` | `~/Library/Application Support/SweetIME/` |

`config.toml` の `[options]` の例:

```toml
[options]
live_conversion = true          # ライブ変換
live_debounce_ms = 0            # バックグラウンド AI ライブ変換の待機時間 (ms, 0〜500)
suggestions = true              # 予測変換
halfwidth_space = false         # 未入力時の Space で半角スペースを入力 (Android は既定 true)
halfwidth_symbols = false       # 記号を常に半角で入力 (Space で全角候補も選択可能)
stepwise_transliteration = false # F6〜F10 の連続押下で MS-IME のように段階的に変換
punctuation_style = "japanese"  # 句読点: "japanese" (、。), "fullwidth" (，．), "japanese_comma" (、．), "japanese_period" (，。)
always_show_suggestions = false # 1 文字入力時などにも予測候補を表示
google_cloud = false            # Space 変換に Google CGI API の変換候補を追加 (プライベート時は無効)
simeji_cloud = false            # Space 変換に Simeji 顔文字候補を追加 (プライベート時は無効)
show_typed_input = false        # 入力した文字を近くに表示 (Windows / Linux)
typed_input_style = "romaji"    # romaji はローマ字、reading はひらがなの読み
neural = true                   # zenz モデルによる並べ替え
learning = true                 # 選んだ候補の学習
private_mode = false            # 学習・ユーザー辞書・外部辞書を使わず、入力内容を保存しない
mode_indicator = true           # 入力モード切替時にカーソル付近へ「あ」/「A」を表示
mode_icon_style = "current"     # タスクバーの入力モードのアイコン (Windows): "current" (文字だけ), "badge" (四角), "circle" (丸), "custom" (画像)
app_icon_style = "default"      # 設定アプリのアイコン (Windows / Linux の X11): "default" (いちご), "mint", "soda", "lavender", "mono", "custom" (画像)
theme = "default"               # "default", "light", "dark", "sakura", "matcha", "midnight", "lavender", "dracula", "adwaita", "custom"
window_fade = true              # 候補ウィンドウのフェードと設定画面のアニメーション
animation_speed = "fast"        # "fast", "normal", "slow"
gaming_mode = false             # 虹色アニメーション枠線 (Windows / Linux)
update_check = true             # GitHub Releases の更新確認
dates = true                    # きょう / いま -> 日付・時刻候補
emoji = true                    # えがお -> 😊, かお -> 顔文字, :smile: -> 😄
calculator = true               # 1+2*3= -> 7
undo_commit = true              # 確定直後の Ctrl+Backspace で読みに戻す
private_fields = true           # パスワード欄・シークレットウィンドウで学習しない
english_words = true            # 文中の英単語変換
english_katakana = true         # カタカナ語を優先表示 (best -> ベスト)
shift_one_word = true           # Shift 英字入力を 1 単語で日本語へ戻す
auto_low_load = true            # システム高負荷時に CPU・メモリ使用量を自動で抑える
numpad_direct = false           # 読みの入力中でなければテンキーを半角のままアプリへ入力
```
