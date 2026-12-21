<p align="center">
  <img src="assets/icon/sweet-ime-128.png" width="96" height="96" alt="Sweet IME アイコン">
</p>

<h1 align="center">Sweet IME</h1>

<p align="center">
  軽くてプライベートな、ライブ変換・端末内 AI 変換対応の日本語入力（IME）<br>
  <b>Windows</b>・<b>Linux (fcitx5 / IBus)</b>・<b>macOS</b>・<b>Android</b> 対応
</p>

<p align="center">
  <a href="https://github.com/frost-1256/sweet-ime/releases/latest"><img src="https://img.shields.io/github/v/release/frost-1256/sweet-ime?style=flat-square" alt="Latest Release"></a>
  <a href="https://github.com/frost-1256/sweet-ime/releases"><img src="https://img.shields.io/github/downloads/frost-1256/sweet-ime/total?style=flat-square&amp;label=Release%20downloads" alt="Total Release Downloads"></a>
  <a href="https://github.com/frost-1256/sweet-ime/actions/workflows/windows.yml"><img src="https://img.shields.io/github/actions/workflow/status/frost-1256/sweet-ime/windows.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/frost-1256/sweet-ime?style=flat-square" alt="License"></a>
</p>

---

## Sweet IME の特徴

- **ライブ変換 ＋ 端末内 AI 変換**<br>
  変換キーを押さなくても、打ちながら自然な漢字になります。無料の AI モデルを追加すれば、文脈を読んで同音異義語や VRChat・技術用語・ネット用語まで高精度に変換。入力ももたつきません。

- **プライバシー重視（既定で完全オフライン）**<br>
  変換も学習も既定ではすべて端末内で完結し、任意機能（クラウド変換や[変換データの提供](PRIVACY.md)）を有効にしない限り入力内容を外部に送りません。パスワード欄（macOS はセキュア入力時）やシークレットウィンドウ（Windows / Android）では学習せず、ワンクリックで**プライベートモード**にも切り替えられます。

- **日本語モードのまま英語も自然に入力**<br>
  `Shift` から打ち始めれば英単語をそのまま入力でき、後ろに日本語が続くと自動で切り替わります（`Googlehakensaku` → `Googleは検索`）。文中の英単語（`korehabestdesu` → `これはベストです`）や URL もそのまま打てて、タイポも自動補正します。

- **見た目を自由にカスタマイズ（Windows / Linux の fcitx5）**<br>
  OS のライト/ダークやアクセントカラーに追従するほか、色や透過度を自由に変えたオリジナルテーマを保存できます。虹色に光るゲーミングモードも選べます。

- **マルチプラットフォーム対応**<br>
  Windows・Linux（fcitx5 / IBus）・macOS・Android で共通の変換エンジンを使えます。

---

## インストール

**[最新リリース](https://github.com/frost-1256/sweet-ime/releases/latest)** からお使いの OS 向けファイルをダウンロードしてください。

- **Windows（10 / 11・64bit）**<br>
  `SweetIME-Setup.exe` を実行します。更新も設定アプリから自動で確認できます。
- **macOS（15 以降）**<br>
  `SweetIME-macOS.zip` を展開して **Install Sweet IME.command** を実行し、再ログイン後に **システム設定 → キーボード → テキスト入力** から **Sweet IME** を追加します。
- **Android（10 以降）**<br>
  `SweetIME-Android.apk` をインストールし、アプリからキーボードを有効にします。QWERTY・12キーフリック・ハードウェアキーボードに対応しています。

<details>
<summary><b>Linux（fcitx5 / IBus）</b> — .deb / .rpm / .tar.gz / Nix Flake・Cachix</summary>
<br>

使う入力フレームワーク（fcitx5 または IBus）をディストリビューションのパッケージマネージャーからインストールしたうえで、お使いの環境に合った形式で導入します（いずれも fcitx5 アドオン・IBus エンジン・設定アプリ・辞書を同梱しています）。

**APT / DNF リポジトリ（安定版・`x86_64` / `aarch64`・`apt` / `dnf` で更新可能）:**

- **Ubuntu 24.04 以降 / Debian 13 以降（APT・glibc 2.39 以降）**:
  ```sh
  sudo curl -fsSL https://frost-1256.github.io/sweet-ime/sweet-ime.gpg -o /usr/share/keyrings/sweet-ime.gpg
  sudo curl -fsSL https://frost-1256.github.io/sweet-ime/apt/sweet-ime.sources -o /etc/apt/sources.list.d/sweet-ime.sources
  sudo apt update
  sudo apt install sweet-ime
  ```
- **Fedora 41 以降（DNF・glibc 2.39 以降）**:
  ```sh
  sudo curl -fsSL https://frost-1256.github.io/sweet-ime/rpm/sweet-ime.repo -o /etc/yum.repos.d/sweet-ime.repo
  sudo dnf install sweet-ime
  ```
  - 署名鍵フィンガープリント（P-384）: `E4E9 BE65 DC73 CF95 70D1 3602 0993 7537 57C2 7E54`（`gpg --show-keys --with-fingerprint /usr/share/keyrings/sweet-ime.gpg` で確認可能）
  - リリースページから `.deb` / `.rpm` を単体で導入する場合は `sudo apt install ./SweetIME-Linux-x86_64.deb` / `sudo dnf install ./SweetIME-Linux-x86_64.rpm` を使用します（ARM64 環境では `aarch64` 版）。アンインストールは `sudo apt remove sweet-ime` / `sudo dnf remove sweet-ime` です。

**汎用ビルド済みアーカイブ（`.tar.gz`・glibc 2.39 以降 / Arch など）:**<br>
`x86_64` または `aarch64` 向けの `.tar.gz` を展開して `sudo ./install.sh` を実行します。より古いディストリビューションでは下記の Nix Flake またはソースからのビルドを利用してください。

インストール後の有効化:
- **fcitx5** — `fcitx5 -r` で再起動し、`fcitx5-configtool` から **Sweet IME** を追加します。
- **IBus** — ログアウトして再ログインし、GNOME の **設定 → キーボード → 入力ソース**（その他のデスクトップでは `ibus-setup`）から **日本語 (Sweet IME)** を追加します。候補ウィンドウは IBus 側が描画します。

**Nix Flake / NixOS（Cachix バイナリキャッシュ対応）:**
flake の inputs に `sweet-ime.url = "github:frost-1256/sweet-ime";` を追加し、使用する入力フレームワークを設定します。

fcitx5（NixOS / Home Manager）

```nix
i18n.inputMethod.fcitx5.addons = [
  inputs.sweet-ime.packages.${pkgs.system}.default
];
```

IBus（NixOS）

```nix
i18n.inputMethod = {
  enable = true;
  type = "ibus";
  ibus.engines = [ inputs.sweet-ime.packages.${pkgs.system}.default ];
};
```

Cachix バイナリキャッシュ（任意）

```nix
nix.settings = {
  extra-substituters = [ "https://sweet-ime.cachix.org" ];
  extra-trusted-public-keys = [
    "sweet-ime.cachix.org-1:KrnImhtgcdSD1qlYusdBprFJWl/AsgL24H+QUwDZbIY="
  ];
};
```
IBus は再ビルド後に再ログインし、入力ソースに追加します。Nix 版の更新は `nix flake update sweet-ime` を実行して再ビルドしてください。

※GNOME（Wayland）や Ubuntu の Snap 版 Firefox での注意点は [詳細ドキュメント](docs/ADVANCED.md) を参照してください。
</details>

### AI 変換モデルの追加（任意）

設定アプリの **AI 変換**（Android はアプリ内の **AI 変換**）からワンクリックで追加できます。

- **zenz v3.1 xsmall**（約 100 MB）— 軽くて速い。ライブ変換におすすめ
- **sweet-zenz v1.2 small**（約 380 MB）— 高精度。同音異義語や VRChat・技術用語・ネット用語に強い

> 追加したモデルを反映するには、Windows は入力先アプリの再起動、fcitx5 は `fcitx5 -r`、IBus と macOS は再ログインが必要です。

### 動作要件

- **OS**: Windows 10/11（64bit）、macOS 15 以降、Linux（64bit・fcitx5 または IBus。ビルド済み `.deb` は Ubuntu 24.04 / Debian 13 以降、`.rpm` は Fedora 41 以降、`.tar.gz` は glibc 2.39 以降）、Android 10 以降
- **CPU**: 64bit プロセッサ（AI 変換＋ライブ変換には 4 コア以上の比較的新しい CPU を推奨）
- **メモリ**: 空き約 100 MB（辞書のみ）/ 約 250 MB（`xsmall`）/ 空き 512 MB 以上（`sweet-zenz v1.2 small`）
- **ストレージ**: 空き約 100 MB（辞書のみ）/ 約 200 MB（`xsmall`）/ 約 500 MB（`sweet-zenz v1.2 small`）

---

## 便利な操作

- **`Shift` + 英字** — 日本語モードのまま英単語を入力
- **`Shift+←` / `Shift+→`** — 変換中にフォーカス中の文節を縮める / 伸ばす（`←` / `→` で文節を移動）。ATOK テンプレートでは変換中の `←` / `→`、Google 日本語入力 / MS-IME テンプレートでは変換中の `Ctrl+K` / `Ctrl+L` でも可能
- **`Ctrl+Backspace`** — 入力・変換中は末尾の文節を削除。確定直後は読みへ戻す（Windows）
- **`Ctrl+F12`** — 直前の変換結果を誤変換レポートとして記録（Windows）
- **キー設定テンプレート** — **設定 → キー** から Sweet IME デフォルト / Google 日本語入力 / MS-IME / ATOK をテンプレートで一括切替可能
- **修飾キーの単押し割り当て** — 左右の Shift / Ctrl / Alt（macOS は Option）をそれぞれ別々に **設定 → キー** から割り当て可能

---

## 詳細・開発者向け情報

- [設定ファイル・Linux の詳細・ベンチマーク](docs/ADVANCED.md)
- [バグ報告・ソースからのビルド・テスト](CONTRIBUTING.md)
- [セキュリティ・ダウンロードの検証](SECURITY.md)
- [プライバシーポリシー（変換データの提供）](PRIVACY.md)

## ライセンス

- **ソースコード**: MIT（[LICENSE](LICENSE)）
- **システム辞書**: Mozc OSS 辞書（IPAdic・沖縄辞書を含む）および [SudachiDict](https://github.com/WorksApplications/SudachiDict)（Apache-2.0、[sudachidict.txt](assets/licenses/sudachidict.txt)）
- **英単語リスト**: SCOWL / ESDB（[english-words.txt](assets/licenses/english-words.txt)）
- **絵文字の名前**: [gemoji](https://github.com/github/gemoji)（MIT、[gemoji.txt](assets/licenses/gemoji.txt)）と [emoji-data](https://github.com/iamcal/emoji-data)（MIT、[emoji-data.txt](assets/licenses/emoji-data.txt)）
- **設定アプリのアイコン**: [Lucide](https://lucide.dev)（ISC、[lucide.txt](assets/licenses/lucide.txt)）
- **Wayland プロトコル（Linux）**: [wayland-protocols.txt](assets/licenses/wayland-protocols.txt)
- **AI モデル（任意・非同梱）**: `zenz`（Miwa Keita 氏）・`sweet-zenz`（[モデルカード](https://huggingface.co/haruuuuu-1256/sweet-zenz-v1.2-small-gguf)）、CC BY-SA 4.0
- **文脈統計表（任意・非同梱）**: 日本語版 Wikipedia と青空文庫から [JapaneseCorpus](https://github.com/KazumaProject/JapaneseCorpus) を経て集計した `system.ctx`、CC BY-SA 4.0（[NOTICE.txt](contrib/context-stats/NOTICE.txt)）。設定アプリの「辞書」ページからダウンロードできます
