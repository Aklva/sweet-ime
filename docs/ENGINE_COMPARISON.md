# 変換エンジンの比較

v2 が標準の方式である。以前の方式に戻すには変換プロセスの起動前に環境変数 `SWEET_ENGINE=v1` を設定する。未指定またはそれ以外の値の場合は v2 で動作する。起動後は選択を固定し、同一プロセス内のキャッシュに両方式を混在させない。AI の有効化、モデル選択、学習、プライベートモードは従来どおり独立している。

## v2 の範囲

- 通常変換と入力中の差分変換の両方で、名詞・助詞・述語のパターンから辞書コストを調整する。先読みが変わる編集では影響を受ける位置から再計算する。
- AI が有効なら従来の再評価も使用する。短い入力で辞書候補と AI の語境界が一致し、違いが文脈に合う同音語1語だけなら、辞書候補を優先できる。ユーザー登録語や学習語を含む場合、手動で区切った場合はこの処理を行わない。
- 変換候補と生成結果のキャッシュ件数を利用可能な並列度と負荷に応じて調整する。各16件を基準に、2スレッド以下は8件、8スレッド以上またはCPU高負荷時は32件。メモリ逼迫時は4件を優先する。これは件数の目安であり、プロセス全体のメモリ上限ではない。自動負荷検出を無効化すると並列度だけを使う。
- 「高負荷時に自動で低負荷モードにする」が有効なら、v1 と同様に高負荷時はライブ変換の再評価を止める。

## 再現手順

Windows PowerShell でリポジトリ直下から実行する。事前に辞書とローカルモデルを用意する。各条件で別プロセスを起動する。

```powershell
cargo build --locked --release -p sweet-cli --bin sweet-cli --example live_latency
foreach ($mode in 'v1','v2') {
    $env:SWEET_ENGINE = $mode
    foreach ($ai in $false,$true) {
        if ($ai) { $env:SWEET_ZENZ = 'data/zenz-v3.1-small.swz' }
        else { Remove-Item Env:SWEET_ZENZ -ErrorAction SilentlyContinue }
        & ./target/release/sweet-cli.exe data/system.dict eval-practical eval/frames.jsonl
        & ./target/release/sweet-cli.exe data/system.dict eval third_party/mozc-data/src/data/dictionary_oss/evaluation.tsv
        & ./target/release/examples/live_latency.exe
    }
}
```

`frames.jsonl` は対象パターンを含む回帰用の例。未調整データでの精度も比較する。打鍵の同期処理は `keys`、AI の再評価は `refinements` で別々に確認する。再評価を直列に完了させる測定で、画面描画や OS の待ち時間は含まない。

## 誤字補正の比較

v2 の標準ローマ字入力では、通常の1打鍵編集に加えて、頻出表現と同梱語彙の一部を対象に2種類の索引を使う。システム辞書全体は従来どおりラティスで採点する。カスタムローマ字表を使用中は追加索引と統計補正を使わない。

- かなの SymSpell は無編集と1文字削除のキーを突き合わせ、元の語との挿入・削除・置換・隣接転置を確認する。検索はキー当たり最大16件。
- ローマ字 Trie はキーの隣接、前後入れ替え、挿入・削除に重みを付ける。残りの打鍵数に合わない枝を除き、最大256ノードを展開する。未解決の英字がある7打鍵以上の入力では軽いミスが2回重なった候補も探索する。追加候補は両索引合計で最大16件。
- キーの連続出現を加算平滑化した2文字統計モデルは、編集によって変化する箇所だけを再計算する。ビルド時に辞書のキー列から作成して8ビットに量子化する。評価セットや個人の入力履歴を学習処理から読み込まない。

```powershell
$env:SWEET_ENGINE = 'v2'
cargo run --locked --release -p sweet-engine --example typo_eval -- data/system.dict eval/everyday.tsv third_party/mozc-data/src/data/dictionary_oss/evaluation.tsv --per 10 --budget 30
```

`--profile` を付けると通常補正とは別に、既存の1打鍵編集候補を全列挙して生成時間とラティス採点時間を測る。索引を含む補正全体の速度比較では外す。時間予算は採点用であり、応答時間の上限を保証しない。

## 誤字採点のSIMD自動選択

x86-64 では共通の接頭部・接尾部を比較する際、短い方のバイト数で処理を分ける。128バイト未満は8バイト以下の比較とSSE2を使用する。128〜255、256〜511、512バイト以上は、各区分を初めて使うときに合成データでSSE2とCPU・OSが対応するAVX2、AVX-512F＋BWを計測する。5回の中央値で5%を超える短縮が得られたときに、より広いSIMDを採用する。

結果はプロセス内で区分ごとに保持する。計測中に別スレッドから呼ばれた場合はSSE2で処理を続ける。計測結果は起動時の負荷によって変動し、個々の入力で常に最速になる保証はない。AI推論のカーネル選択と環境変数 `SWEET_ZENZ_SIMD` は独立している。
