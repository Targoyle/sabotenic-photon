# Sabotenic-PHOTON

[English](README.md)

llama.cpp（Unsloth フォーク）に当てるパッチです。GGUF モデルを変換することなく、精度の劣化を抑えつつ、非常に長い入力を読んだ後の生成速度を保ちます。

520,192 トークンの入力では、Inkling-2-Mini の生成速度が 23.40 tok/s から 73.01 tok/s（3.12 倍）になり、ここで使った検索テストでも正答を維持しました。上流の llama.cpp は 23.97 tok/s でした。モデル、KV キャッシュの量子化、コンテキスト長は 3 つとも同じです。倍率は、パッチと起動設定を合わせた構成全体の比較です（表 3）。

![入力トークン数と生成速度](figures/speed.svg)

**図 1.** 入力トークン数と生成速度。Inkling-2-Mini（UD-IQ4_XS）、RTX 3090 1 枚、入力を読み込んだ直後の 64 トークン、温度 0。

## このプロジェクトについて

このプロジェクトには 4 つの目的があります。

- **実証**: Fujitsu Kozuchi PHOTON の考え方を、公開資料をもとに実装して動作させます。
- **llama.cpp への組み込み**: 通常の GGUF モデルでそのまま動くようにします。
- **検証**: 速度と精度を計測し、記録を残します。
- **推論エンジンのオートクチュール**: llama.cpp や、今後はほかの推論エンジンも、1 つのモデルと 1 つの GPU に合わせて仕立てます。

パッチ、計測手順、記録をまとめて公開します。同様の検証を行う方の負担が少しでも減れば幸いです。

これは独自実装であり、富士通によるものではありません。富士通、Unsloth、llama.cpp プロジェクトとは無関係です。

## 結果

結果を図 1 と表 1 に示します。入力を読み込んだ直後の 64 トークンの生成速度で、温度は 0、各点 1 回の計測です（2026-12-19 実施）。

**表 1.** 入力トークン数ごとの生成速度（tok/s、入力読み込み直後の 64 トークン）。倍率は Unsloth フォークに対する Sabotenic-PHOTON の値。

| 入力 (tok) | llama.cpp（上流） | llama.cpp（Unsloth フォーク） | Sabotenic-PHOTON | 倍率 (×) |
|---:|---:|---:|---:|---:|
| 1,024 | 80.88 | 78.11 | 111.21 | 1.42 |
| 16,384 | 75.22 | 74.11 | 105.33 | 1.42 |
| 65,536 | 63.78 | 61.98 | 96.27 | 1.55 |
| 131,072 | 52.43 | 50.98 | 85.65 | 1.68 |
| 262,144 | 38.19 | 37.03 | 87.14 | 2.35 |
| 393,216 | 29.34 | 28.41 | 78.78 | 2.77 |
| 520,192 | 23.97 | 23.40 | 73.01 | 3.12 |

Unsloth フォークは、パッチを当てる前の同じツリーです。上流の llama.cpp に対する倍率は、1,024 トークンで 1.38 倍、520,192 トークンで 3.05 倍です。

- **上流と Unsloth フォークの生成速度は、ほぼ同じです**: すべての長さで上流が 1.5〜3.6% 高い値でした。各点 1 回の計測であり、393,216 トークン以外は計測時間帯も異なります。
- **検索テスト**: 6 桁の番号 3 つを、入力の 10%・50%・90% の位置に置き、指定した順に答えさせます。問題は 1 つで固定です（シード 83）。回答の最初の 80 文字に番号がいくつあるかを数えます。3 つのエンジンとも、すべての長さで 3 つすべてが含まれていました。キャッシュを再利用した計測を含む 84 件の回答は、すべて指定した順の 3 つの番号で始まっています。計測では指定したトークン数まで生成を続けるため、番号の後に余分な文章が続きます。指示どおりに回答を終えるかどうかは判定していません。
- **入力の読み込みは速くなりません**: 520,192 トークンで、Unsloth フォークが 13 分 24 秒、Sabotenic-PHOTON が 13 分 25 秒でした。探索が働くのは、1 トークンずつ生成するときだけです。
- **上流は、この PC では読み込みに時間がかかりました**: 520,192 トークンで 31 分 29 秒です。上流のビルドは、Unsloth フォークと同じ起動オプションで、計算用バッファを GPU に 3,746 MiB、ホスト側に 1,550 MiB 確保します（Unsloth フォークは 214 MiB と 13 MiB）。GPU メモリ使用量は 24,576 MiB のうち最大 24,183 MiB でした。読み込みが遅くなる原因は調査していません。
- **入力キャッシュを再利用したとき**: 520,192 トークンで、上流が 24.09、Unsloth フォークが 23.56、Sabotenic-PHOTON が 85.41 tok/s です（256 トークン生成、3 回の中央値）。Sabotenic-PHOTON で、長い入力を読んだ直後の初回回答が再利用時より遅いのは、そのときに代表点を 1 回まとめて作成するためです。

計測環境と設定を表 2 に示します。

**表 2.** 計測環境と設定。

| 項目 | 値 |
|---|---|
| GPU | RTX 3090 24 GB、電力上限 280 W |
| CPU、OS | Core i9-10900F、Windows 11 |
| モデル | Inkling-2-Mini の `UD-IQ4_XS`（[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)） |
| 設定（3 つに共通） | コンテキスト長 524,288、K と V のキャッシュは Q4_0、全層を GPU にオフロード（`-ngl 99`） |
| 比較対象（Unsloth フォーク） | 同じ元のツリー（Unsloth `b13171-mix-fb9792b`）を、パッチなしでビルドしたもの |
| 比較対象（上流） | llama.cpp `b13171` の公式 Windows バイナリ（commit `88405c1af`、CUDA 13.5）。起動オプションは Unsloth フォークと同じ |

Sabotenic-PHOTON だけに適用した起動設定があります（表 3）。表 1 の倍率は、パッチとこれらの設定を合わせた効果です。設定をそろえた計測や、機能ごとの寄与の切り分けは行っていません。

**表 3.** 構成ごとの起動設定の違い。

| 項目 | 上流と Unsloth フォーク | Sabotenic-PHOTON |
|---|---|---|
| テンソル配置の指定 | なし | `-ot .*=CUDA0` |
| モデルバッファ | GPU 14,524.20 MiB、ホスト側 469.31 MiB | GPU 14,993.51 MiB |
| CPU 割り当て | 固定しない | 物理コアごとに論理 CPU を 1 個、計 10 個に固定 |
| OpenMP スレッド数 | 指定しない | `OMP_NUM_THREADS=1` |
| パッチの機能 | なし | 環境変数で有効にする |

Unsloth フォークと Sabotenic-PHOTON は 2026-12-19 の未明に、上流は同じ日の午前に計測しました。393,216 トークンの点だけは、3 つとも同じ日の 11 時台に追加計測しました。

計測記録は [results/2026-12-19](results/2026-12-19) にあります。各行には、キャッシュを再利用した計測（`warm`）と、温度 1 での長い回答 2 回（`essay`）も含まれています。

## 仕組み

Inkling-2-Mini の層構成は、直近のウィンドウだけを見る 40 層と、全履歴を参照する 8 層です。後者の 8 層では、1 トークンを生成するたびに読み込む KV データが入力長に比例して増えるため、生成が遅くなります。

Sabotenic-PHOTON は、この 8 層に「代表点」を追加します。

- **要約**: 64 トークンのブロックごとに、Modern Hopfield の更新（3 回の反復）で 4 個の代表点にまとめます。512 トークンの区間ごとに、さらに 4 個の代表点にまとめます。代表点は Q4_0 で保存します。
- **生成**: 代表点を評価し、スコアの高いブロックを開いて、そこだけ元の KV を読みます。開くブロックは、同じ KV ヘッドを共有する 3 つのクエリヘッドで共通とし、3 つのうち最大のスコアで選びます。アテンション計算はクエリヘッドごとに行い、残りの履歴は代表点を通じて寄与します。
- **何も捨てません**: 元の KV キャッシュは GPU に残るので、次のトークンでは別のブロックを開けます。モデルの再学習はせず、GGUF ファイルも変更しません。

探索の経路は履歴の長さ n で決まります（表 4）。n は 256 の倍数に切り上げた KV キャッシュ長です。最初の 512 位置と末尾の 4,096 位置以上は常にすべて読みます。切り上げがあるため、末尾の範囲は実際のトークンで直近 3,841 トークン以上にあたります。

**表 4.** 履歴の長さ n と探索の経路。読む割合は、残りの履歴のうち元の KV または代表点として読む部分の割合。

| 履歴の長さ (tok) | 探索 | 読む割合 (%) |
|---|---|---:|
| 8,192 未満 | なし（すべて読む） | 100 |
| 8,192〜262,143 | 1 段: 512 トークンごとに 8 ブロック中 2 個 | 約 30 |
| 262,144 以上 | 2 段: 4,096 トークンごとに 8 区間中 3 個、各区間内で 8 ブロック中 2 個 | 約 12 |

1 トークンあたりの計算量は依然として n に比例しており、小さくなったのは係数です。262,144 トークンのほうが 131,072 トークンより速いのは、ここで 2 段探索に切り替わるためです。

このパッチは探索のほかに、Inkling-2-Mini の 1 トークン生成における複数の CUDA 処理をまとめて起動回数を減らし、サンプリング処理も変更しています。1,024 トークンでは探索は動きません。また、表 1 の計測は温度 0 のため、GPU での確率サンプリングは行われていません。1,024 トークンでの 1.42 倍は、探索以外の変更と表 3 の起動設定を合わせた効果であり、個別の内訳は計測していません。

### 式で書くと

全履歴を見る層の 1 つのヘッドで、クエリ $`q`$ に対するアテンションの出力 $`o(q)`$ は、次の式です。

```math
o(q) = \frac{\sum_{i=1}^{n} e^{s_i}\, v_i}{\sum_{i=1}^{n} e^{s_i}}, \qquad s_i = \beta\, q^{\top} k_i + b_i
```

$`k_i`$ と $`v_i`$ は KV キャッシュの $`i`$ 番目のキーと値、$`\beta`$ はスケール、$`b_i`$ は位置バイアスです（直近の 1,024 トークンより前では 0）。和が $`n`$ 項あるので、1 トークンを生成するたびに KV キャッシュ全体を読みます。分母に加わるアテンションシンクの項は、以下のいずれの式でも同じなので省いています。

これは、Modern Hopfield ネットワークの更新と同じ形です（Ramsauer ほか）。

```math
\xi^{\mathrm{new}} = X\, \mathrm{softmax}\left(\beta\, X^{\top} \xi\right)
```

記憶パターン $`X`$ をキー、状態 $`\xi`$ をクエリと読めば、KV キャッシュはそのまま Hopfield ネットワークの記憶にあたります。Sabotenic-PHOTON は、同じ更新を要約にも使います。64 トークンのブロック $`B`$ から等間隔に 4 個のキーを取って $`z_a`$ の初期値とし、次の更新を 3 回行います（$`d = 128`$）。

```math
z_a \leftarrow \sum_{j \in B} p_{aj}\, k_j, \qquad p_{aj} = \frac{\exp\left(\beta_H\, z_a^{\top} k_j\right)}{\sum_{l \in B} \exp\left(\beta_H\, z_a^{\top} k_l\right)}, \qquad \beta_H = \frac{1}{2\sqrt{d}}
```

その後、各トークンを 4 個の点に割り振り、点ごとの重み $`w_a`$、キー $`\bar{k}_a`$、値 $`\bar{v}_a`$ を作ります。

```math
r_{aj} = \frac{\exp\left(\beta_H\, z_a^{\top} k_j\right)}{\sum_{c=1}^{4} \exp\left(\beta_H\, z_c^{\top} k_j\right)}, \qquad w_a = \sum_{j \in B} r_{aj}, \qquad \bar{k}_a = \frac{1}{w_a} \sum_{j \in B} r_{aj}\, k_j, \qquad \bar{v}_a = \frac{1}{w_a} \sum_{j \in B} r_{aj}\, v_j
```

重みの合計は、ブロックのトークン数と同じ 64 です。512 トークン区間ごとの代表点も、区間内の 32 個の代表点から重みを引き継いで同じ手順で作ります。

生成のときは、開かなかったブロックの項を、点で置き換えます。

```math
o(q) \approx \frac{\sum_{i \in R} e^{s_i}\, v_i + \sum_{a \in P} w_a\, e^{\bar{s}_a}\, \bar{v}_a}{\sum_{i \in R} e^{s_i} + \sum_{a \in P} w_a\, e^{\bar{s}_a}}, \qquad \bar{s}_a = \beta\, q^{\top} \bar{k}_a
```

$`R`$ は元の KV を読むトークン（最初と末尾の範囲と、開いたブロック）、$`P`$ は開かなかったブロックの点です。点を使うのは、位置バイアスが 0 の範囲だけです。開くブロックはスコアの大きい順に選びます。ブロックのスコアは、ブロック内の各点と、同じ KV ヘッドを共有する 3 つのクエリヘッドにわたる $`\bar{s}_a + \log w_a`$ の最大値です。

指数関数は凸なので、代表点の量子化誤差を除けば、1 つのブロックについて次の不等式が成り立ちます。

```math
\sum_{a=1}^{4} w_a\, e^{\bar{s}_a} \le \sum_{j \in B} e^{s_j}
```

したがって、代表点は開かなかったブロックの寄与を小さめに見積もり、ブロック内のキーが互いに近いほど差は小さくなります。出力誤差に理論的な上限はないため、精度は計測による確認が必要です（「制限」を参照）。

## ビルド

バイナリは配布していません。`base` のスクリプトと `patches` のパッチを使って、llama.cpp を自分でビルドします。リポジトリの構成を表 5 に示します。

**表 5.** リポジトリの構成。

| フォルダー | 中身 |
|---|---|
| [base](base) | パッチを当てる元のツリーを作るスクリプト |
| [patches](patches) | `sabotenic-photon.patch`（31 ファイル、sha256 `66d81817…3cf4e01e`） |
| [bench](bench)、[figures](figures) | 計測スクリプトとグラフ描画スクリプト |
| [results](results) | 計測記録（各点の値、ビルド情報、設定） |

Unsloth のリリース `b13171-mix-fb9792b` は、上流の llama.cpp `b13171` に 146 件のプルリクエストを順にマージして作られています。このツリーはリポジトリに commit として存在しないため、`base/mixtree.py` で再構築します。必要なのは git と Python 3.10 以降だけです。

このリポジトリを `sabotenic-photon` という名前でクローンし、その親フォルダーで次を実行します。

```bat
git clone -c core.autocrlf=false https://github.com/unslothai/llama.cpp llama.cpp
python sabotenic-photon/base/mixtree.py --repo llama.cpp --worktree llama.cpp-mix --work mixtree-work
```

新しく作成するのは、`llama.cpp-mix` フォルダーとブランチ `local/b13171-mix-fb9792b` です。どちらかがすでにある場合は、何も変更せずに終了します。作業ファイルと記録（`mixtree.json`）の保存先は、`mixtree-work` 内に実行ごとに作られるフォルダーです。

できたツリーは、同梱の記録（`base/mixtree-b13171-mix-fb9792b.json`）と照合されます。一致すれば、最後の行が `head 4328ece2b1492ef65ab9fad919eeced3c2aabbd3 tree 2289e7eb12225b8af070a2703c24812a4fc549e0` で始まり、終了コードは 0 です。検査や照合に失敗した場合は、記録を残して 0 以外の終了コードで終了します。

比較対象は、パッチを当てる前に、このツリーからビルドします。下の 2 つの `cmake` コマンドで `build-photon` を 2 か所とも `build-stock` に替えて実行してください。その後でパッチを当て、コマンドをそのまま実行します。

```bat
git -C llama.cpp-mix apply ../sabotenic-photon/patches/sabotenic-photon.patch
```

```bat
cmake -S llama.cpp-mix -B build-photon -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_RPC=ON ^
  -DGGML_CUDA=ON -DGGML_CUDA_CUB_3DOT2=ON -DGGML_CUDA_CCCL_VERSION= -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CONNECT=OFF -DLLAMA_LLGUIDANCE=OFF ^
  -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13171 -DLLAMA_BUILD_COMMIT=4328ece2b
cmake --build build-photon -j 6 --target llama-server
```

計測に使ったビルドと同じオプションです。x64 Native Tools Command Prompt 上で、MSVC 19.51、CMake 4.3.1、Ninja 1.13.2、CUDA Toolkit 13.5.1 を使用しました。

パッチで追加した機能は、すべて環境変数で有効化する仕組みです。設定しなければ、サーバーは比較対象と同じように動作します。計測で使った環境変数の一覧は、「計測」のコマンド末尾に `--dry-run` を付けると表示されます。

## 計測

`bench/sweep.py` が使うのは Python 3.10 以降の標準ライブラリだけです。記録した計測と同じ設定で `llama-server` を 127.0.0.1 に起動し、リクエストを送った後、自分が起動したサーバーを停止します。

```bat
python sabotenic-photon/bench/sweep.py --engine stock --server build-stock/bin --model Inkling-2-Mini-UD-IQ4_XS.gguf --out out/llama-cpp-unsloth.jsonl
python sabotenic-photon/bench/sweep.py --engine photon --server build-photon/bin --model Inkling-2-Mini-UD-IQ4_XS.gguf --out out/sabotenic-photon.jsonl
python sabotenic-photon/figures/plot.py --results out --out out/speed.svg
```

いずれのコマンドも、末尾に `--dry-run` を付けると、サーバーを起動せずに、起動オプションと環境変数を表示します。

- **上流の llama.cpp**: 同じ `--engine stock` で計測します。`--server` に、公式リリース [b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) を展開したフォルダーを指定し、`out/llama-cpp-upstream.jsonl` に出力します。計測では、`llama-b13171-bin-win-cuda-13.5-x64.zip`（sha256 `a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a`）と、同じリリースの CUDA ランタイム zip を使用しました。`plot.py` はフォルダー内にある系列だけを描画します。
- **時間とメモリ**: 7 つの長さの計測には、この PC で Unsloth フォークと Sabotenic-PHOTON が各 35 分ほど、上流が 70 分ほどかかります。GPU メモリのピークは、順に 22,660 MiB、21,539 MiB、24,183 MiB でした。`--sizes 1,16` を付けると、1,024 と 16,384 トークンだけを計測します。起動前にモデルファイルの sha256 を計算します（この PC で約 40 秒）。
- **モデルファイル**: `Inkling-2-Mini-UD-IQ4_XS.gguf`、15,733,756,512 バイト、revision `8078d149286eec7193795413b9e0643da6d11fa1`、sha256 `374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163`。
- **チャットテンプレート**: 計測では、GGUF 内のテンプレートを 2 か所だけ変更して使いました。`--reasoning off` のときに思考ブロックなしで回答を始めるためです。スクリプトは同じ変更を適用し、結果を sha256 で照合します。
- **起動設定**: `--engine photon` は表 3 の設定（`-ot .*=CUDA0`、CPU 固定、`OMP_NUM_THREADS=1`）で起動します。`--engine stock` はいずれも指定しません。記録した計測に合わせるためです。
- **環境変数**: 実行環境から引き継ぐ変数のうち、名前が `LLAMA_`・`GGML_`・`PHOTON_`・`OMP_`・`KMP_` で始まるものはサーバーへ渡しません。`LLAMA_PHOTON_BPE_CACHE=0` は、以前の計測記録と条件を合わせるために設定しているだけです。パッチはこの変数を読みません。
- **再開**: 同じ `--out` で再実行すると、残りの長さから再開します。その前に、モデル、サーバーファイル、チャットテンプレート、起動オプション、環境変数、計測設定を `.identity.json` と照合し、違いがあれば終了します。`--url` で起動済みのサーバーを計測するときは、サーバーが返すビルド情報とモデル名で照合します。
- **探索の確認**: `--engine photon` では、結果を書き出す前にサーバーログを確認します。代表点の領域確保を示す行はすべての長さで必要で、8,192 トークン以上では `hopfield_cuda` と `photon_l1` の行、262,144 トークン以上では `photon_l2` の行も必要です。いずれかが欠けていれば、その長さの結果は書き出さずに終了します。これらの行はサーバー起動ごとに 1 回だけ出力されるため、確認できるのは起動からその時点までに探索が動作したことです。`--engine stock` では、探索の行が出力されていないことを確認します。
- **記録項目**: 各行の `hits` は回答の最初の 80 文字に含まれる正解番号の数、`ordered` は 3 つが指定順に並んでいるかどうかを示します。公開済みの記録は `ordered` や追加の照合項目を足す前のスクリプトで作ったため、これらの項目を含んでいません。

## 制限

- 1 台の PC、1 つのモデル、1 つの量子化で、各点 1 回の計測です。ほかの GPU、モデル、OS では確認していません。
- 上流の llama.cpp は、393,216 トークンを除きほかの 2 つとは別の時間帯に計測しました。また、この設定では 24 GB の GPU メモリをほぼ使い切るため、ほかのアプリが GPU メモリを使用していると値が変動する可能性があります。
- CUDA カーネルは compute capability 8.6（RTX 30 シリーズ）と Inkling-2-Mini のテンソル形状に合わせてあります。CPU 側のサンプリング高速化がコンパイルされるのは、64 ビット Windows で MSVC を使う場合のみです。
- Sabotenic-PHOTON と比較対象では起動設定が異なります（表 3）。設定をそろえた計測や、機能ごとの寄与の切り分けは行っていません。
- 精度を確認したのは、このリポジトリにある英語の合成検索テスト 1 問だけです。探索は履歴の一部だけを読むため、ほかのタスクでは精度が下がる可能性があります。
- 入力の読み込み時間は変わりません。
- 入力が長くなると生成速度は依然として下がりますが、下がり方が緩やかになりました。
- このリポジトリについて確認したこと: `mixtree.py` は GitHub からのクローンと手元のクローンの両方で commit `4328ece2b` を再現し、パッチを当てた結果は計測に使ったソースと 31 ファイルすべてで一致しました。現在の `bench/sweep.py` は、計測に使ったバイナリで 1,024 と 16,384 トークンを実行して確認しています。表 1 のうち、上流の全点と 3 構成の 393,216 トークンの点は、照合と探索確認の項目を足す前の `bench/sweep.py` で計測し、残りの点は同じ設定の公開前スクリプトで計測しました。再実行していないこと: 新規クローンからのビルド。

## 参考

- Ichikawa ほか、PHOTON、[arXiv:2512.20687](https://arxiv.org/abs/2512.20687)
- 富士通、[Fujitsu Kozuchi PHOTON の発表](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02)、2026-12-04
- Ramsauer ほか、Hopfield Networks is All You Need、[arXiv:2008.02217](https://arxiv.org/abs/2008.02217)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) と [Unsloth フォーク](https://github.com/unslothai/llama.cpp)

## ライセンス

MIT ライセンスです。詳細は [LICENSE](LICENSE) を参照してください。パッチが変更するのは llama.cpp の MIT ライセンスのファイルだけで、その著作権表示は [NOTICE](NOTICE) にあります。

Unsloth フォークには AGPL-3.0-only のファイルが含まれており、そのうち 4 つは CUDA バックエンドに属します（`ggml/src/ggml-cuda/` の `copy-regions.cu`・`copy-regions.cuh`・`moe-cache.cu`・`moe-cache.cuh`）。そのため、このツリーからビルドしたバイナリには AGPL が適用されます。このリポジトリにバイナリは含まれていません。
