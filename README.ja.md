# FEScape

[English](README.md) | 日本語

MM のみ・ML のみ・ML/MM・QM のみ・QM/MM の Hamiltonian による分子動力学（MD）と、反応の自由エネルギーのサンプリングを行います。

`string` は軌跡の swarm で経路を最適化し、`umbrella` は固定した経路に沿ってサンプリングします。どちらも
umbrella sampling と MBAR で PMF と障壁の候補構造を求めます。`ts` は、バイアスのない軌跡から committor を
測定します。[`committor` の手順の説明](https://github.com/t-0hmura/fescape/blob/master/docs/sampling.md)では、
構造の選び方、shooting の計算量の事前確認、計算の再開、結果の解釈を説明しています。

## 計算の流れ

fescape は、任意で **MM による端点の準備**（`minimize → equilibrate → release`、OpenMM、PME を用いた周期箱の全体）を行い、続いて反応の自由エネルギーを求める手法を実行します。`string` と `umbrella` は、MBAR に使う CV を `sample_stride` の間隔で採取し、TS の構造を `record_stride` の間隔で記録します。計算量の大きいエネルギーの読み出しは、`energy_stride` を設定しない限り行いません。

| コマンド | 内容 |
|---|---|
| `fescape string`   | SMwST で経路を最適化し、続いて umbrella/MBAR → PMF + TS。任意の `intermediates:` で、複数の構造を通る初期経路を与えます（多段階の反応）。`--phase prepare/window/collect` でスケジューラの array ジョブに対応します。 |
| `fescape umbrella`  | CV 空間で利用者が定義した**固定の**反応座標に沿った PMF。`--phase prepare/window/collect` で、window ごとに array ジョブのタスクを 1 つずつ割り当てられます。既定の `full` の動作は変わりません。 |
| `fescape ts` | 候補構造ごとの committor の推定値、信頼区間、打ち切り（censoring）の診断。`n_shot_points>1` で分布をサンプリングします。 |

MM による準備と FES の手法は OpenMM 上で動き、SMwST・umbrella/MBAR・committor のアルゴリズムは fescape に
組み込まれています（[DESIGN.md](https://github.com/t-0hmura/fescape/blob/master/docs/DESIGN.md)）。

> **`intermediates`・`reaction_path` の選び方。** 初期経路は、与えた CV の経由点か中間体の構造を通ります（周期的な CV にも対応します）。
> このため、`string` の intermediates は**同じ topology** の低エネルギーの反応中間体にし、`umbrella` の segment は
> CV 空間で妥当な経路をたどるようにしてください。エネルギーが高い経由点やひずんだ構造の経由点を与えると初期経路がひずみ、
> image を順につないだ平衡化が発散することがあります。このとき、エラーの文面に失敗した image が示されます。
> 中間体のない 2 状態の反応では、`intermediates` を省き、`string` に直接の経路を作らせてください。

## PDB からの系の準備

fescape は **MD をすぐ実行できる**系から始め、箱の作成や力場パラメータの割り当ては行いません。
未処理の PDB からの典型的な手順は次のとおりです。

1. 反応物の複合体に**パラメータを割り当てて溶媒和します**（例：AmberTools の `tleap`）。タンパク質の力場（ff14SB）、リガンドの力場（antechamber の `mol2` と `frcmod` から作る GAFF2）、周期的な
   水の箱、中和のためのイオン → `complex.parm7` 1 つと `reactant.rst7`。
2. **生成物の端点を*同じ* topology で作ります**。生成物の構造（同じ原子、反応後の座標）を `product.rst7` として作ります。
   たとえば、生成物の構造を溶媒和した箱に写し、水とイオンはそのままにして溶質の座標だけを入れ替えます。**R と P は同じ `complex.parm7` を共有する必要があります。**
3. **反応座標を選びます**。R と P の間で距離が最も大きく変わる原子の組（形成される結合の距離は縮み、切れる結合の距離は伸びる）を CV にし、
   ML 領域（MLIP か DFT で扱う、反応する原子）を決めます。

最後に、`complex.parm7`・`reactant.rst7`・`product.rst7` を fescape に渡します。

## インストール

FEScape には Python 3.12 以上が必要です。ML のバックエンドごとに別の環境を使ってください。

- `environment.yml`：**MACE**（MACE が必要とする版の e3nn）。
- `environment-uma.yml`：**UMA**（FAIR-Chem が対応する版の NumPy・PyTorch。UMA の重みには HuggingFace の token が必要）。
- `environment-orb.yml`：**ORB**（ORB が必要とする版の nvalchemi-toolkit-ops）。
- `environment-qm.yml`：QM-only と QM/MM の MD に使う **gpu4pyscf の DFT**（CUDA の GPU のみ）。

MACE と UMA は異なる版の e3nn を必要とします。現在の UMA と ORB も、互いに両立しない版の
nvalchemi-toolkit-ops を必要とします。これらのファイルは、現在対応している依存パッケージを pip でインストールします。
間接的な依存パッケージのどの版が共存できるかは、バックエンドの依存関係の制約で決まります。

MM のみ（`mm`）の計算は、どの環境でも動きます。環境のファイルは手元のソースを editable mode で
インストールするため、clone した repository の中で実行してください。

```bash
conda env create -f environment.yml     # or environment-uma.yml / environment-orb.yml
```

clone しない場合は、OpenMM の CUDA extra をインストールしてから、必要な extra を付けて PyPI から fescape を
インストールします（例は MACE）。

```bash
pip install "openmm[cuda13]>=8.6.1"
pip install "fescape[md,mace]"
```

gpu4pyscf の DFT には extra の `qm-cuda13`（CUDA 12 の環境では `qm-cuda12`）を使います。例：
`pip install "fescape[md,qm-cuda13]"`。

PyPI の OpenMM 8.6.1 の Linux 版は glibc 2.34 以上（Ubuntu 22.04・RHEL 9 以降）が必要です。RHEL 8 など古いシステムでは、
先に conda-forge から OpenMM を入れ、その後 pip で fescape を入れてください。

```bash
conda create -n fescape -c conda-forge python=3.12 "openmm>=8.6.1" cuda-version=12.9 pip
conda activate fescape
pip install "fescape[md,mace]"   # gpu4pyscf: "fescape[md,qm-cuda12]"
```

環境のファイルは、現在の PyTorch の GPU 版に合わせて OpenMM の CUDA 13 の plugin を選びます。
NVIDIA のドライバがこれに対応していることを確認してください。CPU で使う場合は
`pip install ".[md]"` を使い、対応する別の版の CUDA を使う場合は、それに合う OpenMM の CUDA extra をインストールしてください。
extra を付けない OpenMM の wheel には、OpenCL・CPU・Reference の platform が入っています。選んだ platform は
`python -m openmm.testInstallation` で確認してください。

Linux の GPU 環境では、OpenMM を起動する前に、pip でインストールした CUDA のコンパイラのライブラリを読み込めるようにしてください。

```bash
export LD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m openmm.testInstallation
```

## 使い方

```bash
fescape init -o system.yaml       # write a template config (shows reaction_path / committor blocks)
# edit system.yaml: topology/reactant/product, ml_region, cvs, md/engine/...

fescape string   -c system.yaml   # MM prep -> SMwST -> umbrella/MBAR -> PMF + TS
fescape umbrella -c system.yaml   # MM prep -> umbrella along your fixed reaction coordinate -> PMF + TS
fescape ts       -c system.yaml   # assess candidate TS ensembles (alias: fescape committor)

fescape status -c system.yaml     # per-stage completion (fingerprint-aware: stale stages read pending)
fescape run -c system.yaml        # same as fescape string; umbrella and ts are separate commands
```

FES を計算するコマンドは、**中断後に再開でき**、**冪等**です。stage を再実行するのは、出力が無いときか、
fingerprint（その stage に関わる設定・入力・上流の stage）が変わったときだけです。このため、
`fes.window_steps`、CV、端点、topology のいずれかを編集すると、その stage と下流のすべての stage が無効になります。
MM による準備を共有する、もう一方の FES の手法と committor も無効になります。stage ごとのコマンド
（`fescape minimize/equilibrate/release/swarm`）は 1 つの stage を実行し、`--force` を付けない限り冪等です。

スケジューラの array ジョブでは、どちらの手法も、逐次の準備 1 回、0 から番号を振った互いに独立な window の
タスク、集計 1 回に分けます。`string` では、準備に SMwST による経路の最適化が含まれます。

```bash
fescape umbrella -c system.yaml -w run --phase prepare
fescape umbrella -c system.yaml -w run --phase window --window "$WINDOW_INDEX"
fescape umbrella -c system.yaml -w run --phase collect

fescape string -c system.yaml -w run --phase prepare
fescape string -c system.yaml -w run --phase window --window "$WINDOW_INDEX"
fescape string -c system.yaml -w run --phase collect
```

各タスクには、`CUDA_VISIBLE_DEVICES` か `NVIDIA_VISIBLE_DEVICES` を通して、スケジューラから見える GPU を
ちょうど 1 枚割り当ててください。`fes.max_workers: 1` とし、`fes.gpu_ids` は省いてください（または、見えている
論理デバイスの `[0]` を設定します）。window は、指定した step の計算と出力をすべて終えた後にだけ、準備の世代に
対応した完了の印を書き出します。この印には、その window の力・平衡化・記録間隔の設定の fingerprint も
含まれます。このため、1 つの番号の `window_steps_by_index` を変えると、その window だけが無効になり、
準備と影響を受けない window は残ります。本計算に共通の設定を変えると、影響を受けるすべての印が無効になります。
集計では、欠けた出力、古い出力、途中までの出力を受け付けません。`n_bins_s` のような解析だけの設定では、
採取済みのサンプルを再利用します。1 ノードで full を実行する場合は、代わりに `fes.max_workers > 1` とすると、
本計算の window を見えている GPU に分散できます。

### 出力

各 stage は設定ファイルと同じ場所に出力します。主な結果は **PMF の障壁**で、
`[string]/[umbrella] PMF barrier = X kcal/mol` と表示されます（`fes.npz` にも保存されます）。出力物は次のとおりです。

| パス | 内容 |
|---|---|
| `a_min/`、`b_eq/`、`c_release/` | MM による準備後の端点の構造（`{R,P}/…rst7`）。`md.preparation: input` では準備済みの入力をコピーします |
| `d_swarm/`（string）・`d_umbrella/`（umbrella） | `fes.npz`（PMF の `F_s`、`dF_s`、CV の格子、MBAR の診断）、`string_final.npy`、`pmf.png`/`fes_2d.png`、`sampling.md`、`engine.json`（確定したモデルと設定）、`record_stride > 0` のときの `<method>.nc`/`.npz` の記録、候補構造の `ts.rst7`（障壁が 1 つ）または `ts_1.rst7, ts_2.rst7 …`（多段階）と `ts_meta.json`。string では `convergence.png` と `smwst/` が、umbrella では `seed_diagnostics.npz` が加わります |
| `d_committor/`（`ts`） | `plan.json`（選んだ構造と shooting の計算量。`--dry-run` でも出力）、`committor.json`、`committor.md`、`committor_<method>_<ts>.png`、`checkpoints/` |
| `.fescape/manifest.json` | `status` が使う stage の fingerprint |

`fescape status -c system.yaml` は stage ごとの完了状況を表示します。雛形の既定値は本計算の規模です。

| stage | MD の最大 step 数 | 0.5 fs での合計時間 |
|---|---:|---:|
| string の swarm | `60 × 16 × (2000 + 20 × (2000 + 20)) = 40,704,000` | 20.35 ns |
| 中心を固定した umbrella の window | `16 × (20,000 + 200,000) = 3,520,000` | 1.76 ns |

string の初期構造の準備で `16 × (2000 + 2000) = 64,000` step（0.032 ns）が加わります。
どちらの手法も開始時に MD の step 数の計画を表示し、string の stage は早く収束すれば早く終わります。
動作の確認には、`smwst.n_iterations`、`swarm.*`、`fes.window_steps` を明示的に減らしてください。
収束は、`sampling.md` のサンプルの分布範囲とブロック推定で確認してください。

### 設定（`system.yaml`）

| キー | 意味 |
|---|---|
| `topology` / `reactant` / `product` | MD をすぐ実行できる `parm7` と、2 つの端点の `rst7`（同じ topology） |
| `ml_region` | 反応する領域（MLIP か DFT で扱う）。MM のみの `mm` の計算では省きます。0 から始まる原子番号のリストか、selector（`{amber_mask}` / `{residues}` / `{ligand: true}`（基質） / `{resname: [...]}` / `{within: X, of: <selector>}`（ポケット） / `{model_pdb: ml.pdb}`）で指定します。`exclude_backbone: true` を加えると側鎖だけを残します。下の **ML 領域** を参照してください |
| `cvs` | 集団変数（`distance` / `distance_difference` / `torsion`） |
| `restraint_force_k` | string/swarm と、有限温度での初期構造の準備に使う拘束（単位は CV の単位の 2 乗あたりの kcal/mol） |
| `md.*` | MM による準備：`minimize` / `equilibrate`（NVT→NPT、拘束を段階的に弱める） / `release` |
| `md.freeze_ml_region` | MM による準備の**全体**で反応する領域を固定し（質量 0）、溶媒だけを緩和させます（既定は `true`）。固定しないと、MM だけの準備で、まだ形成されていない結合の原子間距離が MM の平衡長まで縮みます。`false` では、代わりに `md.ml_restraint_k` の弱い拘束を使います |
| `md.restraints` | MM による準備中の任意の距離拘束：`[{atoms: [i,j], k, r0?}]`。`r0` の既定値は、各端点の入力での距離です |
| `engine` | `mlip`（`mace`\|`uma`\|`orb`\|`dft`\|`mm`）、`method`（`oniom`\|`qmmm`）、`embedding`（`auto`\|`mechanical`\|`electrostatic`）、`ml_model`、`charge`/`spin`（ML 領域の合計）、`precision`、`mlip_compile`、`mace_cueq`、`uma_nitro`、`md_precision`、`platform`、`temperature_K`、`dft`（gpu4pyscf の設定）。下の **バックエンド** と **gpu4pyscf による QM** を参照してください |
| `engine.constraints` / `engine.rigid_water` | ML/MM の本計算の既定は `constraints: None` と `rigid_water: auto`（ML/MM と ML では `false`）で、既定の時間刻み 0.5 fs ではすべての水が柔軟です。`auto` は、MM のみの計算では剛体の水を使います。明示した値はそのとおりに使われ、`engine.json` に記録され、ML/MM では警告が出ます。MM による端点の準備（`md.*`）は、既定で SHAKE と剛体の水を使い、時間刻みは 2 fs です。以前の既定（剛体の水）で採取した string/umbrella の結果は、新しい既定で shooting する前に計算し直す必要があります |
| `swarm.initialize_method` | 初期構造の準備の方法。既定は `steered_md` で、`minimize` を明示して選ぶこともできます |
| `swarm.equil_steps` / `n_swarm` | 開始構造ごとに行う拘束つき平衡化の step 数と、image ごとの軌跡の数。各軌跡では拘束を外す前にそれぞれの開始構造を平衡化するので、拘束つきの step は 1 反復・1 image あたり合計 `(n_swarm + 1) * equil_steps` になります |
| `swarm.steer_steps` / `steer_stages` | 初期構造を window の中心ちょうどで平衡化する前に、有限温度で目標値を段階的に動かす設定 |
| `swarm.seed_check_stride` / `seed_max_spacing_fraction` | 到達した CV を測る間隔と、目標値に対する誤差の上限（その位置での window 間隔に対する割合） |
| `fes.window_force` | 本計算の umbrella で使う力の定数。初期構造の準備の値とは別に決めます |
| `fes.window_force_by_index` | window ごとにバイアスを上書きする任意の設定 `{window_index: scalar_or_CV_vector}`。サンプリングと MBAR で共通に使います |
| `fes.window_steps_by_index` | サンプルの足りない window だけを延長するための任意の上書き `{window_index: steps}` |
| `fes.decorrelate` / `min_effective_samples` | 平衡化の区間を除いて相関のあるサンプルを間引き、window ごとに独立なサンプルが十分あることを求めます |
| `fes.min_neighbor_overlap` | MBAR の重なりの行列で隣り合う window の対（第 1 非対角成分）について、両方向の重なりに求める最小値 |
| `fes.require_internal_maximum` | 各反応 segment の PMF が、サンプリングした終端に達する前に極大を持つことを求めます |
| `smwst` / `swarm` / `fes` | その他の string 法・swarm・umbrella/MBAR のサンプリングのパラメータ |
| `reaction_path.segments` | `umbrella`：CV 空間の固定した経路（`from_cv`/`to_cv`/`n_windows`） |
| `intermediates` | `string`：初期経路が通る構造（任意、同じ topology） |
| `committor.basin_R/basin_P` | `ts`：CV 空間での basin の判定条件と `n_shots` / `n_shot_points` / `max_steps` |

`engine`/`smwst`/`swarm`/`fes` の各 block は計算エンジンのパラメータで、`md.*`、`reaction_path`、
`committor`、`intermediates` は fescape のパラメータです。MBAR の解析の温度は `engine.temperature_K` に従います。
バイアスは、距離と距離の差の CV では `0.5 k (q - q0)^2`（k の単位は kcal/mol/Å²）、ねじれ角では
`k (1 - cos(θ - θ0))`（k の単位は kcal/mol、極小での曲率は k）です。MBAR も同じ式を使います。

### バックエンド

ML のバックエンドはどれも、エネルギーと力を返す ASE の calculator として作られ、fescape 独自の、step ごとに評価する
`openmm.PythonForce` を通して、OpenMM の周期箱の中で動きます。モデルはどれも **OMol25 を対象範囲とする**基盤 MLIP なので、
電荷を持つ活性部位（例：−2 の chorismate や +1 の SAM）も*対象範囲内*です。`engine.charge`/`engine.spin`
には ML 領域の全電荷とスピン多重度を設定してください（モデルは step ごとに `atoms.info` からこれらを読みます）。

既定の `method: oniom, embedding: mechanical` は、MM の項を式の上で打ち消して評価するため、減算型の ONIOM を
そのまま計算したときに生じる大きな中間の力 `MM(real) − MM(model)` を避けられます。`method: qmmm` では、上流の
link-H による mechanical embedding を使えます。どちらも fixed と scaled の link に対応します。MLIP は
mechanical embedding を使い、`mlip: dft` では electrostatic embedding も使えます（**gpu4pyscf による QM** を参照）。

| `mlip` | ライブラリ | 既定の `ml_model`（選択可能なモデル） | 既定の `precision` |
|---|---|---|---|
| `mace` | mace-torch | `MACE-OMOL-0`（ほかに `off:small…`、`mp:medium`、手元の `.model`） | `fp32` |
| `uma`（既定） | fairchem-core | `uma-s-1p2`（ほかに `uma-s-1p1`、`uma-m-1p1`）。HuggingFace の token が必要 | `fp32` |
| `orb` | orb-models | `orb_v3_conservative_omol`（conservative のモデルのみ） | `fp32` |
| `dft` | gpu4pyscf | `wb97m-v/def2-svp`（任意の `汎関数/基底`） | `fp64` |
| `mm` | —（MM のみ） | — | — |

`engine.mlip` を省くと、fescape は `uma`（`uma-s-1p2`）を使います。

- **`precision`**（MLIP のモデルの精度）：`auto` \| `fp32` \| `fp64`。**`auto` はどの MLIP でも `fp32` です**（`dft` は `fp64` で計算します）。
  step ごとの計算時間の大半は MLIP の順伝播が占めます（PythonForce の受け渡しと MM の箱の計算は 1 step の約 5–9 %）。
  **fp32 の順伝播は fp64 より約 1.6 倍（MACE-OMOL）から 2.3 倍（ORB）速く**、力の誤差は最大の力に対して 0.002 %（MACE）と
  0.045 %（ORB）です。fescape は有限差分による Hessian を計算しないので、MD の既定は fp32 です。より高い精度の順伝播には
  `engine.precision: fp64` を設定してください。どちらの場合も **`engine.md_precision: auto`（= double）のままにしてください**。
  モデルの精度と OpenMM の積分の精度は互いに独立で、倍精度の積分は ML/MM の MD で NaN が出るのを防ぎます。
- **`md_precision`**（OpenMM の *platform* の精度。モデルの精度とは別）：`auto` \| `double` \|
  `mixed` \| `single`。`auto` は、ML/MM の計算では `double`（mixed と single の精度では ML/MM の MD で NaN が出ます）、
  MM のみの `mm` の計算では `mixed` です。
- **MLIP の kernel**（モデルの精度は同じ）：`mace_cueq: auto` は、`cuequivariance-torch` とその CUDA の演算が入っていれば、
  CUDA 上の MACE に NVIDIA cuEquivariance の kernel を使います（`mace` の extra で入ります）。`true` はそれらを必須にし、
  `false` は使いません。UMA は mixture-of-linear-experts の重みを統合し、activation checkpointing を使わずに動きます。
  `uma_nitro: true` は `ml_model: uma-s-1p2p1` に FAIR-Chem の Nitro の kernel を使います。Nitro は TF32 の行列積を使うため、
  `uma_nitro` の既定は off です。水中の 151 原子の ML 領域（RTX A4000）では、fp32 の ML/MM の 1 step が fescape 0.1.0 と
  比べて、MACE-OMOL で 177 ms から 69 ms、UMA で 122 ms から 54 ms になり、ML の力の差は 6×10⁻⁶ eV/Å 以内です。
  Nitro を使うと UMA の 1 step は 54 ms から 36 ms になり、力の差は最大 6×10⁻⁴ eV/Å です。
- **`mlip: mm`** は箱の全体を AMBER（MM）で計算します。ML 領域も ML の環境も不要で、ML 領域を置くには大きすぎる系や、
  CV に沿った配座だけの自由エネルギーに使います。MM の topology は固定なので、`mm` の計算では**結合の形成も切断もできません**。

### gpu4pyscf による QM

`engine.mlip: dft` は、MLIP の代わりに CUDA の GPU 上で gpu4pyscf の密度汎関数理論（DFT）を使います。
`engine.mode: ml` で QM-only、`mode: mlmm` で QM/MM の MD になり、`ml_region`、`charge`、`spin`、link-H の境界は
MLIP と同じように働きます。`engine.ml_model` には計算レベルを `汎関数/基底`（既定 `wb97m-v/def2-svp`）の形で書き、
スピン多重度が 1 より大きいときは非制限 Kohn–Sham 法を使います。

QM/MM の既定は **electrostatic embedding**（`embedding: auto`）です。QM の電子密度と原子核は、gpu4pyscf の Ewald 和による
QM/MM（[Li and Chan, *J. Chem. Theory Comput.* 2025](https://doi.org/10.1021/acs.jctc.4c01698)）で周期箱のすべての MM 電荷と
相互作用します。MM の NonbondedForce には、QM–MM の Lennard-Jones 項と MM–MM のすべての項が残ります。QM 原子は MM の電荷を
持たず、QM 領域と結合した MM 原子は、その電荷を同じ残基の結合相手の MM 原子へ等分して渡します。`embedding: mechanical`
では、MLIP と同じく、QM の計算に MM の電荷を入れません。どちらの embedding でも、結合項は `method`（`oniom` または `qmmm`）に従います。

箱が無い場合、QM-only の MD は孤立した分子・クラスタを扱います。周りに連続誘電体の溶媒を置くこともでき、
`dft: {solvent: water}` で SMD、`solvent_model: pcm` で溶媒の誘電率を使う C-PCM になります。QM/MM（溶媒は MM の水）と
周期系では `solvent` を指定できません。

箱がある場合、QM-only の MD は Γ 点の周期 DFT になり、`ml_model` の指定が必須です。gpu4pyscf 1.9.3 には、周期系での
VV10（ωB97M-V などの非局所相関）と分散補正（`-d3bj`、`-d4`）の勾配が無いため、`ml_model` を省いた場合と、これらを含む
汎関数を指定した場合は、fescape が止まります。GGA・meta-GGA・混成汎関数と HF は使えます。基底には GTH の基底と
擬ポテンシャルを使ってください（例：`ml_model: pbe/gth-dzvp` と `dft: {pseudo: gth-pbe}`）。def2-SVP のような全電子の基底では、
水 2 分子でも GPU のメモリ（16 GB）が不足しました。既定の `density_fit: auto` では、厳密な交換を含まない汎関数は multigrid で
積分し、HF と混成汎関数は密度近似を使います。7.5 Å の箱に入れた水 11 分子では、RTX 5080 で 1 回のエネルギーと力の計算に
PBE で 2.4 秒、PBE0 で 240 秒かかりました。

```yaml
engine:
  mode: mlmm
  mlip: dft
  ml_model: wb97m-v/def2-svp
  charge: 0
  spin: 1
  dft:                       # optional; defaults shown
    density_fit: auto        # on; for a periodic cell, see above
    conv_tol: 1.0e-10        # Hartree
    conv_tol_grad: 1.0e-6
    dm_extrapolation: aspc   # initial density from the previous four steps | previous | none
    mm_charges: gaussian     # Gaussian MM charges with covalent-radius widths | point
    rcut_hcore_ang: auto     # exact MM potential radius; auto = QM radius + 10 Å (≥ 12 Å)
```

SCF と Ewald 和の既定は Li and Chan（2025）に合わせています。QM 領域の周期像はどれも、QM の中心から `rcut_hcore_ang` より
遠くにある必要があり、近い場合は fescape がメッセージを出して止まります。外挿した密度からも新しい初期密度からも SCF が
収束しない場合も、計算を止めます。

### ML 領域

`ml_region` は MLIP か DFT で扱う原子の集合です。0 から始まる番号を明示するか、selector を与えて、fescape に topology と
端点の構造から原子を決めさせます（各端点の結果の和集合を並べ替えて固定します）。

| `ml_region` | 選ばれる原子 |
|---|---|
| `[12, 13, 40, ...]` | 0 から始まる番号で指定した原子 |
| `{amber_mask: ":352"}` / `{residues: [8, 9]}` | ParmEd の mask / 1 から始まる**通し番号**での残基の位置 |
| `{ligand: true}` | 基質：標準アミノ酸・イオン・水のいずれでもないすべての残基 |
| `{resname: [SAM, GPP]}` | 残基名で指定した残基 |
| `{within: 3.0, of: {ligand: true}}` | 中心から 3 Å 以内に原子を 1 つでも持つ残基の全体（`of` は上のいずれかの selector。既定は `{ligand: true}`） |
| `{model_pdb: ml.pdb}` | 切り出した ML 領域の PDB の原子に、反応物での座標の近さで対応づけた原子 |

**`exclude_backbone: true`** を加えると、タンパク質の主鎖の原子を除き、側鎖だけを ML にします（PRO・HYP は
環を残します）。このとき、タンパク質の切断箇所は、極性のあるペプチドの C–N 結合から **Cα–Cβ** の C–C 結合に移り、
ML のポテンシャルのために **link-H** でキャップされます（既定は fixed で、scaled も選べます。力は実在する両方の
親原子に伝えられます）。`engine.charge`/`spin` は、各 link-H を**含めた** ML 領域の値です（link-H 1 つにつき電子が
1 つ加わるため、切断の数が奇数だとスピン多重度の偶奇が変わります。読み込み時に確認します）。境界の結合は確認され、
C–C 以外の切断では**警告**が出て（計算は進みますが、QM/MM の慣行としては劣ります）、H との結合の切断は**エラー**になります。
MM の仮想サイトを含む ML 領域の指定は CLI が受け付けません。MM 領域の仮想サイトには引き続き対応します。

### GPU・ドライバ・CPU ごとの実行

デバイスは MM の箱（OpenMM）と MLIP（torch）で**それぞれ独立に**選ばれるため、同じ GPU 上で、箱を OpenMM の OpenCL の
platform で、MLIP を torch の CUDA で計算できます。`engine.platform: auto`（既定）は CUDA → OpenCL → CPU の順に試し、
それぞれで**力を 1 回評価して確認します**。このため、ドライバが CUDA toolkit より古い GPU（OpenMM の
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`。context の作成時ではなく、最初の kernel の起動時に現れます）でも、異常終了せずに
自動で OpenCL に切り替わります。この確認は力だけを評価します。OpenMM のエネルギー最小化は別の kernel module を
読み込むため、古いドライバのノードの一部では、確認に通った後でも MM による準備の `minimize` が PTX のエラーで
失敗することがあります。そのようなノードでは `engine.platform: OpenCL` を設定してください。OpenCL はデバイスごとに
kernel をコンパイルするため、PTX の版の問題は起きません。

| ノード | GPU・ドライバ | OpenMM の platform | `engine` |
|---|---|---|---|
| 新しいドライバの GPU | ドライバが `openmm[cuda13]` でインストールした CUDA 13 の runtime に対応 | CUDA | `platform: auto` |
| 古いドライバの GPU | ドライバが CUDA 13 の runtime より古い（例：CUDA 12 のドライバ）。`CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | OpenCL | **`platform: OpenCL` に固定**（自動の切り替えでは minimize の kernel の失敗を拾えないことがあります）。`md_precision: auto`（= double） |
| Blackwell（sm 120） | 対応する CUDA のドライバと、sm_120 の kernel を含む torch（無いと "no kernel image" になり、fescape が警告します） | CUDA | `platform: auto` |
| GPU なし・ノート PC | — | CPU | 既定で CPU になります。GPU のある機械で CPU を強制するには `engine: {platform: CPU, device: cpu}` を設定します |

[NVIDIA のドライバと runtime の互換性の要件](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)と、
インストールした runtime を確認してください。PTX の kernel の要件は、minor version の互換性の要件より厳しいことがあります。

stage が中断した場合（例：一時的な OpenCL の異常終了）は、同じコマンドをもう一度実行してください。fingerprint の
manifest により、完了した stage は飛ばされます。

MLIP の MD は、選んだデバイスで動きます。MBAR/PMF は既定で CPU を使います（`fes.mbar_device: auto`）。解く問題が小さく、
最後の集計で CUDA のドライバや MLIP の VRAM の取り合いを避けられるためです。`fes.mbar_device: gpu` は、動作を確認した
CUDA/JAX の環境でだけ設定してください。この設定では、XLA のメモリの事前確保を無効にします。

MBAR の最終処理は、確認に通らないと結果を書きません。相関を除いたサンプルが少なすぎる window がある場合、
隣り合う window の重なりが、どちらか一方の方向でもしきい値を下回る場合、サンプルのある PMF の内側に欠けがある場合、
指定した反応 segment の PMF がまだ端で最大になっている場合には、`fes.npz` も TS の出力も書きません。
失敗した window か経路を延長または細分してから、もう一度集計してください。障壁を得るためにこれらの確認を緩めないでください。

## モデルの切り替え

| `engine.mode` | Hamiltonian | 入力 |
|---|---|---|
| `mm` | PME を用いた AMBER の力場 | パラメータの topology と、周期箱の情報を含む座標 |
| `ml` | すべての実在する原子を扱う ML の calculator（現在の周期セルを渡す）。`mlip: dft` では QM のみ | PDB/mmCIF、または topology と座標。全電荷を明示 |
| `mlmm` | 選んだ原子が変わらない ML の部分集合を AMBER/PME に埋め込む mechanical embedding。`mlip: dft` では electrostatic embedding の QM/MM | パラメータの topology、座標、`ml_region` |

`mode: auto` は、`mlip: mm` では MM を、それ以外では ML/MM を選びます。ML のみの計算では、MM の非結合項、
MM の拘束、MM の仮想サイトを加えません。extra point の粒子を含む入力は、ML のみを選ぶ前に、その粒子を実在する原子に
変換し、CV の番号もそれに合わせる必要があります。

ML/MM では、`method: oniom`（既定）と `method: qmmm` のどちらも、
`link_mode: fixed`（既定）と `link_mode: scaled` に対応します。
fixed の配置は上流の ML–H 距離を保ち、scaled の配置は ML–MM の変位に一定の比を掛けて使います。link に対応した
開発版の OpenMM-ML の環境では OpenMM-ML 自身の link site の構築を使い、安定版の OpenMM-ML の環境では、同梱した上流の
backport を使います。どちらのモードも、キャップの配置と力の伝達に OpenMM の仮想サイトを使います。
`oniom` は境界をまたぐ MM の結合項をすべて残し、`qmmm` は上流のキャップに基づく除去の規則を使います。
境界と周期境界の扱いは [DESIGN.md](https://github.com/t-0hmura/fescape/blob/master/docs/DESIGN.md) で説明しています。

空間の CV、バイアスの力、幾何学的な選択は、シミュレーションのセルを使います。結合でつながった分子は
MM の評価の前に周期境界で切れないようにつなぎ直し、孤立した ML の成分は同じ周期イメージにそろえます。周期境界の ML には、
評価のたびに現在のセルを渡します。分子の周期イメージをそろえても、通常の MM 結合力の flag は変わりません。

```yaml
engine:
  mode: mlmm
  method: oniom           # oniom | qmmm
  link_mode: fixed        # fixed | scaled
```

`qmmm` の scaled の配置は、版を固定した上流の半径表から求めた `g = (R_ML + R_H)/(R_ML + R_MM)` を使い、
`r_H = (1-g) r_ML + g r_MM` とします。OpenMM は同じ重みで力を伝えます。`oniom` は、同じ scaled の仮想サイトの実装に
ASE の共有結合半径を組み合わせて使います。fixed の距離には、どちらのモードでも上流の半径表を使い、親原子が炭素のとき
既定の C–H 距離は 1.07 Å です。選んだモードと、link ごとの距離・倍率は、計算の来歴に記録されます。
低レベルの MM のモデルには link H は含まれず、キャップのパラメータも必要ありません。

`engine.ensemble` で `nvt`（既定）か `npt` を選びます。NPT では OpenMM の Monte Carlo barostat を使います。
反応を扱う ML の MD の既定は、時間刻み 0.5 fs、Langevin の摩擦係数 1 ps⁻¹ です。時間刻みとアンサンブルは、
選んだポテンシャルと系に対して検証してください。

ML のみのサンプリングでは、`md.preparation: auto` は MM による準備をせずに準備済みの端点を読み込みます。
ML でエネルギー最小化と平衡化をするには `fescape md` を使ってください。MM と ML/MM の既定は MM による端点の準備で、
その準備中に反応する領域を固定するのは ML/MM だけです。`md.preparation: input` は、どのモードでも準備済みの端点を受け付けます。

```yaml
reactant: solvated.pdb
engine:
  mode: ml
  mlip: uma
  ml_model: uma-s-1p2
  charge: 0                 # complete-system integer charge
  spin: 1                   # spin multiplicity
  ensemble: nvt
  timestep_fs: 0.5
```

```bash
fescape md -c md.yaml -w md_run --steps 10000 --minimize
```

`md` は product と CV を省いても動き、軌跡、最後の restart ファイル、モデルの来歴を書き出します。
FES のコマンドには端点と CV が必要です。出力する座標の原子の並びは入力と同じで、link-H の仮想サイトは
OpenMM の内部だけで使われます。

## 障壁と遷移状態の解釈

PMF の極大は、指定した CV への射影とアンサンブルでの**候補**です。勾配が string の接線にそろうことは
経路の条件であり、遷移状態の判定ではありません。SMwST は、image の移動量による収束と、接線に垂直な方向のずれを
別々に報告します。swarm がすべて棄却された場合は、収束を示せません。

committor の shooting では、候補のフレームの座標とセルを復元し、CV のバイアスを外し、速度を再びサンプリングします。
報告には、構造ごとの確率とその不確かさ、打ち切り、構造の間のばらつきを含めてください。全体の平均が 0.5 に近いことも、
区間が 0.5 を含むことも、それだけでは遷移状態のアンサンブルであることを示しません。

酵素全体を扱った [Gao らの eSEN-omol の研究](https://arxiv.org/html/2609.09293v1)は、ML のみの周期境界での
サンプリングと、window ごとのバイアスの強さを採り入れるきっかけになりました。この研究は umbrella/BayesWHAM と
enhanced sampling を使い、committor による検証は行っていません。FEScape は、相関を考慮した MBAR と重なりの確認を残しています。

## ライセンス

FEScape は MIT License の下で配布されます。OpenMM-ML の backport には、上流のライセンスと[出典の記録](https://github.com/t-0hmura/fescape/blob/master/src/fescape/_vendor/openmmml/PROVENANCE.md)を残しています。
