# fly_gsplat

用 3 或 4 相机高速录像，经逐帧 3D 高斯重建，得到果蝇的飞行运动学角度。

**交付物是角度**：身体 yaw / pitch / roll，左右翅 φ（stroke）/ θ（deviation）/ η（pitch）。
点云只是中间产物。所有角度都由本流程从高斯得到（不与旧 MATLAB 外壳流程混用）。当前的研究重点是 η。

## 流程

```
原始数据 ──► 1 dataset ──► 2 train ─┬─► 3 gaussians ──► 4 segment ──► 5 kinematics (plate) ──► angles.csv   --method plate
(sparse.mat,   图像+相机+hull  splat.ply│  物理单位高斯表    body/wing 标签
 easyWand.mat)                         │  (轮廓清理，标 if_keep)
                                       └───────────────────────────► 5 kinematics (ffnet) ──► angles.csv   默认（3、4 相机）
```

v2（tag `fly-gsplat-v2`）：第 5 步默认 ffnet，网络直接读第 2 步的高斯（1/2 分辨率，参数组 `ratio3_sh0_dense_ds1`），不需要第 3、4 步；
权重按相机数选：4 台 `data/models/ffnet_v2.pt`，3 台 `data/models/ffnet_g2_3cam.pt`（第二代，2026-12-29 合入；此前 3 相机用平板法）。
平板法（第 3–5 步，即 v1）保留为 `--method plate`。两者共用同一套角度定义和平滑；拍动平面固定在体系里（见第 5 节）。

| # | 模块 | 粒度 | 输入 | 输出 |
|---|---|---|---|---|
| 1 | `dataset/` | 逐帧 | `Camera{1-4}_sparse.mat`、`calibration_easyWandData.mat` | `f####/images/*.png`、`f####/transforms.json`、`f####/init_points.ply` |
| 2 | `train/` | 逐帧（2 个 GPU 并行） | `f####/` | `splat.ply`、`dataparser_transforms.json` |
| 3 | `gaussians/` | 逐帧 | `splat.ply` + `dataparser_transforms.json`，另读第 1 步的图像和 `transforms.json`（轮廓清理） | `gaussian_features_f####.csv` 和 `_marked.csv`（多一列 `if_keep`，默认全保留） |
| 4 | `segment/` | **整段** | 一段连续帧的 `_marked.csv` | `gaussian_features_f####_labeled.csv` |
| 5 | `kinematics/` | **整段** | plate：一段连续帧的 `_labeled.csv`（另读同目录 `splat.ply`）；ffnet：一段连续帧的 `splat.ply` + 权重 `data/models/ffnet_v2.pt`（4 相机）/ `ffnet_g2_3cam.pt`（3 相机） | `kinematics/angles.csv`（+ `angles.meta.json`；ffnet 另有 `angles.gauss.npz`） |

横跨各模块的部分：`eval/viz/`（任意阶段的输出都能直接查看）、`eval/`（合成数据 GT 打分，**尚未实现**）、`utils/`（公共函数：`camera.py` 相机换算、`geometry.py` 几何原语、`pointcloud.py` kNN 连通分量）。


## 输入输出总览

一段视频（例：`ctrl_009` 第 003 段，帧 425–904）从原始数据到角度，盘上依次出现这些文件（`<run>` = 训练配置里的 `name`）：

```
/mnt/x/.../Expr_009_mov_003/Camera{1..4}_003_sparse.mat     原始稀疏录像（NAS，只读）
data/ctrl_009/003/calibration_easyWandData.mat              easyWand 标定（只读）
│
├─ 1 dataset ─────────────────────────────────────────────────────────────────────────────
│  data/ctrl_009/003/f####/images/P{f}CAM{1..4}.png        sparse_to_images   白底整幅灰度图
│  data/ctrl_009/003/f####/transforms.json                 make_transforms    4 台相机（nerfstudio 格式）
│  data/ctrl_009/003/f####/init_points.ply                 make_hull          可视外壳点云（训练初始化）
│
├─ 2 train ───────────────────────────────────────────────────────────────────────────────
│  outputs/ctrl_009/<run>/train_meta.json                  参数组、迭代数、data_dir（viz 靠它找回第 1 步的图像）
│  outputs/ctrl_009/<run>/_progress/*.jsonl, train_summary.json
│  outputs/ctrl_009/<run>/<param_set>/f####/splatfacto/<时间戳>/
│      splat.ply  dataparser_transforms.json  config.yml   nerfstudio 归一化空间里的高斯
│
├─ 3 gaussians（写在同一个 <时间戳>/ 目录里）─────────────────────────────────────────────
│      gaussian_features_f####.csv                         每个高斯一行，标定坐标系，米
│      gaussian_features_f####_marked.csv                  + if_keep（轮廓清理后）
│
├─ 4 segment（同上目录）──────────────────────────────────────────────────────────────────
│      gaussian_features_f####_labeled.csv                 + part_label ∈ {body, wing_L, wing_R}, confidence
│
└─ 5 kinematics ─────────────────────────────────────────────────────────────────────────
   outputs/ctrl_009/<run>/kinematics/angles.csv            每帧一行：yaw/pitch/roll、φ/θ/η（L/R）原始值和 *_smooth、诊断列、status

查看：eval.viz.export 把 <run> 打包到 outputs/viz/<run>/gsplat/，eval.viz.view 在浏览器里看点云、标签、相机叠图和角度曲线。
```

**每一步读什么、写什么**

| 步 | 读 | 写 | 必填参数 | 逐帧 / 整段 |
|---|---|---|---|---|
| 1a `dataset.sparse_to_images` | `Camera*_sparse.mat`、标定（取图像尺寸） | `f####/images/` | `--sparse --calib --out --frames a-b` | 逐帧 |
| 1b `dataset.make_transforms` | 标定 | `f####/transforms.json` | `--calib --out` | 逐帧（各帧相同） |
| 1c `dataset.make_hull` | 图像 + `transforms.json` | `f####/init_points.ply` | `--data` | 逐帧 |
| 2 `train.run` | 第 1 步的 `f####/` 全部三样 | `splat.ply` 等 | `--config`（配置里写 `frames`） | 逐帧，多 GPU |
| 3 `gaussians.run` | `splat.ply` + `dataparser_transforms.json`；另读第 1 步的 `f####/images/` 和 `transforms.json`（轮廓清理） | `_features.csv`、`_marked.csv` | `--run --data` | 逐帧 |
| 4 `segment.run` | 一段连续帧的 `_marked.csv`（≥20 帧，正常 ≥73 帧） | `_labeled.csv` | `--run --fps` | **整段** |
| 5 `kinematics.run` | plate：一段连续帧的 `_labeled.csv` + 同目录 `splat.ply` + `dataparser_transforms.json`；ffnet：`splat.ply` + `dataparser_transforms.json` + 权重 | `kinematics/angles.csv`（`--out-name` 可改名）+ `angles.meta.json`（ffnet 另有 `angles.gauss.npz`） | `--run --up --fps`（可选 `--method {auto,plate,ffnet}`，默认 auto；`--wing-qc {strict,off}`，默认 strict，只对 plate） | **整段** |

**贯穿各步的约定**

- 帧范围一律写成 `a-b` / `{start, end}`，含 a 不含 b。帧号就是 sparse 录像里的帧号，文件名 `f####` 补零到 4 位。
- 坐标：第 1–4 步都在 easyWand 标定坐标系（米）。真实 4 相机装置里 **−z 朝上**，合成数据 +z 朝上；第 5 步用 `--up` 转到 +z 朝上的实验室坐标系再算角度。
- 帧率：真实 4 相机 16000 fps，合成数据 5000 fps，必须显式传（第 4 步按它换算累积窗口和阈值）。
- 后面的步骤只增加列、不删行：`_features` → `_marked`（+if_keep）→ `_labeled`（+part_label, confidence），行号和 `splat.ply` 里的高斯一一对应。
- 失败的处理：第 4 步某帧失败会删掉该帧旧的 `_labeled.csv`；第 5 步失败帧角度为 NaN、原因写在 `status`。
- 训练不是确定性的：同一帧重训，点云中心差约 0.06 mm，单帧角度可差到几度到几十度（roll、η 最明显）。比较两版第 3–5 步时要用同一次训练的结果。


---

## 1. dataset — 预处理 + 相机 + 外壳

四个脚本（0 先选窗，之后三个），按依赖关系依次运行（`--frames a-b` 含 a 不含 b，与 train 配置一致）：

| 脚本 | 输入 | 输出 |
|---|---|---|
| `select_window.py` (0) | `--sparse <单段目录 或 含多段的 Sparse 根目录> --fps`（根目录递归找 `Expr_*_mov_*`；可加 `--only 5,14` 限定段）、`--out windows.csv` | 每段一行 CSV（3 相机时 `cam4_runs` 留空）：`mov, n_frames, n_cams, cam1..4_runs, intersection_runs, frames_start, frames_end, status`（`ok` / `no_signal`；frames 含 start 不含 end，可直接给 `--frames` 和训练配置） |
| `sparse_to_images.py` | `--sparse <dir>`（`Camera{c}*_sparse.mat`，按文件名排序对应相机 1..N）、`--calib`（取图像尺寸） | `f####/images/P{f}CAM{c}.png`（白底 255、整幅、PNG 无损） |
| `make_transforms.py` | `--calib calibration_easyWandData.mat` | 每个含 `images/` 的帧目录写 `f####/transforms.json` |
| `make_hull.py` | 图像 + `transforms.json` | `f####/init_points.ply`（可视外壳，作为训练初始化） |

- `select_window` 的算法与常数（下列数值是 16 kHz 的；按 `--fps/16000` 缩放取整，8 kHz 下为 80/240/240；与 sparse 的 `metaData/frameRate` 不一致就报错；支持 3 或 4 台相机）：每台相机取 `indIm` 非退化的有效帧，按连续性切段，每段掐头尾各 `MARGIN=160`（≤320 的段作废）；4 台相机取交集，取最长连续段；长度 > `MIN_SIGNAL=480` 才算有信号，否则 `no_signal`；从该段居中取 `TRAIN=480` 帧。ctrl_009 的 16 段与 valid480 的 `sweep_meta.json` 窗口完全一致。

- 相机约定：EasyWand DLT → OpenCV（K, R_w2c, X0）→ OpenGL c2w（Y 朝上，Z 朝后），在 `utils/camera.py` 的 `CameraConfig`。世界坐标系就是 easyWand 标定坐标系（米；真实装置里 −z 朝上，见第 5 步）。
- `transforms.json`：`camera_model="OPENCV"`；`frames[]` 里每个相机一项，字段为 `file_path, fl_x, fl_y, cx, cy, w, h, transform_matrix`；`ply_file_path="init_points.ply"`。各帧相机相同，只有图片名不同。
- 外壳：前景 = 白底上灰度 < 255 的像素（膨胀两次）；四台相机掩码质心射线三角化出中心；在半径 2 mm 的球里撒 10000 个点（固定随机种子），保留四台相机都落在掩码内的点；统计去离群（20 近邻，2σ）。
- NAS 原始数据：`X:` 挂到 `/mnt/x`（`sudo mount -t drvfs X: /mnt/x`），`--sparse` 传 Linux 路径。
- TODO：裁剪（同时修改 cx/cy）、去腿。

## 2. train — 逐帧高斯训练

- 入口 `train/run.py`：`python -m train.run --config train/configs/<run>.json [--engine ns|fast] [--gpus 0,1] [--workers-per-gpu 6] [--batch 8]`。GPU 长任务用 `nohup setsid` 放到后台。
- 两个引擎，输入、输出、队列、断点续跑完全相同，算法相同（见下），只是速度不同：
  - `ns`（默认）：每帧一个 `ns-train splatfacto` + `ns-export` 子进程（`train/worker.py`），每 GPU 若干 worker。
  - `fast`（`train/fast.py`，2026-12-19 起量产用）：每 GPU 一个常驻进程，K 帧（`--batch`，默认 8）合批训练：K 帧的高斯沿一个远离所有相机光轴的方向错开放置、各配自己的相机，合成一次 `gsplat.rasterization`；每帧的损失、尺度正则、Adam、密化都按高斯独立计算，所以每帧的算法与 `ns` 相同。超参数不手抄：同一组 ns-train 命令行经 tyro 解析成 TrainerConfig 后读取；相机顺序用 nerfstudio 同一个采样器。只实现 `sh_degree 0`、白背景、种子点初始化、`max_iters ≤ 3000`。
    为什么：WSL2 上训练循环受整机 kernel 发射吞吐限制（每步 236 次发射 × 16 µs），多进程不叠加，合批把发射次数摊薄。750 步、一张 RTX 3090：`ns` 6 workers 6.8 s/帧，`fast` K=8 1.5 s/帧（K=16 1.4）；三段合成数据上 ffnet 角度的逐帧差落在 `ns` 自身重跑噪声内（`sandbox/inproc/RESULT_A1b.md`）。
    步数（2026-12-20，合成测试 9 段 × 480 帧，`fast` K=8，ffnet 角度对 GT 的平滑 RMSE，9 段中位数）：`fast` 2000 与 `ns` 2000 全部 9 个角度均值差 ≤ 0.05°（引擎等价）；750 步翅均值 2.41（`ns` 2000：2.43），只有 ηR 系统性差 0.3°（均值 3.56 vs 3.27），其余角度持平或更好，耗时 1.50 vs 3.88 s/帧，所以量产用 750。**1500 步不能用**（翅均值 2.65，η 3.4）：`ratio3_sh0_dense_ds1` 的 `refine_every=50` 使 `reset_every=1500`，gsplat `DefaultStrategy` 只在 step > reset_every 后剪掉过大高斯，而密化持续到 1800 步，1500 步正好停在高斯数峰值（每帧中位 2372，750 步 1615，2000 步 1964）；`ns` 引擎同样。
- 配置（`train/configs/`，每段视频一个）：`name, data_dir, out_root, frames{start,end(不含)}, param_set, max_iters`。参数组只在 `train/param_sets.json` 定义一份：`ratio3_sh0_dense`（v1 的 4 相机生产），`ratio3_sh0_dense_ds1`（同参数、1/2 分辨率 `--pipeline.model.num-downscales 1`；v2 的 4 相机 ffnet 输入；量产 **750 次迭代**（2026-12-19 起，`--engine fast`；下文 v2 评测时为 2000），3 相机 ctrl_119 也是 750）。
- 输入：`<data_dir>/f####/{images, transforms.json, init_points.ply}`（第 1 步的输出；缺了就报错，train 不再顺手生成）。
- `ns` 引擎每帧：`ns-train splatfacto`（`--vis tensorboard`、白背景、`--eval-mode all`）→ `ns-export gaussian-splat` → 记录高斯数、scale_ratio 中位数、耗时 → 删掉 checkpoint 和 tfevents。`fast` 引擎每批：dataparser + 初始化 → 合批训练 → 直接写 `splat.ply`（字段、过滤与 ns-export 相同）。
- 输出：`<out_root>/<name>/<param_set>/f####/splatfacto/<时间戳>/{splat.ply, dataparser_transforms.json, config.yml}`；`<out_root>/<name>/_progress/*.jsonl`、`train_summary.json`、`train_meta.json`（参数组、迭代数和引擎，换了必须换 name）。
- 多 GPU：每张卡起若干 worker，worker 通过原子重命名从 `_queue/pending/` 认领帧。已有 `splat.ply` 的帧会跳过，所以可以断点续跑。
- 训练不是确定性的：同一帧训两次，高斯中心的双向平均最近距离约 0.06 mm，高斯数相差可达 ~10%。
- `splat.ply` 的字段：`x,y,z`、`scale_0..2`（log）、`rot_0..3`（四元数 wxyz）、`opacity`（logit）、`f_dc_0..2`（颜色）。坐标在 nerfstudio 归一化空间里，**不能直接用**，要经过第 3 步换算。

## 3. gaussians — 预处理点云

- 入口 `gaussians/run.py`。输入：每帧最新时间戳目录下的 `splat.ply` + `dataparser_transforms.json`，以及 `--data`（第 1 步目录，每帧的 `images/` 和 `transforms.json`，必填）。输出：同目录下的 `gaussian_features_f####.csv` 和 `_marked.csv`（多一列 `if_keep`）。每次都做轮廓清理，不删点、只标 `if_keep`。旧的 floater 去除（`--remove-floaters`）见 git commit a9a0a6c。
- `extract_features.py`：把高斯换算回标定坐标系（easyWand，真实数据里 −z 朝上）的物理单位（米），每个高斯一行，不删点：
  `x,y,z, dist_to_centroid, dist_to_principal_axis, R,G,B, color_oob, opacity, scale_phys_0..2, scale_ratio, linearity, planarity, sphericity, orientation_x/y/z, local_density`
  - 换算：nerfstudio 坐标 x_ns = s·(R x + t)。位置用 x = Rᵀ(x_ns/s − t)，方向向量用 v = Rᵀ v_ns，尺度用 exp(log_scale)/s。
  - `orientation_xyz` 是高斯最短轴的方向，已经转到实验室坐标系。**2026-10-20 之前盘上所有 CSV 的这一列都还在 nerfstudio 坐标系里，是错的**；其他列都正确。
- `silhouette_clean.py`：把每个高斯中心投影到 4 台相机的前景掩码（与 `make_hull` 同一掩码），去掉"白色（RGB 均值 > 0.8）且至少一台相机在掩码外"或"至少两台相机离掩码超过 2 px"的高斯，写入 `if_keep`。只要求多数相机一致：真实数据里常有一台相机看翅膀很淡（003 左翅约 24% 的高斯只落在 3 台相机的掩码里）。合成 LOW 上删 5.1% 的高斯，其中 99.5% 离 GT 表面 > 100 µm。
- 后续步骤用 `x,y,z`、`if_keep`；第 5 步的平板法另按行号从同目录 `splat.ply` 读完整协方差（第 3 步逐行写、不删点，读时用中心坐标核对）。

## 4. segment — 基于运动的 3D 点分割

- 入口 `segment/run.py`，算法在 `segment/motion.py`。输入：一段连续帧的 `_marked.csv`，帧率 `--fps`（必填）。输出：同目录下的 `_labeled.csv`，在输入表后面新增两列：`part_label ∈ {body, wing_L, wing_R}` 和 `confidence ∈ {high, low}`。
- body：取 ±round(36 × fps / 16000) 帧的窗口，统计每个体素（2.5e-4 m）被多少帧命中。身体几乎不动，命中帧数超过阈值的体素作为 body 候选（16000 fps、73 帧窗口时为 19 帧，其他帧率按窗口帧数等比换算，5000 fps 时为 6 帧），只保留其中最大的连通分量。
- 翅：其余点做 kNN 连通分量，最大的两个分量是两只翅，碎块按最近邻归入。如果两翅贴在一起，就按 x_body × up 方向的投影中位数强行切开，confidence 记为 low。左右由两翅在 x_body × up 上的投影决定。
- `if_keep=0` 的点不参与分割，最后按最近邻传播标签。
- 段首段尾的帧窗口较短。某帧分割失败时会删掉该帧旧的 `_labeled.csv`。

## 5. kinematics — 坐标系与角度

- 入口 `kinematics/run.py`。输入：`<run>/<param_set>/` 下一段连续帧的 `_labeled.csv`（另读同目录的 `splat.ply` + `dataparser_transforms.json`），`--up`（输入点云坐标系里哪个方向朝上）和 `--fps`（真实 4 相机 16000，合成 5000），都必填。输出：`<run>/kinematics/angles.csv`（`--out-name` 可改名）。
- 坐标系：**真实 4 相机的 easyWand 坐标系里 −z 朝上**（三台侧向相机的图像上方都指向 −z；翅根中点相对体轴的偏移也指向 −z），所以真实数据用 `--up=-z`（要带等号，否则 `-z` 会被当成选项）；合成数据的 GT 是 +z 朝上，用 `--up=+z`。计算前先转到 +z 朝上的实验室坐标系（−z 时绕 x 轴转 180°），角度都在这个坐标系里定义；头默认取朝上的一端。TODO：按体点云的质心分布判断头尾。
- 方法只有一条路径（2026-11-15 精简）：平板翅角 + 体素体点 + chain_up 头尾 + hinge roll。旧方法（`--wing-method diag` 对角线翅角、`--roll keyframe` 关键帧 roll 及逐帧 far+CC 翅根 roll、`--body-method points`、`--head-sign anchor` 锚点校验）见 git commit a9a0a6c，不再保留代码。
  - 沙箱 21 段合成 dev（16000 fps）中位数，相对旧方法 points/anchor/keyframe：roll 8.57 → 5.22，pitch 9.25 → 1.00，x_body 9.80 → 3.22。**这不是下面 3 段 LOW/MID/HIGH 的数字，两套不要混看。**局限：yaw 中位数反而差约 +0.6°；roll 离 ybody Oracle 上限 2.6° 还差约 2.6°；Mov219、Mov275 两段的左右翅 θ 不对称使翅根连线整段偏移。
- 步骤：
  1. 体长轴 x_body（`body_axis.py`、`body_volume.py`）：体点 = body 高斯铺成的实心体素（30 µm 格，密度 Σα·exp(−½d_M²) ≥ 0.2，26 连通最大块）的体素中心，体素不足的帧退回原 body 点（列 `body_vol_fallback`、`body_vol_n`）。先找锚点帧（两翅展开、体点云细长，只给重启的链当引导），再用上一帧的轴作引导逐帧取体点云的头/尾端点质心；头尾 **chain_up**：每条引导链按 Σ sin(pitch) 定一次头尾（修好近水平姿态的头尾翻转，链内的 180° 翻转没有兜底）。第 5 步耗时约 +25%。
  2. 翅平板（`wing_plate.py`）：每只翅用高斯的完整协方差，取 3σ 连通的最大块，按"中心离平面距离 + 沿法向 2σ 厚度"投票出平板（拒掉漂浮块和贴附的厚团）；法向 = 平板内点 2σ 椭球并集的最小主轴，翅展 = 连通块 3σ 并集的主轴（投影到平板平面）。
  3. roll（`run.hinge_roll`，`hinge.py`）：y_body = 左右翅根连线，翅根取平板最大连通块里离体轴最近 10% 高斯的不透明度加权质心；只用段内窗口完整（段首段尾 ±round(36 × fps / 16000) 帧不用）、两翅平板内点质量 ≥ 0.4 的帧；逐帧 roll 取 1 个拍动周期（两翅展夹角序列的自相关）的滑动圆中位数，缺失帧展开后线性插值。写出翅根和体质心位置列 `hinge_*`、`roll_hinge_raw`。
  4. 身体平滑（`smooth.py`，移植 MATLAB `smoothBodyAngles.m`）：Hampel + 零相位 Butterworth（yaw/pitch 100 Hz，roll 200 Hz），段首段尾帧不参与、取最近值 → `yaw/pitch/roll_smooth`。拍动平面法向是 x_body 绕 y_body 转 −45°。
  5. 左右翻转纠正：平滑体坐标系里左翅展指向右侧且右翅展指向左侧时交换两翅（`wing_swapped`）。
  6. 弦向 = 平板法向 × 翅展；符号 = 前缘朝运动方向（翅展的帧间变化）+ 逐帧连续链（`wing.resolve_chord_signs`）。
  7. φ/θ/η 在**平滑后的体坐标系**里计算（逐帧体坐标系下的值保留为 `*_rawbody`）。φ、η 以整段圆均值为中心表示（不在 ±180° 处折回，切口远离数据，也不会像逐帧 unwrap 那样累积整圈漂移）。
  角度约定与 JEB 外壳法（`hullAna_class.bodyAngles/wingAngles`）相同，用 JEB 自己的向量逐帧核对过（9 个角度差 0.000°）：φ 的侧向参考是 x_sp × n_sp，前拍极限附近 ≈ 0°、后拍极限附近 ≈ 180°，左右翅相同；拍动平面法向 = x_body 绕 y_body 转 −45°，固定在体系里。JEB 还有一条重力规则（法向朝下时改转 +45°），会让翅角定义在头朝下约 45° 以上或大 roll 时跳变，后空翻、俯仰扰动段无法用；2026-12-29 起不用它（`body.stroke_plane_normal`），正常飞行帧不受影响（头不朝下、roll 不大时两个定义给同一个法向）。在此之前交付的结果（control 012/013、opto 013–017）是旧定义。
  8. 翅角平滑（`smooth.py`，移植 MATLAB `smoothWingAngles.m`，窗口按 fps 换算）：`wing_masked` 帧（segment 低置信即两翅粘连，或平板内点质量 < 0.4）当作缺失，PCHIP 补（段首段尾帧照常参与：2026-12-02 前它们也被当作缺失、填成最近值，每段首尾各 round(36 × fps / 16000) 帧的翅角平滑列是平线；合成 4 个验证段整段 φ RMSE 20 → 4，段中逐位不变）；另加 φ 自身 Hampel；η 判反段（与迭代参考相差 > 90°）只在计算平滑曲线时翻转 180°，原始 η 和弦向量不改 → `phi/theta/eta_{L,R}_smooth`。
  9. 翅角门控 `--wing-qc {off,strict}`（`wing_qc.py`，默认 strict；2026-11-15 由沙箱 T3 的 evidence_eta_strict 合入，数值原样）：在第 8 步平滑**之前**，把 θ、η 的坏帧置空（之后同样 PCHIP 补）。
     - 模块：`kinematics/wing_qc.py`（判据）+ `run.smooth_wing_columns`（平滑）。输入：run 内部的 φ/θ/η 原始角、`span_{L,R}`、`plate_n_{L,R}`、`segment_low_conf`、`wing_swapped`、`wing_masked_{L,R}`。输出：θ、η 的 `*_smooth`、`eta_flipfix_*`，以及每帧屏蔽标记 `qc_mask_{theta,eta}_{L,R}` 和诊断列 `qc_evid/z/r/rev/Tloc/period`（见下）。
     - 屏蔽 = 逐帧证据 ∧ 局部谐波残差大。证据位：1 两翅贴近（展夹角 < 19.5° 或 segment 低置信）、4 左右互换（前后各扩 1 帧）、8 平板高斯数比 ±T/2 中位数减半、16 翅展帧间跳变（> 3×局部中位数 + 5°）。残差：±0.75 个周期窗口内 3 次谐波的稳健拟合（局部频率 ±20%），z > 4 且 |r| > 10° / 20°（θ，中拍 / 翻转期）、15° / 30°（η）。不含「平板质量掉 25%」位：翻转时翅侧对相机，质量本来就掉，会把真实快速旋转当坏帧（沙箱的 evidence_eta 因此压低了 17.7% 的真实 η 峰）。
     - φ 不受 QC 影响：φ 平滑列永远来自默认路径，QC 路径只取 θ、η。谐波拟合固定 BLAS 单线程，屏蔽集合与 `OPENBLAS_NUM_THREADS` 等无关。
     - 为什么需要：η 的坏帧串（两翅贴近被标成一只翅、左右互换、翅展跳变，连续 5–15 帧）会在平滑后留下大鼓包。沙箱 21 段合成 dev（16000 fps）：η 中位数 6.89 / 6.30 → 6.35 / 6.03，均值 −0.67 / −0.43（ηL / ηR），θ 中位数 −0.17 / −0.02，φ、体角逐位不变；Oracle 输入上误屏蔽 0 帧；真实 10 段屏蔽率 0–1.2%。
     - **已知局限**：收益集中在少数段（Mov275、Mov334），11/21 段 η 逐位不变，η 离目标 2.1° 仍远（大头在重建层，不在第 5 步）；θ / η 的坏帧注入测试没做，全部 Oracle 下 0 屏蔽，所以检验不了快速翻转会不会被误杀；真实段的改动没有 GT 验证（215 个翻转峰里 8 个被压低 > 5°，其中 7 个是低侧凹坑被抬高，只能看图判断）。
- `angles.csv` 每帧一行：`frame_id, yaw, pitch, roll, phi/theta/eta_{L,R}, sp_normal_*, chord_conf_L/R, span_L/R_*, chord_L/R_*, status`，另有 `plate_flat/mass/n_{L,R}, segment_low_conf, wing_swapped, wing_masked_{L,R}`，以及 `body_vol_fallback, body_vol_n`、`hinge_{L,R}_{x,y,z}, body_cm_{x,y,z}, roll_hinge_raw`（翅根/体质心位置写回输入坐标系），以及 `yaw/pitch/roll_smooth, *_rawbody, phi/theta/eta_{L,R}_smooth, eta_flipfix_{L,R}`，`--wing-qc strict` 时最后再加 `qc_mask_{theta,eta}_{L,R}, qc_evid_{L,R}, qc_z_{theta,eta}_{L,R}, qc_r_{theta,eta}_{L,R}, qc_rev_{L,R}, qc_Tloc_{L,R}, qc_period`。角度单位为度；失败帧为 NaN，原因写在 `status`。向量列写回输入点云的坐标系。
- 合成数据（LOW/MID/HIGH 各 1 段，排除段首段尾，扣除常数偏差后的 RMSE，2026-10-27，旧方法 points/anchor/keyframe（commit a9a0a6c）；注意这 3 段的重建用渲染器给的 GT 表面点作 `init_points.ply`，数字偏乐观，以 eval/synth 的新评测为准）：身体 yaw 1.7–2.7°、pitch 0.8–1.0°、roll 3.8–8.4°；翅（平滑后）φ 6.5–10.4°、θ 10.5–13.5°、η 9.6–12.5°。改动前（不 clean、对角线法、原始值）分别约为 yaw 11–32°、φ 20–41°、θ 17–22°、η 63–111°。θ 是目前最大的缺口。
- 已知问题：真实数据里两翅粘连（segment 低置信）占 10–19% 的帧，换向处会出现 10–16 帧的屏蔽缺口，缺口旁若恰有离群帧会把平滑曲线拉出过冲（如 009 的 1100–1120 帧）。

---

## 5b. kinematics/ffnet — 网络从高斯直接出角度（v2 4 相机；第二代 3 相机）

- 调用：`kinematics.run`（默认 `--method auto` = ffnet；`--method plate` 走平板法）。需要 CUDA，单进程，每段 480 帧约 25 秒（RTX A5000）。
- 输入：`<run>/ratio3_sh0_dense_ds1/f####/splatfacto/<时间戳>/{splat.ply, dataparser_transforms.json}`，权重按 `train_meta.json` 里的相机数选（`--ffnet-weights` 可换；sha256 写进每段的 `angles.meta.json`；都不进 git，NAS 备份 `Z:\Xuehao\fly_gsplat_models\`）：
  - 4 相机 `data/models/ffnet_v2.pt`（87 MB，sha256 `7a963d2e6d8e79bb5b09cc4e365448271744a39926853fcd6c5d432eddb34eef`）；
  - 3 相机 `data/models/ffnet_g2_3cam.pt`（第二代 g2c3x4_A，87 MB，sha256 `b71b1b22bc57cf3266ae1a64b6098fad2b394c2ba9b1a8496ac7a385130c7405`）。
- 输出：`kinematics/angles.csv`（列同平板法的 `io.OUTPUT_COLUMNS` + `*_smooth`，另有 `hinge_*`、`body_cm_*`、`ffnet_log_err`；没有平板、QC 诊断列）、`kinematics/angles.gauss.npz`（`fids, off, probs, log_err`：第 i 帧的高斯 = `off[i]:off[i+1]`，行序 = `splat.ply`，`probs` = body / wing_L / wing_R / floater 的概率）。
  `ffnet_log_err` 是第二代权重的逐帧置信：网络预测的 log10(平均表面点误差 mm)，越小越可信，用来标崩溃帧（合成测试上 Spearman 0.84，去掉最不可信的 20% 帧崩溃率减半）；v2 权重没有置信头，该列无意义。`eval.viz.export` 读到 `angles.gauss.npz` 时用网络的类别着色（需 `--param-set ratio3_sh0_dense_ds1`）。
- 原理：GaussNet 把每帧高斯（实验室系，减帧中心）体素化成 48³ × 10 通道，3D 卷积编码，解码出 5100 个有序表面点（模板点序）并给每个高斯分 4 类；角度由点按合成 GT 的同一定义算出（`adapter.py`：胸部、翅的刚体拟合给翅根和弦向），再走与平板法相同的平滑。没有逐帧连续性假设，单帧可用。

| 模块 | 输入 → 输出 |
|---|---|
| `splat.py` | `splat.ply` → 标定系高斯（中心、协方差、不透明度）；网络输入（cm、(100 µm)²） |
| `net.py` | 高斯 → 体素 → 5100 点 + 逐高斯 4 类（GaussNet）；读权重、拼批 |
| `adapter.py` + `template.npz` | 5100 点 → 9 个角 + 平滑后的 `angles.csv` 表；模板 = 胸部系翅根、翅系弦向（模型常数） |
| `infer.py` | 一段 `splat.ply` + 权重 → 角度表 + 逐高斯概率（`kinematics.run` 调用） |
| `data.py` | 训练缓存：合成段 / 姿态试验的 ds1 高斯 + `gt.h5` → `outputs/ffnet/cache/<段>/*.npy`（逐高斯标签、GT 点、GT 角）；数据集与增强 |
| `train.py` | 缓存 → `outputs/ffnet/runs/<run>/{best.pt, weights.pt, log.csv, val.csv}`；v2 配方写死为常数 |
| `posegen.py` + `posegen_calib.npz` + `split.csv` | MATLAB 外壳法的体角/翅角（`*_cleaned.mat`）→ 姿态重放试验（每帧一个独立姿态的 rollout），交给渲染器出训练图像 |

- 训练数据（v2）：合成 Expr113 的 17 段（`data.TRAIN`，各 480 帧），加姿态试验 228 个 4 相机（`_v2s1`）+ 114 个 3 相机（`_c3s1`），只取 GT pitch ≥ 0 的帧；验证 4 段（`data.VAL`：Mov044/132/341/354）；合成测试集 9 段没进过训练或模型选择。增强与损失见 `data.py`、`train.py` 文件头。
- 复现 v2 权重（约 2.6 小时 GPU）：
  1. 姿态试验：`python -m kinematics.ffnet.posegen extract --root <Analysis 目录> --expr 113|119 --out outputs/ffnet/pose/extract<expr>`，再 `posegen make --extract ... --templates data/synth16k/assets/rollouts --split-csv kinematics/ffnet/split.csv --per-movie 24 --variants 2 --box-p 0.6 --seed 101 --tag _v2s1`（3 相机 `--seed 201 --tag _c3s1 --fps 8000`；`split.csv` 是合成段按模板分组的 dev/test 划分，test 模板不用）→ 渲染（`synth16k-render` 分支的 `eval.render.run`，commit d62baa5：`--up`、`--membrane-alpha U(0.20,0.55)`、`--body-gray U(0.13,0.21)`）→ 第 1、2 步（`ratio3_sh0_dense_ds1`；4 相机 2000 次迭代、ctrl_009 标定，3 相机 750 次、ctrl_119 标定）。生产脚本见原型分支 `ffnet-proto`（tag `ffnet-proto-v21b`）。
  2. 缓存：`python -m kinematics.ffnet.data --segs Mov010,...,<试验名>`（需要 `eval-synth` 工作树，`FFNET_EVAL` 指定路径）。
  3. 训练：`python -m kinematics.ffnet.train --run v2`，把 `outputs/ffnet/runs/v2/weights.pt` 拷成 `data/models/ffnet_v2.pt`。
- 第二代 3 相机权重 `ffnet_g2_3cam.pt`（g2c3x4_A，2026-12-24；分支 `ffnet-gen2`）。与 v2 的差别：
  - 输入先转到由高斯算出的规范坐标系（`data.canon_frame`：不透明度加权 PCA，符号由三阶矩定；`train.py --canon`，权重里记 `canon`），输出转回，网络对任意旋转等变，能处理头朝下、倒飞、后空翻的姿态（v2 只训 pitch ≥ 0）；
  - 多一个置信头 `net.head_conf` → `ffnet_log_err`；
  - 训练数据只有姿态试验（`--no-synth`）：`posegen make --extract <113,119,34 三个模板库> --per-movie 24 --variants 2 --sphere-p 0.5 --wing-aug --wing-recenter 90 110 --max-movies 150 --fps 8000`，种子 1–4 各一套（`--tag _g2c3{,b,c,d}`），渲染 3 相机（ctrl_119 标定，`--up +z`）→ 第 1、2 步（`ratio3_sh0_dense_ds1`，750 次）→ `data.py`（`FFNET_POSE_RECON=outputs/pose_g2 FFNET_POSE_GT=data/pose_g2 FFNET_CACHE=outputs/ffnet_g2/cache`）→ `train.py --run g2c3x4_A --canon --no-synth --min-pitch none --rot-deg 180 --rot-p 1 --val-pose-every 10 --pose-glob '*_g2c3__pose,*_g2c3b__pose,*_g2c3c__pose,*_g2c3d__pose'`（24842 训练 / 2783 验证帧，18 epoch）。`--sphere-p`：一半变体的绝对体角在整个球面上均匀；`--wing-recenter`：MATLAB 模板左右翅 φ 均值差 60–130°（真实两翅相同），换成共同均值；`--wing-aug`：拍动幅度、左右 φ 偏置、θ/η 幅度的随机增广。
  - 真实 ctrl_119 21 段对 MATLAB 外壳法（中位 MAD，°）：yaw/pitch/roll 0.69/0.54/1.23（平板法 0.64/0.57/0.89），翅 4.84（平板法 6.62），崩溃帧 0.85%（平板法 0.85%，v2 权重约 10% 头尾判反）；同数据换种子重训：身体差 ≤0.1、翅 0.4、崩溃 0.8%。合成 3 相机测试 31 段崩溃 8.7%（v2 48%）。roll 仍比平板法差约 0.3°。
- 已知局限：
  - 真实 4 相机对 JEB（15 段高置信帧）：翅 θ、η 略好于 v1，身体（尤其 roll 1.2° vs 0.7°）略差，身体错误帧 1.3% vs 0.3%；JEB 自身噪声大，这些差别不确定。
  - 合成到真实的差距：真实 ds1 高斯的不透明度比合成低、腿伸展（合成里收着），增强只部分覆盖。
  - 在别的机器上训练的段，`train_meta.json` 的 `data_dir` 在本机不存在，`auto` 数不出相机数会报错，需显式给 `--method`。

## v1 合成精度（tag `fly-gsplat-v1`）

合成 16 kHz 测试集 9 段（第 3–5 步全部默认值，一次性评测，评测后没有改过任何代码或选项）；平滑 RMSE，不扣偏差，窗口 [36,444)，单位°。dev 21 段为 r11_qces（与 v1 默认逐位相同）用同一评分器重打的分。

| | yaw | pitch | roll | φL | φR | θL | θR | ηL | ηR | ax_x | ax_y |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 测试 9 段 中位数 | 3.83 | 0.75 | 5.13 | 4.77 | 5.80 | 5.16 | 3.86 | 7.12 | 6.47 | 3.20 | 5.84 |
| 测试 9 段 均值 | 4.10 | 0.98 | 5.77 | 4.64 | 5.57 | 4.79 | 4.22 | 7.20 | 6.93 | 3.37 | 5.88 |
| 测试 9 段 最大值 | 5.44 | 2.56 | 11.65 | 6.72 | 8.27 | 6.72 | 5.74 | 9.84 | 10.48 | 4.32 | 9.64 |
| dev 21 段 中位数 | 3.81 | 1.00 | 5.22 | 4.57 | 5.13 | 4.27 | 3.99 | 6.35 | 6.03 | 3.22 | 5.27 |

测试集与 dev 中位数之差在所有角上都 < 1°。失败帧 0；身体 raw 跳变 9 段里 8 段为 0。

已知局限：
1. yaw 有同号的整段正偏差（9 段 +3.0～+4.7°），其中约 2° 来自腿和触角的定义差（GT 体轴与我们体轴包含的部位不同），不是流程错误。
2. roll 在左右不对称的段会整段偏移，例子是 Mov008（roll 11.65°，整段偏约 −11°）。
3. η 受重建层限制：去偏后基本不降（ηL/ηR 去偏中位 6.5/6.5°），与目标 ≈ 2° 差距最大。

## v2 合成精度（tag `fly-gsplat-v2`）

同一合成测试 9 段（没进过 ffnet 训练、模型选择，模板也不重叠），第 2 步改为 `ratio3_sh0_dense_ds1`（1/2 分辨率，2000 次迭代），第 5 步 `--method auto` → 4 相机走 ffnet（`data/models/ffnet_v2.pt`），一次性评测；评分器与 v1 节相同（重打 v1 段中数字与上表逐位一致）。平滑 RMSE，不扣偏差，单位°。

| | yaw | pitch | roll | φL | φR | θL | θR | ηL | ηR |
|---|---|---|---|---|---|---|---|---|---|
| ffnet 段中 [36,444) 中位数 | 1.47 | 0.52 | 2.13 | 2.93 | 2.96 | 1.97 | 1.72 | 3.01 | 3.10 |
| ffnet 段中 均值 | 1.56 | 0.54 | 2.19 | 2.91 | 3.07 | 2.01 | 1.90 | 3.31 | 3.24 |
| ffnet 段中 最大值 | 2.50 | 0.93 | 3.19 | 4.20 | 4.56 | 2.59 | 2.76 | 4.95 | 4.97 |
| ffnet 整段 0–479 中位数 | 1.60 | 0.71 | 2.44 | 3.27 | 3.06 | 2.08 | 1.82 | 3.29 | 3.24 |
| 对照：plate（v2，ds1）段中中位数 | 3.86 | 0.85 | 4.74 | 4.93 | 5.83 | 4.87 | 6.14 | 5.03 | 5.37 |
| 对照：plate（v2，ds1）整段中位数 | 3.86 | 0.90 | 4.43 | 5.16 | 6.19 | 4.70 | 5.95 | 5.22 | 5.72 |
| 对照：v1 整段中位数（段首段尾平线） | 3.84 | 0.90 | 4.91 | 24.09 | 21.81 | 8.17 | 7.12 | 18.15 | 20.97 |

失败帧 0（9 × 480 帧）；ffnet 去偏后段中中位数 yaw 0.79、roll 1.44、ηL/ηR 3.00/3.05。

已知局限：
1. yaw 仍有同号正偏差（9 段里 8 段 > 0，中位 +1.1°），比 v1 的 +3～+4.7° 小。
2. φ 左右反号偏差：φL 偏负、φR 偏正（中位 −1.6 / +1.6°），原因未查。
3. 身体角段首段尾 36 帧按设计保持平线（翅角不再是）；GPU 非确定性使同一输入两次运行的个别帧 yaw 可差 2–5°（体轴端点选择放大约 10 µm 的点差）。
4. 3 相机当时仍用 plate：段首若 η 判反，前面没有参照帧可纠正（测试 Mov174 f0–f10 ηR 翻 180°，整段 ηR RMSE 21°，段中 5.4°）。2026-12-29 起 3 相机改用第二代 ffnet（5b 节）。

---

## 数据（`data/`，gitignore，详见 `data/MANIFEST.md`）

- `data/ctrl_009/<mov>/f####/`：真实数据，第 1 步的输出。
- `outputs/ctrl_009/<run>/`：16 段真实视频（valid480），已经跑完第 2–5 步（2026-10-21 用当时主线重跑第 3–5 步，即旧的对角线法、不 clean）。
- `outputs/proto_wing_plate/{synth_LOW,synth_MID,synth_HIGH,real_003,real_009}/`：当前第 3–5 步（轮廓 clean + 平板法）的结果，`noclean/`、`clean/` 两套，`composite_v*_*.png` 是新旧对照图。
- `data/synth/{LOW,MID,HIGH}/`：合成数据，包括 GT（`gt.h5`）、渲染图、自重建结果、L2 标签，用于 `eval/` 打分。

## 运行

```bash
python -m dataset.sparse_to_images  --sparse /mnt/x/<...>/Expr_009_mov_003 --calib <easyWand.mat> --out data/<run> --frames 425-905
python -m dataset.make_transforms   --calib <easyWand.mat> --out data/<run>
python -m dataset.make_hull         --data data/<run> [--frames 425-905]
python -m train.run                 --config train/configs/<run>.json --engine fast        # 量产；--engine ns 为旧的 ns-train 路径
python -m gaussians.run             --run <recon_dir> --data data/<run>
python -m segment.run               --run <recon_dir> --fps 16000
python -m kinematics.run            --run <recon_dir> --up=-z --fps 16000              # ffnet（读 ds1 高斯，可跳过第 3、4 步；权重按相机数选）；--method plate 走第 3–5 步
python -m eval.viz.export           --run <recon_dir> [<recon_dir> ...] --out outputs/viz
python -m eval.viz.view             --data outputs/viz          # 浏览器打开 http://localhost:8765
# python -m eval.synth              --trial LOW                 # 尚未实现
```

## 环境
Python 3.10、PyTorch 2.1.2、CUDA 11.8、gsplat 1.4.0、nerfstudio 1.1.5（conda 环境 `fly_gsplat`，WSL2）。
NAS：`X:` 挂载在 `/mnt/x`（原始 sparse 数据）。
