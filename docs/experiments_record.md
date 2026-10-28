# 实验与方法完整记录（供写论文 / 补充材料用）

维护人：SSH agent（0414 服务器上的编译、运行、验证）。方法设计和代码出自方案 AI，逐步决策见 `docs/plan_v2_interleaved.md`、`docs/daily/`、`docs/progress_log.md`。

本文件只记录**已经跑出来的**东西：每个实验的目的、配置文件、运行命令、所用二进制（补丁版本）、关键数据、图片位置和注意事项。数字均可从 `results/` 下的 CSV/JSON 复核。最后更新：2026-10-28（PDT）。主结果见 §4b（patch 0010，不截断）。

---

## 0. 总览

| 编号 | 实验 | 在论文里的角色 | 二进制 | 配置 | 结果目录 |
|---|---|---|---|---|---|
| T1 | GPS 编译与针孔计时，GPS 对比 3DGS | 基础设置、渲染器自身差异 | 0001–0004 | `eval/configs/t1_*`（week1） | `results/week1/t1/` |
| T2 | 参考图收敛性 | 参考图可信度 | gsplat | week1 | `results/week1/t4/ref_convergence/` |
| T3 | 单个高斯的不透明度偏差（CPU 原型） | v1 动机：Jensen 偏差、cutoff | NumPy | `prototype/` | `results/bias/` |
| T3b | 多层高斯偏差（CPU 原型，72 组） | **方法论证**：交错采样无偏，v1 和逐点偏移有偏 | NumPy | `prototype/test_multilayer.py` | `results/multilayer/` |
| T4 | v1 矩匹配景深（GPU） | **反例**：逐高斯模糊的系统偏差 | 0001–0005 | `t4_dof_bicycle.yaml` | `results/week1/` |
| MB | v1 运动模糊和消融 | 反例；消融（cutoff、K、遮挡剔除、超采样） | 0001–0005 | `mb_ablation_bicycle.yaml` | `results/mb_ablation/` |
| SC1 | 规模实验（v1，无景深） | 早期规模曲线 | 0001–0005 | `scaling_mb_*.yaml` | `results/scaling_mb/` |
| SS | 共享样本估计器（每帧一个镜头/快门样本） | 方法前身（R=1）的验证 | 0006 | `eval/tools/shared_sample.py` | `results/shared_sample/` |
| E0 | patch 0007 的 R=1 与共享样本对拍 | 实现正确性 | 0007 | `e0_interleave_parity.yaml` | `results/e0/` |
| E1 | 交错 R=1/2/4、v1、帧间低差异采样，1–64 帧 | **R 消融、采样器消融、收敛** | 0008 | `e1_interleave_bicycle.yaml` | `results/e1/` |
| E2 | 低帧数观感 | 补充材料：条纹而非重影 | 0008（E1 数据） | 同 E1 | `results/e2/` |
| E3 | 多层偏差（前景裁剪区） | **核心定性和定量证据** | 0008 | `e3_multilayer_bias.yaml` | `results/e3/` |
| E4 | 规模实验（交错采样） | 开销与场景规模无关 | 0009 | `e4_scaling_v2.yaml` | `results/e4/` |
| E8-Q | 完整基线集，画质，64 帧 | **主表（画质）** | 0008 | `e8_baselines.yaml`（quality） | `results/e8/`、`results/e8/quality/` |
| E8-QF | 画质随帧数变化（64/256/1024） | **偏差与方差的权衡** | 0009 | `e8_quality_frames.yaml` | `results/e8/quality_vs_frames.*` |
| E8-S | 完整基线集，速度 | **主表（速度）** | 0009 | `e8_baselines.yaml`（x1/x4/x9/x16/truck） | `results/e8/main_table.md`、`results/e8/speed/` |
| E9 | 时间对画质（6M / 98M），截断对比 | **时间对画质曲线** | 0009 | `e9_time_to_quality.yaml` | `results/e9/`、`results/paper_figs/time_to_quality_*.png` |
| P8 | patch 0008 性能剖析 | 工程：kernel 拆分、warp 分歧诊断 | 0006/0007/0008 + 诊断构建 | `results/perf0008/ab_frame_time.py` | `results/perf0008/` |
| P9 | patch 0009（warp 协作压缩）性能 | 工程：压缩开/关、BATCH、FMA | 0008/0009 + 变体 | `results/perf0009/bench_compaction.py` | `results/perf0009/` |
| FIG | 论文用的整幅对比图和误差图 | 主图 / 补充材料 | 0008/0009 数据 | `eval/tools/paper_figures.py` | `results/paper_figs/` |

补丁版本：
- 0001 核心（景深、运动模糊，v1 矩匹配）
- 0002 GUI
- 0003 headless 批量渲染器
- 0004 Linux 修复
- 0005 路径修复
- 0006 逐帧相机和主点偏移
- 0007 交错采样
- 0008 按模式拆分 kernel，帧间低差异采样，默认 R=2
- 0009 warp 内协作压缩

---

## 1. 方法（写论文用的要点）

详细推导见 `docs/math.md`（§2 成像模型，§11 交错采样，§11.4 代价，§11.7 帧间分层）和 `docs/gps_notes.md`（GPS 代码与补丁说明）。

### 1.1 成像模型（与参考渲染器相同）

**薄透镜**：光圈半径为 A（世界单位），对焦深度为 z_f。
- 一个镜头样本 a（满足 |a| ≤ A）对应一台针孔相机：相机中心在像平面内平移 a，主点平移 f·a/z_f，使焦平面 z = z_f 的投影保持不变。
- 深度为 z 的点在屏幕上的位移为 Δ(a) = f·a·(1/z_f − 1/z)。
- 对整个光圈取平均，相当于用均匀圆盘做模糊，圆盘半径（CoC 半径）为 c(z) = f·A·|1/z − 1/z_f|。

**快门**：图像是 t ∈ [0, 1] 上的时间平均。t = 0 是快门打开，t = 1 是快门关闭（即渲染状态）。
- 相机运动：位置线性插值，旋转用 slerp。
- 物体运动：AABB 内的高斯整体平移。

这两种效果都是针孔图像的平均，所以**参考图是精确可算的**：用 gsplat 渲染 N 个镜头/快门样本再取平均（累积缓冲）。

### 1.2 GPS（底座，SIGGRAPH 2026）

GPS 不排序，用随机点溅射：
- 每个高斯按泊松分布生成点，点数由不透明度校正决定（Li2）。
- 每个点用 atomicMin 深度测试写入一个像素。
- 采用 2×2 超采样。
- 通过多帧时域累积收敛。

单帧是有噪声的随机估计，64 帧针孔对 gsplat 针孔是 35.7 dB。我们不改 GPS 的预处理和泊松计数，只改 splat 阶段。

### 1.3 v1：逐高斯矩匹配（反例 / 基线）

把每个高斯的 2D 足迹替换成它与 CoC 圆盘（或运动线段）卷积后的矩匹配高斯：
- Σ_b = Σ + c²/4·I + d dᵀ/12
- α_b = α·√(det Σ / det Σ_b)
- 1/255 的 cutoff 按 α_b/α 缩放

单个高斯的不透明度质量守恒（T3：0.980–0.997），速度和针孔一样（0.92–1.06 倍）。

**缺陷（我们的核心论点）**：多层高斯叠在一起时，“先模糊每一层再合成”（期望的乘积）不等于“先合成再对镜头取平均”（乘积的期望）。由 1 − Π(1 − blur αᵢ) ≥ blur(1 − Π(1 − αᵢ)) 可知，失焦的前景会**偏不透明**，挡住背景。

DOF-GS、DoF-Gaussian、Cinematic Gaussians 这类“逐高斯 CoC + 排序混合”的方法计算的也是同一个“期望的乘积”，所以有同一种偏差（E3、E8 实测）。

### 1.4 我们的方法：交错镜头/快门采样（interleaved sampling）

- 每帧取 R² 个分层的镜头/快门样本 (a_s, t_s)，s = 0..R²−1，按子像素类 (x mod R, y mod R) 分给不同的像素：类 s 的像素只接收“用样本 s 渲染的针孔 GPS”。
- **实现**：GPS 抽出的每个标准正态对 xy 都对 R² 个类逐一测试。类 s 先算出候选像素 floor(μ_s + L·xy)，其中 μ_s 是用样本 s 看到的均值；只有候选像素恰好属于类 s 时才接受。被接受的候选完全按 GPS 针孔的方式写入，包括 bounds、1/255、深度和 atomicMin。
- 每个 xy 的期望接受数约为 1（实测 1.0007），所以期望的溅射次数和针孔相同。
- **无偏性**：每个类内部就是“相机移动 a_s 后的针孔 GPS”。对样本取期望等于参考积分，在 GPS 自身的意义下无偏。R=1 就是已经验证过的共享样本估计器（SS、E0）。
- **帧间采样**（0008，`frame_sampler: ld_fixed_jitter`，默认）：
  - 每帧对 R² 个样本做一次 Cranley–Patterson 整体平移，平移量取 R2 序列的第 f 项（f 为帧号）。
  - 快门相位 o_f = frac(f·0.618034 + u_run)。
  - 格内抖动每次运行固定。
  - 实测 64 帧比 i.i.d. 多 0.1–0.4 dB（E1）。方案已决定把表述下调为“小幅一致增益、零开销、保持无偏”，不再写 1–2 dB 的预期。
- **默认 R=2**：R=4 画质并不更好（E1、E3），反而更慢。
- **kernel 实现**：
  - 0008：针孔/moment kernel 与交错 kernel 拆开（寄存器 51/46–55）；类判定先行，只对接受的候选做完整 splat；样本表放进 `__constant__` 内存。
  - 0009：warp 内协作压缩。用 ballot/scan/shuffle 把整个 warp 命中的 (lane, class) 压成一个密集队列，32 个 lane 满载执行 splat 体，消除了 0008 的 warp 分歧。

### 1.5 已知近似和限制（要在论文里写）

- 交错 kernel 只平移均值，Σ 和 SH 颜色沿用中心相机的（plan v2 §11.5）。E0 证明在 64 帧的精度下看不出影响。
- 实时画质依赖 GPS 已有的时域累积：单帧只是一张随机帧，64 帧（约 0.5 秒）才到 36 dB。我们的贡献是**让累积收敛到物理正确的结果**。
- SSIM/LPIPS 对 GPS 的颗粒噪声惩罚重，所以 64 帧时有偏但无噪的基线在这两项上占优；到 256/1024 帧时我们反超（E8-QF）。
- GPS 对比 3DGS 本身就有约 36.4 dB 的差异（T1），评测里把它记作我们的误差，因此比较方式对我们不利。
- **CoC/运动截断**（`coc_max_px` 64、`motion_max_px` 256）是 v1 留下的。截断后近处的大模糊不够，结果收敛不到参考图：E1/E3/E8 都是带截断跑的，在 bicycle 上影响很小（全图约 −0.6 dB，主图左下角一小块）；在深度范围极大的 x16 上影响很大（E9）。

---

## 2. 实验环境和通用设置

| 项目 | 设置 |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB（0414 服务器，只用 GPU 4–7），驱动 535.129.03 |
| CPU | Intel Xeon Platinum 8362 @ 2.80 GHz |
| 编译 | nvcc 12.9（sm_80，`-O3 -use_fast_math`），CMake + Ninja，Release |
| GPS 上游 | `JorisAR/gaussian-point-splatting`，固定在 commit 54d1308，我们的改动是 `patches/0001–0009` |
| 参考 / 基线环境 | Python 3.10，torch 2.4.1+cu124，gsplat 1.5.3（JIT 编译），numpy 1.26.4，lpips（VGG），flip-evaluator |
| 场景 | Inria 预训练 3DGS 的 `iteration_30000` 点云，不重新训练：bicycle（6.13 M 高斯，194 个相机），truck（2.54 M，251 个相机） |
| 合成大场景 | `bicycle_dc_x{1,4,9,16}`：bicycle 平铺 1/4/9/16 份，只保留 0 阶 SH，分别为 6.1 M / 24.5 M / 55.2 M / 98.1 M 高斯（`eval/tools/replicate_scene.py --drop-sh`） |
| 分辨率 | 输出宽 1920，高按相机宽高比（bicycle 1920×1276，内部 2×2 超采样即 3840×2552） |
| GPS 设置 | 每像素 1 个样本，2×2 超采样，层次剔除开，遮挡剔除关（plan v2 默认），K = ss²·POINTS_PER_KERNEL = 4 |
| 画质评测相机 | bicycle 的 c000 / c050 / c100（E1/E3/E8 都是这 3 个） |
| 速度评测相机 | 每隔 25 个取一个，最多 8 个（E4/E8-S） |

### 2.1 效果参数（`eval/make_jobs.py::resolve_effect`）

- **景深 dofN**：
  - 对焦距离 z_f = 视野内高斯深度的加权中位数（`focus: auto`）。
  - 光圈 A 的取法：让深度 3·z_f 处的 **CoC 半径**等于 N 个输出像素，即 A = N·z_f / (f_y·(1 − 1/3))。
  - dof4/8/16 分别对应 2·z_f 处 CoC 半径 3/6/12 px。
  - CoC 截断：`coc_max_px` = 64。
- **相机运动 mbcamN**：快门打开时相机沿自身 x 轴平移，使焦平面（或中位深度）处的屏幕位移为 N 个输出像素；旋转不变；快门关闭时是原相机。
- **物体运动 mbobj32**：取图像中心视线上中位深度处的点为中心，半边长为 0.15 倍深度的 AABB；AABB 内的高斯在曝光期间沿相机 x 轴移动，屏幕位移 32 px。

### 2.2 参考图（`reference/render_reference.py`，gsplat 后端）

- 景深：在镜头圆盘上取 256 个 scrambled Sobol 样本（面积保持映射），每个样本渲染一次 gsplat 针孔图：相机平移 a，主点 K[0,2] += f·a_x/z_f（y 方向同理）。
- 运动：在快门上取 128 个分层样本，位置 lerp、旋转 slerp。
- 背景合成：`colors + (1 − alphas)·bg`。gsplat 1.5.3 的 packed 模式在传 `backgrounds` 时会断言失败，所以改成手动合成。
- 收敛性（T2）：同一张参考图 64 个样本对比 256 个样本为 43.3–59.0 dB；E8 的 accum64 对比参考图为 45.3 dB。
- 输出 PFM（线性，3DGS 颜色空间），E1/E3/E8 通过 `reference_from` 复用同一批参考图（例如 E8 的 9/9 全部复用）。

### 2.3 指标（`eval/metrics.py`）

- **全图**：PSNR、SSIM、LPIPS（VGG）、FLIP，以及带符号的平均误差 mean_signed，全部在 3DGS 颜色空间、截断到 [0,1] 后计算。
- **裁剪区域**（E1/E3/E8），坐标为输出像素 [x0, y0, x1, y1)，已在 0414 上对着全分辨率 PFM 微调（E1/E3 配置里有说明）：

  | 裁剪 | 相机 | 区域 | 内容 |
  |---|---|---|---|
  | backrest | c050 | [390, 900, 1620, 1260] | 失焦的长椅靠背，透过它能看到树干 |
  | white_object | c050 | [945, 840, 1365, 975] | 长椅上失焦的白色物体 |
  | bike_frame | c000 | [585, 270, 1230, 735] | 自行车车架、车把、车座，在焦平面之前 |

  裁剪区里计算 bias（带符号平均）、RMSE、PSNR 和 lum_bias（亮度偏差，大于 0 表示偏亮或偏不透明）。
- **帧数**：GPS 方法是“累积 N 帧后的图”（每帧 1 spp），基线是一张确定性的图。

### 2.4 计时协议（`docs/headless_jobs.md` 中的「E8 timing protocol」）

- 同一张 GPU、同样的场景和 8 个相机，宽 1920，2×2 超采样，遮挡剔除关。
- 场景先常驻 GPU，上传时间不计；先跑 8 帧预热，再计时 32 帧（E1 的 A/B 测试用 64 帧）。
- 每帧用 CUDA event 包住；单个任务取帧时间的中位数，单元格取 8 个相机的中位数。
- **一“帧”的定义各不相同，表里必须注明**：
  - GPS：一帧是一张 1 spp 的随机帧，需要累积。
  - 累积缓冲：一帧要渲染 N 次，得到一张完整的图。
  - 3DGS 针孔 / DOF-GS：一帧就是一张完整的图。
- 显存：GPS 用任务结束时的 cudaMemGetInfo（包含 CUDA 上下文）；gsplat 用 `torch.cuda.max_memory_allocated`。

---

## 3. 早期实验（v1 阶段，作为动机和反例）

### T1：GPS 对比 3DGS 渲染器
- bicycle，10 个相机，1920×1276，2×2 超采样：GPS 针孔每帧 **5.45 ms**（A100），每帧 25.6 M 个点，显存 2207 MB。
- GPS 针孔 64 帧对比 gsplat 针孔：**36.38 dB**。这就是两种渲染器之间的固有差异：随机溅射对比排序混合，再加上 GPS 的颜色截断，平均误差约 −0.006。
- 图：`results/week1/figs/t1_c080_gps_top_gsplat_bottom.jpg`（上 GPS，下 gsplat）。

### T3：单个高斯的偏差（CPU 原型，`results/bias/`）
- 21 组配置（σ、α、CoC）：
  - v1（ours）的不透明度质量为 0.968–1.022；
  - 逐点偏移（经典随机光栅化）质量最高到 1.58，偏不透明（Jensen 偏差，随 α 增大）；
  - 只放大 Σ、不修正 α：偏 4–217 倍；
  - 固定 1/255 cutoff：在强模糊下吃掉不透明度（c = 16 时只剩 58–77%），所以 cutoff 要按 α_b/α 缩放。
- 表：`results/bias/bias_table.md`；图：`results/bias/profiles_*.png`、`point_count_ratio.png`。

### T3b：多层高斯偏差（CPU 原型，72 组，`results/multilayer/`）——方法论证
- 配置：N ∈ {2, 4, 8} 层 × α ∈ {0.5, 0.9, 1.0} × {完全重合, 逐层错开 0.5σ} × CoC ∈ {8, 16} px × σ ∈ {1.1, 3.0}。
- 参考：2048 个镜头样本，每个样本解析计算各层的 GPS 针孔覆盖率，再做前后合成。

| 方法 | RMSE 中位数 / 最大值 | 不透明度质量 min / 中位数 / max | PSNR 4 / 16 / 64 帧 |
|---|---|---|---|
| v1 矩匹配 | 0.0115 / 0.0670 | 1.052 / 1.410 / 2.647 | 32.3 / 36.0 / 38.2 |
| 逐点偏移 | 0.0183 / 0.1118 | 1.200 / 1.845 / 4.479 | 30.3 / 33.4 / 35.2 |
| 共享样本 R=1 | 0.0009 / 0.0012 | 0.997 / 1.000 / 1.007 | 31.6 / 37.6 / 43.7 |
| **交错 R=2** | 0.0009 / 0.0011 | 0.994 / 1.000 / 1.013 | **35.4 / 41.5 / 47.5** |
| 交错 R=4 | 0.0009 / 0.0011 | 0.992 / 1.001 / 1.013 | 35.1 / 41.1 / 47.1 |

- 交错采样的 rmse²/se² 平均为 1.007–1.012，即误差只是噪声，没有偏差。v1 和逐点偏移有收敛不掉的误差下限。
- 判据 A–D 全部通过。图：`results/multilayer/convergence.png`、`profiles_N*_*.png`。

### T4：v1 矩匹配景深（GPU，`results/week1/`）
- 64 帧时 dof4/8/16 分别为 **31.64 / 29.33 / 26.84 dB**，针孔 35.72。模糊越大误差越大，不随帧数收敛，属于系统偏差。
- 速度：景深/针孔为 0.92–1.06 倍。
- 图：`results/week1/figs/t4_c0{00,50}_dof16_gps_ref_diff.jpg`、`t4_c050_dof8_gps_ref_diff.jpg`（GPS | 参考 | 差异）。

### MB：v1 运动模糊和消融（`results/mb_ablation/`，128 个参考样本）
64 帧 PSNR（3 个相机平均），GPU 时间单位 ms：

| 变体 | 含义 | mbcam16 | mbcam48 | mbobj32 | 时间（mbcam48） |
|---|---|---|---|---|---|
| ours（v1） | 缩放 cutoff，K=4，遮挡剔除关 | 26.52 | 22.76 | 33.24 | 5.09 |
| fixedcut | 固定 1/255 cutoff | 26.63 | 22.77 | 33.30 | 4.96 |
| occl | 开遮挡剔除 | 26.26 | 22.63 | 32.87 | 5.82 |
| mbmax16 | 运动截断 16 px | 26.04 | 21.06 | 32.39 | 4.95 |
| k1 | K=1（每线程 1 个点） | 26.51 | 22.76 | 33.26 | 9.57（慢 1.9 倍） |
| ss1 | 不超采样 | 25.35 | 22.19 | 29.57 | 2.83 |

- 结论：
  - 固定 cutoff 在大模糊下让画面变暗（T3 解释了原因，这里全图影响小）；
  - K=1 慢 2 倍，画质不变；
  - A100 上开遮挡剔除反而更慢；
  - 不超采样省一半时间，但掉 0.6–3.7 dB。
- 这些消融针对 GPS 底座本身，和景深方法无关，可放进补充材料。
- 图：`results/mb_ablation/plots/*.png`、`c000_mbcam48_crop_gpsPinhole_gpsMB_ref_diff.jpg`。

### SC1：规模实验（v1，`results/scaling_mb/`）
- 针孔帧时间（遮挡剔除关）：truck 2.5 M 为 7.6 ms，x1 6.1 M 为 4.5 ms，x4 为 6.6 ms，x9 为 9.0 ms，x16 98 M 为 **12.4 ms**。v1 运动模糊多花不超过 7%。
- 图：`results/scaling_mb/scaling.png`。

### SS：共享样本估计器（`results/shared_sample/`，patch 0006 + `eval/tools/shared_sample.py`）
- 每帧整张图只用一个镜头/快门样本，用普通 GPS 渲染，相当于交错采样 R=1 的前身。
- 64 帧时所有景深和相机运动设置都是 **36.0–36.5 dB**（v1 只有 22.8–31.6），说明这条路无偏。缺点是 4 帧时重影严重，这正是改做交错采样（每帧在屏幕上分层）的动机。
- 图：`results/shared_sample/ghosting_c050_dof16_current_shared_ref.jpg`、`ghosting_c000_mbcam48_current_shared_ref.jpg`。

---

## 4. 方案 v2 的实验

> 注意：本节 E3、E4、E8 的数字是带截断（0008/0009）的旧结果，**已被 §4b 的不截断重跑取代**，留作补充材料；E0、E1、E2、E9 不受影响。

### E0：实现正确性（patch 0007，`results/e0/`）
- 交错 R=1 和 `shared_sample.py` 在**相同采样器**下比较，取多个种子：

  | 设置（64 帧） | 交错 R=1（6 个种子） | 共享样本（3–4 个种子） | 差 |
  |---|---|---|---|
  | c050 dof16 | 32.74 ± 0.47 dB | 32.80 ± 0.43 dB | −0.07 dB |
  | c000 mbcam48 | 34.78 ± 0.90 dB | 34.79 ± 0.54 dB | −0.01 dB |

- 收敛：R=1 在 16 / 64 / 256 帧分别为 26.4 / 33.4 / 37.3 dB（dof16），没有偏差下限。
- 原判据最初判为不通过（−1.7 / −2.4 dB），原因是两边采样器不同（Sobol 对 i.i.d.），这也引出了帧间低差异采样（0008）。
- 详见 `results/e0/e0_diagnosis.md`。

### E1：R 消融、采样器消融、收敛（patch 0008，`results/e1/`）
- 设置：bicycle c000/c050/c100；dof4/8/16、mbcam16/48、mbobj32；1/4/16/64 帧；参考图复用 T4 和 MB 的结果。
- 方法：
  - r1 / r2 / r4 固定用 `frame_sampler: random`（i.i.d.）；
  - r2_ld 用默认的 `ld_fixed_jitter`；
  - moment 即 v1。
- 下表是 64 帧 PSNR（3 个相机平均），针孔 64 帧为 35.72：

| 效果 | r1 | r2 | **r2_ld** | r4 | moment |
|---|---|---|---|---|---|
| dof4 | 35.43 | 35.99 | 36.20 | 35.75 | 31.64 |
| dof8 | 35.10 | 36.06 | 36.31 | 35.73 | 29.32 |
| dof16 | 34.37 | 35.77 | 36.16 | 35.47 | 26.84 |
| mbcam16 | 35.06 | 36.27 | 36.39 | 36.05 | 26.52 |
| mbcam48 | 33.90 | 36.09 | 36.47 | 35.81 | 22.76 |
| mbobj32 | 35.61 | 35.73 | 35.74 | 35.72 | 33.24 |

- 4 帧 / 16 帧，以 dof16 为例：r1 22.45 / 28.71，r2 24.76 / 30.55，r2_ld 24.73 / 30.78，r4 24.53 / 29.96，moment 22.73 / 25.61。完整数据见 `results/e1/metrics.csv`（每个相机、每个帧数都有）。
- 结论：
  1. 交错采样的画质与模糊大小无关，都收敛到约 36 dB（与针孔持平）；v1 随模糊增大而崩坏。
  2. 低帧数时 R=2 明显好于 R=1（屏幕空间分层）；R=4 并不比 R=2 好。
  3. 帧间低差异采样 r2_ld 比 r2 多 +0.1 到 +0.4 dB，在 64 帧时全部 ≥ r2，没有偏差。
- 帧时间是 0008 的数字（R=2 为针孔的 1.5–2.0 倍），已经被 0009 取代，见 P9 和 E4。
- 图：
  - `results/e1/plots/psnr_vs_frames_by_method.png`（PSNR 随帧数变化，按方法）；
  - `r_ablation.png`（R 消融）；
  - `crop_bias.png`；
  - `time_ratio_by_method.png`（0008 时间，已过时）。
- 注意：每个设置只有一个种子，单张图在种子间的波动是 0.5–0.9 dB，取 3 个相机的平均可以压低一些。

### E2：低帧数观感（`results/e2/`，用 0008 版 E1 的数据重新生成）
- 每张图的列是 moment | r1 | r2 | r2_ld | r4 | ref，行是 1/4/16/64 帧，共 7 张：c050 dof16 backrest / white_object、c000 dof16 bike_frame、c000 mbcam48 bike_frame、c050 mbcam48 backrest、c050 dof8 backrest、c000 mbobj32 bike_frame。
- 观感：
  - 交错采样在低帧数时表现为细条纹和抖动，不是共享样本那种整片重影；
  - moment 从第 1 帧起就是错的（前景实心），之后不会变好；
  - R=2 和 R=4 在 1–4 帧几乎分不出来。
- 适合放补充材料。

### E3：多层偏差，前景裁剪区（patch 0008，`results/e3/`）——核心证据
- 方法：moment、r2、r4（默认采样器），以及 DOF-GS 式基线 `dofgs`（`eval/baselines/dofgs_gsplat.py`：逐高斯 CoC 加 gsplat 排序混合；只有景深，确定性渲染，1 帧）。参考图复用。

| 裁剪 | moment（64 帧） | **r2（64 帧）** | r4（64 帧） | dofgs |
|---|---|---|---|---|
| c050 dof16 white_object | 10.06 dB（+0.244） | **35.19**（−0.008） | 34.92（−0.008） | 12.67（+0.114） |
| c050 dof16 backrest | 18.33（+0.004） | **35.42**（−0.006） | 35.14（−0.006） | 19.36（−0.005） |
| c000 dof16 bike_frame | 18.92（+0.044） | **36.45**（−0.003） | 36.34（−0.003） | 19.54（+0.025） |
| c050 mbcam48 white_object | 17.32（+0.069） | **35.99**（−0.008） | 35.24（−0.008） | — |
| c050 mbcam48 backrest | 17.66（+0.018） | **36.68**（−0.005） | 36.09（−0.005） | — |
| c000 mbcam48 bike_frame | 12.26（+0.128） | **36.28**（−0.003） | 34.89（−0.003） | — |

（括号里是 lum_bias，大于 0 表示偏亮或偏不透明。）

- moment 的偏差不随帧数下降：white_object 在 1 帧到 64 帧都是 +0.244。
- 交错采样剩下的 −0.003 到 −0.008 和 GPS 针孔自身的颜色截断偏差相同。
- 全图平均：dof16 时 moment 26.84、r2 36.21、r4 36.16、dofgs 26.38。
- 图：
  - `results/e3/grids/grid_*.jpg`（6 张，列为 moment | r2 | r4 | dofgs | ref，行为 1/4/16/64 帧）；
  - `results/e3/plots/crop_bias.png`（裁剪区偏差柱状图）。
  - **推荐主图**：`grid_c050_dof16_white_object.jpg`。

### E4：规模实验（patch 0009，`results/e4/`）
- 设置：8 个相机、32 帧；场景为 truck 2.5 M、x1 6.1 M、x4 24.5 M、x9 55.2 M、x16 98.1 M；方法为 R=2、R=4、moment，效果为 dof16 / mbcam48。
- 下表是相对针孔的帧时间：

| 高斯数 | 2.5 M | 6.1 M | 24.5 M | 55.2 M | 98.1 M |
|---|---|---|---|---|---|
| R=2 dof16 | 1.26 | 1.19 | 1.25 | 1.21 | 1.23 |
| R=2 mbcam48 | 1.34 | 1.28 | 1.29 | 1.26 | 1.26 |
| R=4 dof16 | 1.45 | 1.32 | 1.42 | 1.34 | 1.38 |
| R=4 mbcam48 | 1.52 | 1.40 | 1.44 | 1.38 | 1.39 |
| moment dof16 | 0.95 | 1.00 | 1.03 | 1.01 | 1.02 |
| moment mbcam48 | 0.92 | 0.98 | 1.01 | 0.98 | 0.99 |

- 结论：开销是一个与高斯数无关的常数因子。判据 R=2 ≤ 1.30 只有 truck mbcam48 一处没过（1.34）。
- 图：`results/e4/scaling_ratio.png`；数据：`results/e4/scaling_ratio.json`，每个场景的数据在 `results/e4/per_scene/`。

### E8-Q：完整基线集，画质（patch 0008，`results/e8/main_table.md` 上半部分）
- 设置：bicycle c000/c050/c100，dof16 和 mbcam48，GPS 方法 64 帧，参考图复用（9/9）。基线：
  - `gs_pinhole`：3DGS 针孔，gsplat；
  - `accum16/64`：3DGS 累积缓冲，按定义就是参考图；
  - `dofgs`：3DGS 加 DOF-GS 式 CoC，运动模糊版已补；
  - `postdof`：GPS 针孔加后处理景深，分层 gather，CPU 参考实现，只有景深；
  - `moment`：GPS + v1；
  - `r2` / `r4`：我们的方法。

| 方法 | dof16 PSNR / SSIM / LPIPS / FLIP | mbcam48 PSNR / SSIM / LPIPS / FLIP | dof16 裁剪偏差（bike / backrest / white） |
|---|---|---|---|
| 3DGS 针孔 | 21.57 / 0.520 / 0.536 / 0.205 | 18.26 / 0.408 / 0.558 / 0.288 | +0.000 / +0.001 / −0.016 |
| GPS 针孔 | 21.70 / 0.505 / 0.567 / 0.208 | 18.32 / 0.395 / 0.587 / 0.289 | −0.003 / −0.004 / −0.023 |
| 累积缓冲 N=64 | 45.30 / 0.981 / 0.166 / 0.020 | = 参考 | ≈ 0 |
| 3DGS + DOF-GS 式 CoC | 26.38 / 0.933 / 0.221 / 0.137 | 23.02 / 0.854 / 0.233 / 0.166 | +0.026 / −0.001 / +0.118 |
| GPS + 后处理景深 | 32.38 / **0.940** / **0.218** / 0.087 | 不适用 | +0.010 / +0.001 / +0.021 |
| GPS + v1 矩匹配 | 26.84 / 0.832 / 0.478 / 0.119 | 22.76 / 0.769 / 0.456 / 0.158 | +0.045 / +0.008 / +0.253 |
| **GPS + 交错 R=2（ours）** | **36.20** / 0.893 / 0.425 / **0.052** | **36.46 / 0.903** / 0.369 / **0.049** | −0.003 / −0.006 / −0.009 |
| GPS + 交错 R=4 | 36.16 / 0.892 / 0.428 / 0.051 | 35.89 / 0.892 / 0.384 / 0.049 | −0.003 / −0.006 / −0.008 |

- 方案 AI 的决定（daily 2026-10-27 §11-13）：论文里把指标分成两组。
  - **偏差组**：收敛值、裁剪区亮度偏差、FLIP。
  - **方差组**：固定帧数下的 SSIM/LPIPS。
  - 后处理景深和 DOF-GS 是“有偏但无噪”，我们是“无偏但有噪”。
- 图：`results/e8/quality/grids/grid_*.jpg`（9 张裁剪网格）、`results/e8/main_figure.png`、`results/paper_figs/fullframe_*.jpg`（见 §5）。

### E8-QF：画质随帧数变化（patch 0009，`results/e8/quality_vs_frames.{md,png}`）
- GPS 各行（GPS 针孔、moment、r2、r4）补测 256 和 1024 帧，3 个相机；基线是确定性的图，画成水平线。

| dof16 | 64 帧 | 256 帧 | 1024 帧 |
|---|---|---|---|
| **r2** PSNR / SSIM / LPIPS | 36.20 / 0.893 / 0.425 | 40.29 / **0.967** / 0.308 | **42.77 / 0.989 / 0.183** |
| moment | 26.84 / 0.832 / 0.478 | 27.22 / 0.907 / 0.395 | 27.32 / 0.929 / 0.315 |
| 后处理景深（常数） | 32.38 / 0.940 / 0.218 | ← | ← |
| DOF-GS 式（常数） | 26.38 / 0.933 / 0.221 | ← | ← |

| mbcam48 | 64 帧 | 256 帧 | 1024 帧 |
|---|---|---|---|
| **r2** | 36.46 / 0.903 / 0.369 | 40.70 / 0.972 / **0.234** | **43.29 / 0.992 / 0.097** |
| moment | 22.76 / 0.769 / 0.456 | 22.91 / 0.833 / 0.362 | 22.95 / 0.851 / 0.277 |
| DOF-GS 式（常数） | 23.02 / 0.854 / 0.233 | ← | ← |

- 结论：
  - 我们的 SSIM 在 256 帧时反超（dof16 0.967 对 0.940）；LPIPS 在 1024 帧时反超（0.183 对 0.218 / 0.221），mbcam48 在 256 帧时就与 DOF-GS 持平（0.234 对 0.233）。
  - moment 的 PSNR 停在 27.3 / 23.0 dB（偏差上限）。它的 SSIM/LPIPS 继续变好只是因为噪声在下降。
- 注意：
  - 1024 帧约 8 秒，不是实时，这组实验只用来说明偏差和方差的权衡。
  - 43 dB 附近已经接近参考图自身的 Monte Carlo 噪声（accum64 对 256 为 45.3 dB）。
  - 64 帧的点用 0008 二进制，256/1024 帧用 0009。两者的差别仅限于 FMA 合并造成的个别像素（P9 §2），对统计结果没有影响。

### E8-S：完整基线集，速度（patch 0009，`results/e8/main_table.md` 的 Speed detail，`results/e8/speed/<tag>/`）
- 设置：8 个相机、32 帧、8 帧预热，见 §2.4。98.1M 高斯时没有任何方法 OOM（A100 80 GB）。
- 下表是每帧 GPU 时间（ms），景深 dof16 / 相机运动 mbcam48。累积缓冲的“一帧”包含 N 次完整渲染：

| 方法 | truck 2.5M | x1 6.1M | x4 24.5M | x9 55.2M | x16 98.1M | 显存（x16） |
|---|---|---|---|---|---|---|
| 3DGS 针孔（gsplat） | 8.9 | 10.5 | 17.7 | 23.9 | 30.2 | 12.3 GB |
| GPS 针孔 | 7.6 | 4.45 | 6.55 | 8.98 | 12.4 | 10.1 GB |
| 3DGS 累积缓冲 N=16 | 137 / 137 | 162 / 162 | 281 / 281 | 367 / 355 | 502 / 482 | 12.3 GB |
| 3DGS 累积缓冲 N=64 | 547 / 549 | 647 / 647 | 1125 / 1121 | 1459 / 1418 | 2051 / 1912 | 12.4 GB |
| 3DGS + DOF-GS 式 CoC | 16.4 / 17.6 | 26.5 / 28.3 | 76.1 / 90.7 | 152 / 176 | **266 / 300** | 28.5 GB |
| GPS + v1 矩匹配 | 7.1 / 6.9 | 4.45 / 4.37 | 6.75 / 6.63 | 9.06 / 8.84 | 12.6 / 12.3 | 10.1 GB |
| **GPS + 交错 R=2（ours）** | 9.5 / 10.1 | 5.31 / 5.70 | 8.19 / 8.47 | 10.9 / 11.3 | **15.2 / 15.6** | 10.1 GB |
| GPS + 交错 R=4 | 11.0 / 11.4 | 5.88 / 6.22 | 9.31 / 9.49 | 12.1 / 12.5 | 17.1 / 17.2 | 10.1 GB |

- 相对 GPS 针孔：
  - ours R=2：1.19–1.34 倍，与规模无关；
  - DOF-GS 式：2.2 倍（truck）→ 5.9 → 11.6 → 17.0 → **21.5 倍**（x16 景深；运动模糊 24.2 倍），显存是我们的 2.8 倍；
  - 累积缓冲 N=64：73–172 倍。
- **单帧时间和收敛时间要分开说（必须写进论文）**：
  - 我们单帧 5–15 ms，可以交互，但一帧是 1 spp 的随机帧，64 帧才到约 36 dB。
  - 为此补测了低 N 的累积缓冲（`results/e8/accum_lowN.md`，换了种子，3 个相机 × 2 个种子）：N=4/8/16/32 时 dof16 为 28.5 / 32.2 / 36.7 / 40.7 dB，mbcam48 为 28.5 / 33.0 / 39.5 / 46.5 dB。
  - 所以要出**一张约 36 dB 的静态图**：累积缓冲 N=16 只要 162 ms（x1）/ 502 ms（x16），我们 64 帧要 340 ms / 约 970 ms，**累积缓冲快约 2 倍**。
  - 这是 GPS 本身的特性，不是我们引入的：GPS 针孔 64 帧要 285 ms，gsplat 针孔一张只要 10.5 ms。
  - 合理的定位是：在 GPS 的交互式、渐进累积渲染里（单帧比 3DGS 快 2.4 倍，大场景同样如此），以 1.2–1.3 倍的单帧代价加入物理正确的景深和运动模糊，并收敛到参考图。论文的说法怎么定由方案 AI 决定（daily 10-27 §18）。


### E9：时间对画质曲线（patch 0009，`eval/configs/e9_time_to_quality.yaml`，`results/e9/`）
- 目的（daily 10-27 §18 第 16 条）：在同等 GPU 时间下比较各方法的画质。规模取 6.1M（真实 bicycle）和 98.1M（x16）两档。
- 设置：
  - 画质和计时都在同一场景、同样 3 个相机上测（q6m/q98m 测画质，t6m/t98m 计时，计时协议同 E8）。
  - GPS 方法测 1/4/16/64/256/1024 帧，时间 = 帧数 × 实测单帧时间。
  - 3DGS 累积缓冲：N = 1/4/16/64，单独渲染两组种子（1001/1002），不使用参考图自己的样本；时间 = N × 实测 3DGS 针孔单次时间。实测的 N=16（6M 175 ms，98M 547 ms）与 16 × 针孔一致。
  - DOF-GS 式：一张图，实测时间。
  - 后处理景深：CPU 实现，没有时间，只在 6M 图上画一条水平参考线（E8 数据）。
- **截断问题（重要）**：
  - GPS 有 CoC 截断（`coc_max_px` = 64）和运动截断（`motion_max_px` = 256），参考图两者都没有。
  - x16 场景自动对焦在 z_f ≈ 129，最近的内容在 z ≈ 4，近处的 CoC 半径和位移达到几百甚至上千像素，被截断后所有 GPS 方法都停在偏差上限：R=2 只有 24.7 dB（景深）/ 25.0 dB（运动），1024 帧也一样。
  - 因此 E9 另加了不截断的效果 `dof16nc` / `mbcam48nc`（截断设为 100000，与参考图定义一致），两组结果都保留。
  - 论文曲线用 nc 版本：`results/paper_figs/time_to_quality_{6M,98M}.png`；带截断的版本是 `*_clamped.png`，数据在 `time_to_quality_clamped.md`。
- 主要数据（nc，3 个相机平均）：

| 规模，效果 | ours R=2：帧数 → 时间 / PSNR | 3DGS 累积缓冲：N → 时间 / PSNR | DOF-GS 式 | v1 上限 |
|---|---|---|---|---|
| 6M dof16 | 16 → 102 ms / 30.8；64 → 408 ms / 36.3；1024 → 6.5 s / 43.1 | 4 → 45 ms / 28.5；16 → 181 ms / 36.7；64 → 725 ms / 44.8 | 28 ms / 26.4 | 27.3 |
| 6M mbcam48 | 16 → 109 ms / 31.1；64 → 436 ms / 36.5；1024 → 7.0 s / 43.1 | 16 → 181 ms / 39.4；64 → 725 ms / 52.4 | 28 ms / 23.0 | 22.9 |
| 98M dof16 | 4 → 92 ms / 24.5；16 → 369 ms / 30.8；64 → 1.48 s / 36.4；1024 → 23.6 s / 42.8 | 4 → 136 ms / 23.6；16 → 546 ms / 30.6；64 → 2.18 s / 37.0 | 286 ms / 19.1 | 21.7 |
| 98M mbcam48 | 16 → 292 ms / 32.0；64 → 1.17 s / 37.4；1024 → 18.7 s / 43.1 | 16 → 546 ms / 33.8；64 → 2.18 s / 42.8 | 286 ms / 19.9 | 20.5 |

- 结论：
  - **6M**：起步阶段（约 25 ms，4 帧）我们和累积缓冲相当，之后累积缓冲在 PSNR 上领先，与 E8-S 一致，是 GPS 的固有特性。
  - **98M：曲线交叉。** 景深在整条曲线上都是我们更好（同样时间 PSNR 高约 1–2 dB，FLIP 也更低）；相机运动在约 1 秒以内是我们领先，之后被累积缓冲追上。
  - DOF-GS 式在 98M 上要 286 ms，只有 19–20 dB；v1 停在 20–22 dB。
- **不截断的代价**：
  - 98M：R=2 单帧 23.1 ms（景深）/ 18.2 ms（运动），是 GPS 针孔 12.1 ms 的 1.91 / 1.51 倍（带截断时 15.2 / 15.5 ms）。近处内容的模糊很大，类的并集包围盒随之变大。v1 不截断时更慢（30.2 ms，点数暴增）。
  - 6M：基本没有额外开销（6.38 对 6.37 ms）。
  - 这个代价是为正确性付的：带截断时 98M 上停在 24.7 dB。是否把交错采样的默认截断改掉，由方案 AI 决定（daily §19）。
- FLIP 下限约 0.045，是 GPS 和 3DGS 渲染器本身的差异（GPS 针孔 1024 帧对 gsplat 针孔为 0.049），累积缓冲本身就是 3DGS，所以能到更低。
- 图：`results/paper_figs/time_to_quality_6M.png`、`time_to_quality_98M.png`（各 2×2：PSNR/FLIP × 景深/运动，横轴为对数时间，标了 30 fps 和 1 秒）；数据：`results/e9/points.csv`、`results/e9/time_to_quality.md`。

### 主图左下角红斑的核对（`results/paper_figs/spot_check_c050_dof16.png`）
- 方案 AI 原以为是渲染器固有差异，**核对后结论是 CoC 截断造成的**。
- 在同一区域（c050，测量框 [389, 1062, 509, 1182]，长椅左边很近的植物）：
  - GPS 针孔对比 gsplat 针孔：亮度偏差 −0.003、44.8 dB，没有斑；
  - ours R=2（截断 64 px）：+0.0167、31.2 dB（256 帧和 1024 帧一样）；
  - ours R=2（不截断）：−0.0020、42.6 dB，全图 PSNR 38.15 → 38.74，单帧时间 7.74 → 7.99 ms。
- **图注写法**：“左下角残留的小块误差来自实现中的 CoC 截断（64 px），参考图不截断；去掉截断后消失（见补充材料）。”


---

## 4b. 不截断重跑（patch 0010，**当前主结果**，daily 10-27 §22–25）

patch 0010 把默认值改成不截断（`coc_max_px = motion_max_px = 0`），与参考图的定义一致；DOF-GS 式和后处理景深基线也不截断。E3、E8 画质、E8 画质随帧数、E4、E8 速度都用 0010 二进制重跑了，配置里显式写了 0。

**论文的表和图以本节为准。** §4 中带截断（0008/0009）的 E3、E4、E8 数字已被取代，表格另存在 `results/clamped_0009/`，作为补充材料说明截断造成的偏差。E9（§4）本来就有不截断的 nc 版本，用 0009 跑、截断参数显式设为 100000，与 0010 等价。

### E3（nc）：前景裁剪区，64 帧，括号里是亮度偏差

| 裁剪 | moment | **ours R=2** | R=4 | DOF-GS 式 |
|---|---|---|---|---|
| c050 dof16 white_object | 10.06（+0.243） | **35.20**（−0.008） | 34.94（−0.009） | 12.67（+0.114） |
| c050 dof16 backrest | 18.34（+0.003） | **36.63**（−0.005） | 36.54（−0.005） | 19.48（−0.003） |
| c000 dof16 bike_frame | 18.92（+0.044） | **36.46**（−0.003） | 36.33（−0.003） | 19.54（+0.025） |
| c050 mbcam48 white_object | 17.30（+0.070） | **36.09**（−0.008） | 35.37（−0.007） | — |
| c050 mbcam48 backrest | 17.66（+0.019） | **36.67**（−0.005） | 36.08（−0.005） | — |
| c000 mbcam48 bike_frame | 12.26（+0.128） | **36.25**（−0.004） | 34.85（−0.004） | — |

- 与带截断时相比，backrest 从 35.42 升到 **36.63**（主图左下角的近处植物就在这个裁剪区里），其余基本不变。
- 结论不变：moment 和 DOF-GS 有多层偏差，我们无偏。
- 图：`results/e3/grids/`、`results/e3/plots/crop_bias.png`（已更新）。

### E8-Q（nc）：主表画质部分（`results/e8/main_table.md`）

| 方法 | dof16 PSNR / SSIM / LPIPS / FLIP | mbcam48 PSNR / SSIM / LPIPS / FLIP | dof16 裁剪偏差（bike / backrest / white） |
|---|---|---|---|
| 3DGS 针孔 | 21.57 / 0.520 / 0.536 / 0.205 | 18.26 / 0.408 / 0.558 / 0.288 | +0.000 / +0.001 / −0.016 |
| GPS 针孔 | 21.70 / 0.505 / 0.567 / 0.208 | 18.32 / 0.395 / 0.587 / 0.289 | −0.003 / −0.004 / −0.023 |
| 累积缓冲 N=64 | 45.30 / 0.981 / 0.166 / 0.020 | 54.61 / 0.998 / 0.032 / 0.005 | ≈ 0 |
| 3DGS + DOF-GS 式 CoC | 26.41 / 0.933 / 0.220 / 0.136 | 23.02 / 0.854 / 0.233 / 0.166 | +0.026 / −0.000 / +0.118 |
| GPS + 后处理景深 | 32.39 / **0.940** / **0.218** / 0.087 | 不适用 | +0.010 / +0.001 / +0.021 |
| GPS + v1 矩匹配 | 26.84 / 0.831 / 0.478 / 0.119 | 22.76 / 0.770 / 0.456 / 0.157 | +0.045 / +0.008 / +0.252 |
| **GPS + 交错 R=2（ours）** | **36.29** / 0.893 / 0.425 / **0.051** | **36.45 / 0.904** / 0.369 / **0.050** | −0.003 / −0.005 / −0.008 |
| GPS + 交错 R=4 | 36.24 / 0.892 / 0.428 / 0.050 | 35.88 / 0.892 / 0.384 / 0.049 | −0.003 / −0.005 / −0.008 |

- 在 bicycle 上，不截断的 R=2 比带截断时多 +0.09 dB（景深），运动模糊不变；基线基本不变。

### E8-QF（nc）：画质随帧数变化（`results/e8/quality_vs_frames.{md,png}`）

| R=2 | 64 帧 | 256 帧 | 1024 帧 |
|---|---|---|---|
| dof16 PSNR / SSIM / LPIPS | 36.29 / 0.893 / 0.425 | 40.49 / **0.968** / 0.308 | **43.06 / 0.989 / 0.183** |
| mbcam48 | 36.45 / 0.904 / 0.369 | 40.65 / 0.972 / **0.234** | **43.13 / 0.992 / 0.097** |

- 反超关系与带截断时一样：SSIM 在 256 帧时超过后处理景深的 0.940；LPIPS 在 1024 帧时超过 0.218 / 0.220 / 0.233。
- moment 停在 27.3 / 23.0 dB。

### E4 / E8-S（nc）：速度与 CoC 大小（`results/e4/`、`results/e4/coc_stats.md`、`results/e8/main_table.md`）

每个场景取 8 个相机的中位数。CoC 是半径（输出像素），按不透明度加权取分位数；“> 64 px” 指被旧截断截到的高斯所占比例。

| 场景 | z_f | CoC p50 / p95 / max | > 64 px | 运动 p95 / max | R=2 景深 / 针孔 | R=2 运动 / 针孔 | R=4 景深 / 运动 | v1 景深 | DOF-GS 式景深 |
|---|---|---|---|---|---|---|---|---|---|
| truck 2.5M | 5.6 | 11.5 / 24.7 / 222 | 0.0 % | 97 / 493 | 1.28 | 1.34 | 1.48 / 1.52 | 0.94 | 2.17 |
| x1 6.1M | 5.3 | 7.1 / 20.2 / 50 | 0.0 % | 82 / 147 | **1.19** | 1.27 | 1.33 / 1.39 | 1.00 | 5.90 |
| x4 24.5M | 45.8 | 4.7 / 205 / 377 | 15.8 % | 458 / 801 | 1.35 | 1.35 | 1.62 / 1.51 | 1.41 | 11.4 |
| x9 55.2M | 60.1 | 2.4 / 358 / 617 | 17.6 % | 765 / 1282 | 1.46 | 1.36 | 1.77 / 1.49 | 1.72 | 17.0 |
| x16 98.1M | 91.0 | 4.3 / 407 / 817 | 10.1 % | 863 / 1682 | **1.51** | 1.39 | 1.97 / 1.52 | 2.20 | **22.3** |

- 单帧毫秒数（景深 / 运动）：ours R=2 在 x16 上是 18.7 / 17.2 ms（带截断时 15.2 / 15.6），GPS 针孔 12.4 ms，DOF-GS 式 275 / 300 ms，3DGS 针孔 30.2 ms，累积缓冲 N=16 为 502 ms、N=64 为 2052 ms。完整表在 `results/e8/main_table.md` 的 Speed detail。
- 质量评测用的 bicycle 3 个相机：z_f 5.2，CoC p50 / p95 / max = 7.0 / 19.6 / 54 px，没有任何高斯超过 64 px（`results/e8/coc_stats_quality.md`）。
- **开销和 CoC 大小的关系（论文这样写）**：
  - 模糊适中时（真实场景，CoC p95 约 20–25 px），R=2 是 GPS 针孔的 **1.19–1.34 倍**；
  - 平铺的大场景深度范围极大（z_f 46–91，近处只有 z ≈ 3），CoC p95 达到 200–400 px，开销随之升到 **1.35–1.51 倍**（景深）/ 1.35–1.39 倍（运动）。
  - 与带截断时的“与规模无关的常数”不同，现在的增长来自 CoC 变大，不是高斯数本身：x1 和 truck 的高斯数差 2.4 倍，开销却相同。
  - v1 不截断时点数会随 CoC 暴增（x16 上 2.2 倍）；DOF-GS 式随规模从 2.2 倍涨到 22 倍。
- E4 的图 `results/e4/scaling_ratio.png` 已用不截断的 5 个场景重画。`run_e3_e4.sh` 的通配符会把改名后的 `*_clamped` 目录也匹配进去，所以是手动指定目录重画的。

### FIG（nc）：整幅对比图已重出（`results/paper_figs/fullframe_*.jpg`）
- `fullframe_c050_dof16.jpg` 左下角的红斑**已经消失**。ours 64 / 1024 帧为 34.70 / 40.85 dB（带截断时 34.44 / 39.92）；v1 为 23.62，DOF-GS 为 24.88，后处理景深为 27.62。
- 主图图注不再需要解释红斑。截断造成的偏差放进补充材料：`spot_check_c050_dof16.png`、`results/clamped_0009/fullframe_c050_dof16.jpg`、`time_to_quality_*_clamped.png`。


### DEMO：10 个并排对比样例（patch 0010，`results/demo/`，2026-10-28）
- 配置 `eval/configs/demo_samples.yaml`：bicycle（相机 0/60/120/170）和 truck（0/80/160/230），每个视角 5 种效果：中景 / 近处 / 远处对焦，相机运动 48 px，物体运动 32 px。
- 每个组合渲染 5 种：3DGS 针孔、GPS 针孔（256 帧）、DOF-GS 式、ours R=2（256 帧）、参考图（累积缓冲 256 / 128 个样本）。
- 结果：40 个组合中，景深和相机运动的 32 个都是 ours 最高（bicycle 40.1–44.2 dB，truck 37.7–43.8 dB；DOF-GS 式 17.9–33.2 dB）。
  - 物体运动的自动运动框在多数视角里几乎是空的，3DGS 针孔就已经 41–100 dB，这时无噪声的基线比我们 256 帧（噪声底约 40 dB）高。所以只选了运动明显的 bicycle c170。
- 选出的 10 个样例和 PSNR 见 `results/demo/README.md`；每个样例一张对比图（带放大区域）、全分辨率单图，以及总图集 `gallery.jpg`。
- 工具：`eval/tools/demo_sheet.py`（对比图、图集、`--teaser`）。

### 论文示意图（`eval/tools/paper_diagrams.py`，2026-10-28）
- `results/paper_figs/fig_teaser.jpg`（Fig. 1）：bicycle c000 的针孔、近焦、远焦、相机运动；远焦前景放大对比 DOF-GS 式（全图 17.8 dB，车架成了不透明白条）、ours（41.6 dB）和参考。
- `fig_bias_1d.png`（Fig. 3a）：一维示意，4 层 α=0.6 重合的前景，CoC 半径 14 px。先模糊再合成在边缘处不透明度为 0.54，参考是 0.40；ours 用同一个镜头样本、取 256 次平均，与参考重合。
- `fig_method_overview.png`（Fig. 3b）：(a) 光圈上的 4 个分层样本；(b) 子像素分类；(c) 一个点样本在各类的候选像素和接受规则；(d) 帧间按 R2 序列平移样本。
- `fig_scaling_ms.png`（Fig. 6）：各方法单帧时间对高斯数（双对数坐标），标出每个场景的 CoC p95 和 ours 相对 GPS 针孔的倍数（E8-S 不截断数据）。

---

## 5. 性能工程（补充材料或实现细节一节）

### P8：patch 0008（`results/perf0008/README.md`）
- 寄存器：针孔 kernel 从 0007 的 152 个回到 **51** 个（与 0006 相同）；交错 kernel 46–55 个；local memory 全为 0。
- 针孔和 moment 跟 0006 的比值是 1.000，回退完全消除。
- R=2 / 针孔：1.53–2.03（0007 是 1.7）；R=4：2.0–2.9（0007 是 3.6–3.9）。
- **原因是 warp 分歧**：
  - 每个 xy 被接受的类数近似服从 Binomial(R², 1/R²)；
  - warp 要等接受数最多的那个 lane，所以每个 xy 平均要执行完整 splat 体 R=2 约 2.9 次、R=4 约 3.4 次；
  - 实测 splat 阶段是针孔的 2.3 倍（R=2）和 3.4 倍（R=4）。
- 诊断构建：
  - 只处理第一个命中类（有偏，只能当开销下界）：1.00–1.12 倍；
  - 每线程工作队列：更慢。
- 帧间采样器 `random` 和 0007 不是逐位一致（0.002–0.09% 像素），可能因为 0008 对交错采样关掉了即时溅射。方案判断可以接受。

### P9：patch 0009，warp 协作压缩（`results/perf0009/README.md`）
- 寄存器：压缩实例 54–60 个，静态 shared memory 13–15 KB，local memory 全为 0。
- **R=2 / 针孔**（3 个相机，64 帧，压缩开）：

  | 效果 | c000 / c050 / c100 | 0008（压缩关） |
  |---|---|---|
  | dof16 | 1.23 / 1.31 / 1.19 | 1.79 / 2.02 / 1.67 |
  | dof4 | 1.19 / 1.24 / 1.15 | — |
  | mbcam48 | 1.32 / 1.37 / 1.28 | 1.61 / 1.73 / 1.53 |
  | mbobj32 | 1.19 / 1.21 / 1.16 | 1.15 / 1.15 / 1.14 |
  | R=4 dof16 / mbcam48 | 1.31–1.54 / 1.41–1.56 | 2.25–2.91 / 2.00–2.38 |

- 判据分级：目标 ≤ 1.3，可接受 ≤ 2.0。景深平均达标，相机运动在 1.3 附近。
- `GPSDOF_COMPACT_BATCH 1`：景深更差，物体运动稍好，所以保留默认的 2。
- **PFM 不是逐字节一致**：开/关压缩时 18 个任务里有 11 个不同，每张图只有几个像素，最大差 0.06。
  - 各自重复运行都确定；关压缩时等于 0008。
  - 用 `-fmad=false` 编译后 18/18 全部一致，所以原因是两条路径的 FMA 合并方式不同，不是逻辑错误。
  - 修法（写成显式 `__fmaf_rn` / `__fmul_rn`）待方案 AI 决定；`-fmad=false` 会让全局慢约 5%。
- Nsight Compute 用不了：容器没有读取 GPU 性能计数器的权限。

---

### P10：patch 0010（FMA 确定性 + 默认不截断，`results/perf0010/README.md`）
- 六项核对全部通过：
  1. 压缩开/关 PFM 36/36 逐字节一致（0009 时是 7/18）；
  2. 帧时间 0010/0009 = 0.996–1.007；
  3. 针孔和 moment 与 0009 逐字节一致（显式写同样的截断参数时）；
  4. 寄存器变化不超过 1 个，local memory 为 0；
  5. 不写截断参数 = 显式写 0 = 写 100000；
  6. 两个基线脚本都把 0 当作不截断。

## 6. 论文 / 补充材料可用的图（清单）

| 建议用途 | 文件 | 内容 |
|---|---|---|
| **时间对画质** | `results/paper_figs/time_to_quality_6M.png`、`time_to_quality_98M.png` | E9：小场景累积缓冲占优，大场景曲线交叉 |
| 红斑核对（补充材料） | `results/paper_figs/spot_check_c050_dof16.png` | 主图左下角的误差来自 CoC 截断 |
| 截断偏差（补充材料） | `results/clamped_0009/`、`results/paper_figs/spot_check_c050_dof16.png`、`time_to_quality_*_clamped.png` | 带截断的旧结果和红斑核对 |
| CoC 统计 | `results/e4/coc_stats.md`、`results/e8/coc_stats_quality.md` | 每个场景的 z_f 和 CoC 分位数 |
| **Fig. 1 teaser** | `results/paper_figs/fig_teaser.jpg` | 针孔 / 近焦 / 远焦 / 运动模糊，以及 DOF-GS 对 ours 对参考的放大 |
| **偏差原理（Fig. 3a）** | `results/paper_figs/fig_bias_1d.png` | 一维示意：先模糊再合成偏不透明 |
| **方法示意（Fig. 3b）** | `results/paper_figs/fig_method_overview.png` | 镜头样本、子像素分类、候选和接受规则、帧间平移 |
| **规模（Fig. 6）** | `results/paper_figs/fig_scaling_ms.png` | 单帧时间对高斯数，标 CoC p95 |
| **demo 图集（补充材料 S8）** | `results/demo/gallery.jpg`、`results/demo/sheet_*.jpg`、`results/demo/full/` | 10 个样例：3DGS / GPS / DOF-GS / ours / 参考 |
| **主图（景深）** | `results/paper_figs/fullframe_c050_dof16.jpg`（nc，没有红斑） | 参考、ours 64/1024 帧、v1、DOF-GS 式、后处理景深，下排是带符号的亮度误差图，标有裁剪框 |
| **主图（运动模糊）** | `results/paper_figs/fullframe_c000_mbcam48.jpg` | 同上（不含后处理景深） |
| 补充：其他相机 | `results/paper_figs/fullframe_c{000,100}_dof16.jpg`、`fullframe_c{050,100}_mbcam48.jpg`、`fullframe_*_pinhole.jpg` | 同上；针孔图只是 GPS 自身误差的参照 |
| **多层偏差特写** | `results/e3/grids/grid_c050_dof16_white_object.jpg` | moment / r2 / r4 / DOF-GS / 参考 × 1/4/16/64 帧 |
| 多层偏差其余裁剪 | `results/e3/grids/grid_*.jpg`、`results/e8/quality/grids/grid_*.jpg` | 靠背、车架，景深和运动模糊 |
| 裁剪区偏差柱状图 | `results/e3/plots/crop_bias.png` | 各方法的 lum_bias |
| **偏差与方差权衡曲线** | `results/e8/quality_vs_frames.png` | PSNR/SSIM/LPIPS/FLIP 随 64/256/1024 帧变化，基线为水平线 |
| 主表图 | `results/e8/main_figure.png` | 由 `eval/plots.py e8_table` 生成（画质 + 速度） |
| 收敛时间核对 | `results/e8/accum_lowN.md` | 低 N 累积缓冲的画质和时间 |
| R 消融和收敛 | `results/e1/plots/psnr_vs_frames_by_method.png`、`r_ablation.png` | 1–64 帧，R=1/2/4、r2_ld、moment |
| 低帧数观感 | `results/e2/grid_*.jpg` | 补充材料：条纹而非重影 |
| 规模曲线 | `results/e4/scaling_ratio.png` | 2.5 M–98 M 高斯的帧时间比 |
| 原型论证 | `results/multilayer/convergence.png`、`profiles_*.png` | CPU 上的无偏性和 v1 偏差下限 |
| 单高斯偏差 | `results/bias/profiles_*.png` | v1 动机（cutoff、Jensen 偏差） |
| 共享样本重影（动机） | `results/shared_sample/ghosting_*.jpg` | 为什么要在屏幕上分层 |
| v1 失败示例 | `results/week1/figs/t4_c050_dof16_gps_ref_diff.jpg` | v1 对参考对差异 |

服务器上还保留着所有原始 PFM（`/dev/shm/gpsdof/runs/<run>/gps/*.pfm`、`ref/`、`baseline_*/`）。如果论文需要别的裁剪、别的帧数或无损 PNG，可以随时重新出图。注意 `/dev/shm` 是内存盘，服务器重启会丢；要长期保留的话需要先拷到 NAS，见 §7。

---

## 7. 复现

```bash
source /data/guanchenhao/gps_dof/env.sh             # PATH、CUDA 12.9、GPU_PICK_ALLOWED=4,5,6,7、TMPDIR、UTF-8
scripts/apply_patches.sh --force && scripts/build_gps.sh   # patches 0001-0009 -> build/gps/build/gps_headless
# E1 / E2
RUNS=/dev/shm/gpsdof/runs T4_RUN=runs/t4_dof_bicycle MB_RUN=/dev/shm/gpsdof/runs/mb_ablation_bicycle scripts/run_e0_e1.sh e1
# E3 / E4
RUNS=... scripts/run_e3_e4.sh e3 ; RUNS=... SYNTH=/dev/shm/gpsdof/synthetic scripts/run_e3_e4.sh e4
# E8
RUNS=... E1_RUN=... E3_RUN=... T4_RUN=... MB_RUN=... scripts/run_e8.sh --quality-only   # / --speed-only / --table-only
python eval/run_eval.py eval/configs/e8_quality_frames.yaml --out $RUNS/e8_quality_frames --reference-from $RUNS/e8_baselines_quality
python eval/tools/quality_vs_frames.py results/e8/quality_vs_frames_raw.csv --out results/e8
python eval/tools/paper_figures.py $RUNS/e8_baselines_quality --extra-run $RUNS/e8_quality_frames --out-dir results/paper_figs
# 性能 A/B
python results/perf0009/bench_compaction.py time <gpu> <out> 3       # compaction on/off
```

原始数据位置：
- 内存盘 `/dev/shm/gpsdof/runs/`：e1_interleave_bicycle、e3_multilayer_bias、e8_baselines_*、e8_quality_frames、e4_scaling_v2_*、mb_ablation_bicycle。
- NAS `Graphics/runs/`：t4_dof_bicycle、t1_bicycle_pinhole。
- 二进制：`/dev/shm/gpsdof/perf/{old (0006), b0007, b0008, batch1, nofma}`。
