# 方案 v2：交错镜头/快门采样（Interleaved Lens & Shutter Sampling）

日期：2026-10-26。作者：方案侧（Claude Fable）。本文件是 W1 之后的**唯一执行依据**，取代 `graphics.md`（Project 文档）第 5 节的主线方法。实现由 Opus 完成（第 4 节），实验由 SSH agent 完成（第 5 节）。

---

## 0. 结论先行

1. W1 的 T4 / 第 8 节实验证明：**逐高斯矩匹配模糊（方案 v1 的主线）对多层叠加的高斯有系统偏差**，前景离焦物偏不透明，不随帧数收敛。推断正确、实验充分、代码没有 bug。偏差来源见第 1 节。
2. **主线方法改为交错采样**（第 2 节）：对薄透镜与快门积分无偏，每帧 R² 个镜头/快门样本，每点期望溅射次数不变，开销等于针孔。它把 SSH agent 验证过的「每帧共享一个样本」（R=1）推广到每帧 R² 个样本，解决低帧数重影。
3. **矩匹配降为基线**。它与 DOF-GS / DoF-Gaussian 一类「逐高斯吹大 CoC 再合成」的方法有**相同的多层偏差**；我们有精确参考，可以第一次定量指出这一点。T4 的偏差图从「失败」变成 related work 的证据。
4. 方案 v1 第 5.4 节的「精确圆盘拒绝采样」**取消**：它只修单高斯的形状误差，修不了多层偏差，而交错采样已经精确。

---

## 1. 偏差从哪里来（写进报告 Method/Discussion）

薄透镜图像是对镜头样本 a 的期望：

```
I(q) = E_a[ Σ_i c_i α_i(q − a·c_i) Π_{j<i} (1 − α_j(q − a·c_j)) ]
```

同一个 a 让**所有**高斯一起移动，各层的覆盖是相关的。方案 v1 先对每个高斯取期望 ᾱ_i = E_a[α_i]，再合成 1 − Π(1 − ᾱ_i)，等于把「乘积的期望」换成「期望的乘积」。两层完全重合的不透明高斯：物理覆盖 E[1 − (1−α)²]，v1 给 1 − (1−E α)²；(1−x)² 凸，所以 v1 偏不透明。GPS 的随机透明度估计 Π(1−α_i) 的前提是各高斯对像素的覆盖**相互独立**；一旦 a 共享，这个前提只在「同一帧所有高斯用同一个 a」时成立——这就是共享样本无偏的原因，也是交错采样的出发点。

DOF-GS、DoF-Gaussian、Cinematic Gaussians 都是逐高斯 CoC 卷积后排序 alpha 混合，同样是「期望的乘积」，同样有这个偏差。报告里要用无偏参考把它量化出来（第 5 节 E3）。

---

## 2. 方法 v2：交错采样

### 2.1 定义

- 渲染缓冲是超采样后的子像素网格（GPS 默认 2×2）。取整数 R ≥ 1，定义子像素 (x, y) 的**类** s(x, y) = (x mod R, y mod R) ∈ {0..R²−1}。
- 每帧在主机端生成 R² 个分层样本：镜头位置 a_s（单位圆盘，半径 A），快门时刻 t_s ∈ [0, 1]。分层方式见 2.4。
- 对高斯 i，类 s 下的「虚拟针孔高斯」：
  - 均值 μ_{i,s} = μ_i + a_s · c_i，其中 c_i = f_px · |1/z_i − 1/z_f|（与 v1 相同；f_px 为渲染缓冲像素焦距，x/y 各一个）。注意 a_s 带符号、c_i 带符号的写法：μ_{i,s} = μ_i + f_px · a_s · (1/z_f − 1/z_i)，与 `reference/cameras.py::lens_camera` 的方向约定一致（已用 ±0.07 偏移对拍验证）。
  - 运动模糊：μ_{i,s} = p_open + t_s · (p_close − p_open)（屏幕空间线性插值；深度同样插值）。
  - 协方差 Σ_i、不透明度 α_i、截断阈值 1/255、点数 λ_i **全部用针孔原值**。不做矩匹配、不缩放 α、不缩放 cutoff。
- 溅射规则：GPS 为高斯 i 采出一个点的标准正态偶 xy 后，对每个类 s 计算候选落点 pixel_s = floor(μ_{i,s} + L·xy)，**只有当 s(pixel_s) = s 时**才把这个点溅射到 pixel_s（深度、颜色、1/255 拒绝、tile 边界全部按「均值为 μ_{i,s} 的针孔高斯」处理）。

### 2.2 为什么无偏

固定类 s。类 s 的子像素收到的、来自高斯 i 的点，是「以 μ_{i,s} 为均值的针孔 GPS 采样」限制在类 s 像素上的结果：强度 λ_i · p_i(q − a_s c_i) · A。所有高斯在类 s 上使用**同一个** a_s。因此类 s 的像素集合恰好是「相机平移 a_s 的 GPS 针孔渲染」——这正是 SSH agent 用 `frame_cameras` 验证过的共享样本估计器（64 帧 36 dB，与模糊大小无关），只是现在 R² 个这样的估计器交错地占据同一帧的不同子像素。盒式滤波把一个输出像素内的 R² 个类（R ≤ ss 时）或邻域内的类平均，再加帧间累积，收敛到薄透镜积分。GPS 自身的 Li₂ 修正、泊松点数、随机透明度全部原样成立，因为每个类内部就是一次普通的 GPS 渲染。

近似仅有一处，与共享样本相同：相机平移 a_s 后高斯的 2D 协方差有 O(|a|/z) 的相对变化，我们只移动均值。`frame_cameras` 对拍 35.6–35.8 dB ≈ 针孔对拍 35.7 dB，说明可忽略。

### 2.3 为什么开销不变

每个采样点有 R² 个候选，候选 s 被接受的条件是 pixel_s 落在类 s 上；当高斯足迹 ≳ 1 像素时各候选的类近似均匀，接受概率各 1/R²，**期望溅射次数 = 1**。额外成本是 R² 次「乘加 + floor + 取模」，没有额外原子操作，λ 不变。近焦（c_i → 0）时 R² 个候选落到同一子像素，恰好一个被接受，退化为针孔 GPS。

### 2.4 分层样本

- 镜头：对 R×R 格子做抖动采样，concentric map 映射到单位圆盘，乘光圈半径 A。每帧做一次随机旋转（Cranley–Patterson），使类 s 不总是拿到同一个格子。
- 快门：R² 个等分区间内抖动。
- 景深 + 运动模糊同时开启时：a_s 与 t_s 用同一个格子序号但**独立置乱**（避免 a 与 t 相关）。
- 样本在主机端生成，放在 `__constant__` 内存（R² ≤ 16）。**帧间低差异（patch 0008）**：CP 平移取 R2 序列第 f 项（f 为帧号，加每次运行的随机偏移），快门全局相位 o_f = frac(f·0.618034 + u_run)；格内抖动与置换仍用 splitmix64(frame_seed)。

### 2.5 参数

- R ∈ {1, 2, 4}。R=1 即共享样本；R=2 用 GPS 现有 2×2 子像素，每输出像素每帧 4 样本；R=4 在 2×2 超采样下图案覆盖 2×2 输出像素，每帧 16 样本（邻域交错）。**E1/E2 结论：默认 R=2**（画质不差于 R=4，更便宜）。
- 可选扩展（二期，不在本轮）：把 GPS 的 `numPasses` 层也作为类的维度，类数 = R²·numPasses。

### 2.6 低帧数平滑（可选，二期）

若 R=4 在 1–4 帧时仍有可见颗粒/重影，加「格内残余模糊」：类 s 用格子中心的 a_s，再对高斯做半径 c_i/R 的矩匹配残余模糊（v1 公式，Σ_b = Σ + (c/R)²/4 · I，α 质量守恒）。偏差随 1/R 单调下降，R→∞ 为精确。只有 E2 显示需要时才做。

---

## 3. 新颖性表述（替换 graphics.md 第 7 节）

> 我们给出第一个对 3D Gaussian Splatting 的薄透镜景深与快门运动模糊**无偏**的实时光栅化方法。关键观察：在无排序的 Gaussian Point Splatting 中，每个点的目标像素由镜头样本决定、而镜头样本又应由目标像素决定——这是三角形随机光栅化里不存在的不动点问题；我们用子像素类枚举精确地解掉它，使每帧得到 R² 个镜头样本而不增加任何溅射开销。我们同时证明并量化了逐高斯 CoC 模糊（DOF-GS 一类方法）在多层高斯上的系统偏差。

对应报告三条贡献：(1) 交错采样方法与无偏性论证；(2) 逐高斯模糊的多层偏差分析与量化；(3) 2.5M–100M 高斯上的实时扩展性实验。

---

## 4. 实现任务（Opus）

### 4.1 patch 0007：交错采样 kernel

在 `build/gps`（apply_patches 后的树）上实现，导出为 `patches/0007-gps-dof-interleaved-lens-shutter-sampling.patch`。

- `src/dof/camera_effects.cuh`
  - `CameraEffectsSettings` 加：`int interleave_R = 4;`（1/2/4）、`bool interleaved = true;`（false = 走 v1 矩匹配基线）。
  - `CameraEffectsParams` 加：`int interleaved; int R; glm::vec2 lens[16]; float shutter[16]; glm::mat4 vp_open;`（已有）。
  - 主机函数 `make_samples(settings, frame_seed)`：按 2.4 生成 R² 个样本写入 params。
  - 设备函数 `class_of(int x, int y, int R)`、`shifted_mean(params, s, mu_pinhole, depth, p_open, p_close)`。
- `gaussian_point_splatting.cu`
  - `loadAndTransformGaussian`：`interleaved` 为真时**不调用** `blur_footprint`；输出针孔的 μ、Σ、det、α_scale=1、cutoff=1/255，另外输出 p_open（相机/物体运动时）。预处理里的视锥剔除和 `compute2DGaussianBounds3DGS` 用**所有类的并集**包围盒（μ ± max_s|a_s|·c 再加 motion 范围）。
  - `splatGaussianPoint`：在采样循环里，每个 xy 对 s = 0..R²−1：算 μ_{i,s}（2.1）、pixel_s、判 `class_of(pixel_s) == s`、按均值 μ_{i,s} 重算 tile 边界与 delta、1/255 拒绝、深度 `view_z_s`（运动模糊下插值），然后 atomicMin。R=1 时退化为单次。**不要**改点数 λ、K 分组、工作分配。
  - 保留 v1 路径（`interleaved=false`）原样，作为基线。
- CLI / headless / GUI
  - CLI：`--interleave R`、`--no-interleave`。
  - headless 作业字段：`"interleave": 4`、`"method": "interleaved" | "moment"`。缺省 interleaved。`frame_cameras` 保留。
  - GUI：Camera effects 标签页加 R 下拉与方法开关。
- 剔除：遮挡剔除在模糊开启时默认关（与 v1 一致）；BVH 层级剔除在相机运动时绕过（与 v1 一致）；景深下 BVH 剔除的视锥按最大镜头偏移外扩，若实现麻烦则景深下也绕过并记录。
- 验证（本机无 GPU 也要做）：
  1. `prototype/gps_proto.py` 加 `interleaved(R)` 模式；新建 `prototype/test_multilayer.py`：2–8 层重合/错位的不透明高斯 + 圆盘卷积参考（对 a 做 ≥1024 样本解析叠加），比较 v1 矩匹配、共享样本（R=1）、交错 R=2/4 的收敛 RMSE 与不透明度质量。预期：交错与共享样本无偏（RMSE → 0 随 spp），v1 偏不透明。这是 T3b。
  2. `tests/test_camera_effects_parity.py` 扩到 `shifted_mean` 与样本生成（主机 C++ 与 Python 对拍）。
  3. clang 语法检查通过；patch 能在干净 clone 上 `git am`。
- `docs/math.md` 加第 11 节「交错采样」（本文件 1–2 节的英文版），并在第 3–7 节开头标注「v1 基线」。

### 4.2 评估侧

- `eval/configs/` 新增：
  - `e1_interleave_bicycle.yaml`：dof4/8/16 × mbcam16/48 × mbobj32，method ∈ {interleaved R=1,2,4; moment}，帧数 1/4/16/64，3 个相机。
  - `e3_multilayer_bias.yaml`：复用 T4 相机，method ∈ {moment, interleaved R=4, dofgs_gsplat 基线}，输出前景 crop 的误差统计。
- `eval/plots.py` 加：PSNR vs 帧数（按方法分线）、R 消融、前景 crop 误差条形图。
- `eval/tools/shared_sample.py` 保留作为交叉验证：interleaved R=1 的 64 帧结果应与它一致（±0.3 dB）。

### 4.3 提交规范

- 分支 `dof`，每个子任务一个 commit，commit message 写验证方式；完成后合并到 `main` 并更新 `README.md` 与 `docs/progress_log.md`。
- 作者：`GuanChenhao323 <chengu323@gmail.com>`。

---

## 5. 实验任务（SSH agent，patch 0007 合入后）

| 编号 | 内容 | 通过标准 / 产出 |
|---|---|---|
| E0 | 编译 patch 0007；`interleaved R=1` 与 `shared_sample.py --sampler random` 在 c000 mbcam48 / c050 dof16 上 64 帧对拍 | **已通过（2026-10-26）**：采样方式一致、≥3 种子平均后差 ≤ 0.3 dB（实测 −0.07 / −0.01） |
| E1 | `e1_interleave_bicycle.yaml`：R=1/2/4 vs moment vs 参考，1/4/16/64 帧 | **画质已通过**（64 帧 R=2 35.7–36.3 dB、与模糊无关）；**速度未通过**：patch 0007 让针孔回退 65–70%（寄存器 51→152），R=2 为 1.7×。修正后判据：针孔/moment 回退 ≤ 3%，R=2 ≤ 1.3× 针孔，R=4 只报告。**默认 R=2** |
| E2 | 低帧数观感：1/4/16 帧的 crop 图（R=1/2/4/moment/参考），同一布局 | 判断 R 默认值；决定是否做 2.6 |
| E3 | 多层偏差量化：前景离焦区域 crop 的均值偏差、RMSE，方法 ∈ {moment, DOF-GS 式基线, interleaved R=4}，参考为累积缓冲 | 一张条形图 + 一张三联 crop；这是 related work 的核心证据 |
| E4 | 规模：平铺 bicycle ×1/4/9/16 + truck，pinhole / dof16 R=2 / mbcam48 R=2，关遮挡剔除 | 帧时间曲线；R=2 开销 ≤ 30%。**等 patch 0008 修好 kernel 后再跑** |
| E5 | 后处理 DoF 基线（`postprocess_dof.py`）在 T4 相机上出图与指标 | 完成基线三件套 |
| E6 | Demo 素材：headless 渲染相机路径（固定对焦拉光圈、固定光圈拉对焦、摇镜头运动模糊）各 10 秒，R=4 + 时域累积 | 帧序列 + ffmpeg 拼视频 |
| E7 | 消费级显卡复核（若能拿到 RTX 40 系）：E0/E4 的帧时间与遮挡剔除开关 | 一张对比表 |
| **E8** | **完整基线集**（报告 Results 的主表，画质 + 速度同表）：见下方 5.1 | 一张「方法 × {PSNR/SSIM/LPIPS @64 帧, 前景 crop 偏差, 帧时间 @ 6M / 25M / 55M / 98M 高斯}」的总表 |

### 5.1 E8 基线集定义

报告里的对比对象必须是公开方法，v1 矩匹配只作为消融。E8 的每一行都在同一组相机（T4 的 c000/c050/c100 + 规模实验的 8 个相机）、同一参考图、同一帧数（64）上评估：

| 行 | 渲染器 | 效果实现 | 用途 | 需要补的 |
|---|---|---|---|---|
| 3DGS pinhole | gsplat | 无 | 画质下限；速度基准 | 规模实验的 gsplat 计时（x1/x4/x9/x16 + truck，预期 25M 以上显存或时间崩） |
| GPS pinhole | GPS 0006 二进制 | 无 | 画质下限；速度基准 | 已有 |
| 3DGS accumulation buffer | gsplat × N 次镜头/快门样本平均 | 参考图生成器 | 无偏但 N 倍开销 | N=16/64 的计时（每高斯数一行） |
| 3DGS + DOF-GS-style CoC | gsplat，逐高斯放大协方差后排序混合（`eval/baselines/dofgs_gsplat.py`） | 最接近的已发表方法 | 画质 + 速度；大场景上的 tile 爆炸 | 平铺大场景上的计时与画质；运动模糊版本（协方差加 dd^T/12） |
| GPS + post-process DoF | GPS 针孔 + 深度驱动的屏幕空间 gather 模糊（`eval/baselines/postprocess_dof.py`） | 游戏常规做法 | 画质（边界错误）+ 速度 | 全部未跑 |
| GPS + v1 moment matching | GPS `method: moment` | 消融（同渲染器逐高斯模糊） | 已有 E1 |
| **GPS + interleaved R=2（ours）** | GPS `method: interleaved` | — | E1 画质已有；速度等 0008 |

速度列统一用 1920×1080、2×2 超采样（gsplat 用等效分辨率）、关遮挡剔除、同一张 GPU、同一相机路径的中位数帧时间；显存一并记录。画质列用 bicycle 的 3 个相机；速度列用平铺系列 + truck。


仍然有效的既定决定：T4 视觉判据改为「与参考一致：前景离焦物半透明、无 NaN 无黑洞」；大场景用平铺 bicycle + truck，同时给 GPS 作者发邮件询问 Opole / 教堂数据（E 负责）；遮挡剔除默认关、报告说明 A100 结果；颜色空间按 3DGS 空间平均。

---

## 6. 对 SSH agent 六个问题的答复

1. 偏差怎么处理：选第 2 节的交错采样（a 的推广），不选 (b)/(c)；(b) 的残余模糊只作为二期可选。
2. T4 判据：改，按你的建议。
3. 大场景：平铺 + truck，并邮件作者。
4. T3 多层配置：补，由 Opus 做（4.1 验证 1）。
5. 主线改为共享样本类估计器：是，且升级为交错版本；矩匹配作基线。
6. 遮挡剔除：默认关；若能找到 RTX 40 系就复核（E7），否则报告里注明。

---

## 7. 时间线调整

| 周 | 新目标 |
|---|---|
| W1 余下（10/27–11/1） | Opus：patch 0007 + T3b + math.md；SSH：E0、E1 |
| W2（11/2–11/8） | E2、E3、E5；决定 R 默认值与是否做 2.6；related work 初稿（含多层偏差论证） |
| W3（11/9–11/15） | E4、E6；report Method 章节成稿（第 1–2 节扩写） |
| W4（11/16–11/22） | 自拍场景、E7、补实验；proposal 视频剪辑 |
| W5（11/23–11/30） | proposal 提交 |

分工不变：A 跟 Opus 的 patch 并负责最终 CUDA 性能；B 负责第 1–2 节的推导与 T3b 解读；C 负责 E1–E5 的图表；D 负责 E6 与 GUI；E 负责数据、邮件与写作。
