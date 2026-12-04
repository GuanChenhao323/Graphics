# 进度记录 / Progress log

每完成一步就在这里追加一条：做了什么、怎么验证的、还缺什么。最新的在最上面。

---

## 2026-12-04 — 实验设计第二轮精简（方案修订）

- [实验设计](experiment_supplement_plan.md) 与 [PDF](experiment_supplement_plan.pdf) 仅保留三张表：原始方法主表、采样组织及单项联合扩展、GPU 执行一致性与资源。
- 主表只比较 3DGS、GPS、DOF-GS、DoF-Gaussian、Ours；项目内变体移出主表。联合效果只保留 Ours 完整方法的一项扩展。
- 删除全部耗时表与耗时列，PDF 仅保留效率文字；原始数据、接入前提与精简范围见 [GitHub 修改与实验记录](experiment_plan_revision_record.md)。
- 本次未运行新的 GPU 实验；新增 baseline 与消融均待测。交付前复核已有数值和 PDF 分页 / 排版。

---

## 2026-10-28（SSH agent）— 不截断重跑完成（patch 0010）

详见 [`docs/daily/2026-10-28.md`](daily/2026-10-28.md) 和 [`docs/experiments_record.md`](experiments_record.md) §4b（当前主结果）。

- 主图红斑消失（c050 dof16：64 / 1024 帧 34.70 / 40.85 dB）。E3 结论不变，backrest 裁剪区 35.42 → 36.63。E8 主表 R=2 为 36.29 / 36.45 dB。
- 速度随 CoC 增长：真实场景（CoC p95 约 20–25 px）R=2 为 1.19–1.34 倍；平铺大场景（CoC p95 200–400 px）为 1.35–1.51 倍；DOF-GS 式 2.2 → 22 倍。CoC 统计在 `results/e4/coc_stats.md`。
- 带截断的旧结果在 `results/clamped_0009/`。实验部分全部完成。

---

## 2026-10-27 — patch 0010 合入 main（FMA 确定性 + 默认不截断），等 GPU 验证与不截断重跑

- 交错溅射的全部算术（q0、q_s、μ_s、快门插值、tile 边界、Mahalanobis 权重、深度量化、抽样的 Box–Muller）改为显式 `__fmaf_rn/__fmul_rn/__fadd_rn`，压缩开/关两条路径调用同一套 helper；针孔/moment kernel 不动。主机仿真 4000 warp 0 不匹配；主机测试改用 `-ffp-contract=off`。
- 默认 `coc_max_px = motion_max_px = 0`（不截断），CLI/headless/GUI 一致；基线脚本已确认把 0/缺省当作不截断。**注意**：`eval/make_jobs.py` 在效果缺省时仍写 `coc_max_px = 64`，重跑时配置必须显式写 0（或沿用 nc 效果）。
- 合并树验证：10 个 patch 干净应用、0001–0009 逐字节不变、clang 29/29、parity 通过、pipeline 通过。预期帧时间影响 ≤ 1%。
- **SSH agent**：按 `docs/gps_notes.md`「Patch 0010」六项核对（压缩开/关 PFM 逐字节一致、0010 vs 0009 帧时间 ≤ 2%、针孔/moment 逐字节不变、寄存器 ±2、缺省=显式 0=nc）；通过后按 daily §22 顺序做不截断重跑（E3 → E8-Q/QF → E4/E8-S → 主表与主图）。

---

## 2026-10-27（PDT 04:00–06:00，SSH agent）— E9 时间对画质、红斑核对

详见 [`docs/daily/2026-10-27.md`](daily/2026-10-27.md) §19–21 和 [`docs/experiments_record.md`](experiments_record.md) 的 E9 一节。

- 红斑：**是 CoC 截断（64 px）造成的**，不是渲染器差异。GPS 针孔对比 gsplat 针孔在同一区域 44.8 dB、没有斑；去掉截断后斑消失（+0.0167 → −0.002，31.2 → 42.6 dB），全图 +0.6 dB，单帧 +3%。
- E9：x16 自动对焦 z_f ≈ 129，带截断时 GPS 停在 24.7 dB；不截断后正常收敛（64 帧 36.4 / 37.4，1024 帧 43 dB）。**98M 上曲线交叉**：景深整条曲线我们更好，相机运动约 1 秒以内领先；6M 上累积缓冲仍领先。不截断时 98M 的单帧代价是 1.5–1.9 倍。
- 待决定：交错采样默认不截断？E3/E8 要不要重跑？FMA 修复由谁写？

---

## 2026-10-27 — 论文初稿 `paper/draft.md`（v0.1）

- 按范文（ArtGS / FreeArt3D / DS4D）和 GPS、3DGS 的写法组织：Abstract、Introduction（含 Contributions）、Related Work（三段，每段结尾与本文区分）、Preliminaries（3DGS、GPS 公式）、Method（问题定义、blur-then-composite 偏差分析、交错采样与无偏性论证、近似、采样、GPU 实现）、Experiments（设置、主表、偏差/方差、多层偏差、规模、消融）、Limitations、Conclusion、References、补充材料清单。
- 所有数字取自 `docs/experiments_record.md` 与 `results/`；图直接引用 `results/` 下的文件。
- 待服务器补的位置用 **[PENDING]** 标出（E9 时间对画质、FMA 修复后逐字节一致、Fig.2 红斑的针孔误差图、自拍场景、demo、消费级显卡计时）；需要人工核对的参考文献用 **[VERIFY]** 标出。文末有 open items 表。

---

## 2026-10-27（方案侧）— 实验收尾决定（daily §18）

- E8 速度部分与 E4 完成：R=2 为 GPS 针孔的 1.19–1.34×、与规模无关；DOF-GS 式基线在 98M 高斯上 21–24×（266–300 ms/帧，28.5 GB）。**接受 1.32×**，不再优化。
- FMA 不一致：用显式 intrinsic 修（时间盒一天），要求 PFM 逐字节一致且帧时间变化 ≤ 2%。
- 论文定位：无偏（第一）、交互式渐进收敛（第二）、规模常数开销（第三）；**不说「更快出图」**——静态离线出图累积缓冲快约 2 倍，如实写。新增 **E9 时间对画质曲线**（6M 与 98M 各一张）。主图 `results/paper_figs/fullframe_c050_dof16.jpg`，左下红斑需用针孔误差图确认为渲染器固有差异。
- 实验到此封口；后续只做 E9、FMA、自拍场景、demo、proposal。

---

## 2026-10-27（PDT 凌晨，SSH agent）— patch 0009 上 GPU、E4、E8 画质随帧数变化、实验总记录

详见 [`docs/daily/2026-10-27.md`](daily/2026-10-27.md) §12–17；完整的实验记录在 [`docs/experiments_record.md`](experiments_record.md)。

- 0009：寄存器正常；R=2 / 针孔：景深 1.15–1.31，相机运动 1.28–1.37（0008 是 1.5–2.0）。PFM 开/关压缩不是逐字节一致，经 `-fmad=false` 验证是 FMA 合并造成的。Nsight 没有权限可用。
- E4（0009）：R=2 开销与规模无关，dof16 1.19–1.26，mbcam48 1.26–1.34。
- E8 256/1024 帧：r2 的 SSIM（256 帧）和 LPIPS（1024 帧）反超有偏基线；moment 停在偏差上。
- 论文图：`results/paper_figs/`（整幅画面加误差图）；E2 用 0008 数据重新生成。
- E8 速度部分 ✅：ours R=2 1.19–1.34 倍且与规模无关；DOF-GS 式从 2.2 倍涨到 21.5 / 24.2 倍（98M 高斯，266 / 300 ms，28.5 GB）。**但出一张约 36 dB 的静态图，累积缓冲 N=16 比我们 64 帧快约 2 倍**（GPS 本身的性质），论文定位待方案 AI 决定。

---

## 2026-10-27 — patch 0009（warp 内协作压缩）合入 main，等 GPU A/B

- 交错 kernel 新增第三个模板参数 `COMPACT`（默认开，`interleave_compaction` 开关可 A/B；R=1 始终用非压缩路径）。每 lane 对两次抽样做类判定得命中掩码；warp 内 popc + shfl_up 扫描得到密集命中队列；按 32 为一轮，每 lane 取第 j 个命中，shuffle 源 lane 的 q0 与命中位，从共享内存读该 Gaussian 的常量（每线程写一行、奇数步长避免 bank 冲突），执行与 0008 完全相同的溅射体。
- 主机仿真：4000 个随机 warp、46 万次溅射，压缩调度与逐 lane 循环的 (lane, draw, class, pixel, pass, depth|colour) 多重集完全一致，0 不匹配；clang 29/29；parity 通过；0001–0008 逐字节不变。
- 预估：R=2 溅射体轮数 2.8 → 1.1/draw，帧时间约 1.15–1.25× 针孔；寄存器 44–60。**未经 nvcc 与 GPU 验证。**
- **SSH agent**：(1) `cuobjdump` 四个压缩实例的寄存器/local memory；(2) 压缩开/关的 PFM 应逐字节一致，不一致要查（FMA 收缩差异也不接受）；(3) `ab_frame_time.py` A/B 帧时间；(4) 若 R=2 仍 > 1.3×，用 Nsight 看 lane 利用率、bank 冲突、占用率，并试 `GPSDOF_COMPACT_BATCH 1`。详见 `docs/gps_notes.md`「Patch 0009」。

---

## 2026-10-27（方案侧）— 对 daily §9 的答复；patch 0009（warp 协作压缩）立项

- R=2 速度：并行两条线——patch 0009 做 warp 内协作压缩（目标 ≤ 1.3×，时间盒 11/2）；**E4 与 E8 速度部分现在就用 0008 跑**（R=2 按 1.5–2.0× 如实报，判据分级：目标 1.3×、可接受 2.0×）。「只处理首个命中类」有偏，不作为方案。
- 低差异采样：表述下调为「小幅一致增益、零开销、保持无偏」，删去 1–2 dB 预期。
- E8 SSIM/LPIPS：如实报；按偏差/方差两组指标分表；补 256/1024 帧的画质点（`results/e8/quality_vs_frames`）。详见 `docs/daily/2026-10-27.md` §11。

---

## 2026-10-27（PDT 凌晨）— SSH agent：patch 0008 上 GPU，E1 重跑，E3

详见 [`docs/daily/2026-10-27.md`](daily/2026-10-27.md)。

- (1) 寄存器 ✅：针孔/moment 51（与 0006 相同），交错 46–55，无 local memory。
- (2) 帧时间：针孔/moment 与 0006 相比 1.000 ✅；**R=2 景深 1.67–2.02×、相机运动 1.53–1.73× ❌**（物体运动 1.15×），R=4 2.0–2.9×。原因是接受循环的 warp 分歧：每个 xy 通过的类数 0–4 不等，warp 要等最多的那个线程。诊断构建只处理第一个通过的类时，R=2 降到 1.00–1.12×；每线程工作队列反而更慢。建议做 warp 协作压缩（`results/perf0008/README.md`）。
- (3) `r2_ld` 对 `r2`：64 帧只多 +0.1 到 +0.4 dB（预期 1–2）。R=2 在 64 帧已达 36 dB，和针孔自身 35.7 dB 相当，剩余误差主要不是采样误差。r2_ld 没有偏差，保留为默认。
- (4) E4：判据没过，没跑。E3 ✅：前景 crop 64 帧 R=2 为 35.2–36.7 dB，亮度偏差约 −0.005；moment 10–19 dB（白色物体亮度偏差 +0.24，不随帧数下降），DOF-GS 12.7–19.5 dB（+0.11）。R=2 ≥ R=4。
- E8 画质 ✅（`results/e8/main_table.md`）：R=2 的 PSNR 为 36.2 / 36.5 dB（dof16 / mbcam48），FLIP 0.05，均为最好。对比方法：后处理景深 32.4、DOF-GS 式 26.4 / 23.0、v1 矩匹配 26.8 / 22.8。但 dof16 的 SSIM/LPIPS 是后处理景深和 DOF-GS 更好（0.94 / 0.22 对 0.89 / 0.43），原因是 GPS 64 帧仍有噪声。E8 速度部分没跑。
- 待方案决定：R=2 速度怎么修，或放宽判据；E4/E8 速度是否先跑一版参考；低差异采样的说法是否下调；LPIPS 的噪声问题怎么处理。

---

## 2026-10-26（PDT 19:30–20:40）— SSH agent：方案 v2 的 E0 / E1 / E2

详见 [`docs/daily/2026-10-26.md`](daily/2026-10-26.md) 第四部分。

- E0：原判据 FAIL（−1.69 / −2.41 dB），原因是 `shared_sample.py` 用 Sobol/分层采样，而 kernel 每帧用 i.i.d. 随机样本。采样方式一致后差 −0.07 / −0.01 dB，实现等价 ✅（`results/e0/e0_diagnosis.md`）。
- E1：64 帧 R=2/4 在所有效果下 35.7–36.3 dB ✅；4 帧 R=4 比 R=1 高 0.2–2.6 dB，但 R=2 全面 ≥ R=4；帧时间 ❌（R=2 1.7×，R=4 3.6–3.9×）。
- **性能回退**：patch 0007 让针孔也慢了 65–70%，原因是 splat kernel 寄存器从 51 增加到 152（交错模板被强制内联）；`__noinline__` 无效，需要拆分 kernel。E3/E4 暂缓。
- E2：7 张低帧数对比图（`results/e2/`）；E1/E3 的 crop 已按全分辨率 PFM 微调。

---

## 2026-10-27 — E8 完整基线集管线合入 main（CPU 验证，未跑 GPU）

- 报告主表的基线改为公开方法：3DGS 针孔、GPS 针孔、3DGS 累积缓冲 N=16/64、3DGS + DOF-GS 式 CoC（已补运动模糊）、GPS + 后处理景深、GPS + v1 矩匹配（消融）、GPS + 交错 R=2（ours）/R=4。定义见 `docs/plan_v2_interleaved.md` §5.1。
- 新增：`eval/tools/time_gsplat.py`（gsplat 侧计时，CUDA event 中位数 + 峰值显存，OOM 记录为状态而非崩溃）、`eval/baselines/blur_model.py`、`eval/configs/e8_baselines.yaml`（画质部分 bicycle 3 相机 dof16/mbcam48 64 帧 + crop；速度部分 x1/x4/x9/x16 + truck 8 相机 32 帧）、`eval/plots.py e8_table` → `results/e8/main_table.{md,csv}` 与 `main_figure.png`、`scripts/run_e8.sh --quality-only|--speed-only|--table-only`。计时协议写在 `docs/headless_jobs.md`「E8 timing protocol」（每行「一帧」的定义不同，表里必须注明）。
- 已知近似：DOF-GS 式基线的 3D 协方差提升只在光轴上与 §3 公式精确一致；98M 高斯时它的 OOM 点部分来自基线自身的显存占用；后处理景深的深度来自 gsplat 而非 GPS。
- **SSH agent 下一步**：`scripts/run_e8.sh --quality-only` 现在可跑（复用 E1/E3/T4/mb_ablation 的参考图，需设 `T4_RUN/MB_RUN/E1_RUN/E3_RUN`）；`--speed-only` 等 0008 计时结论后跑；然后 `--table-only` 出主表。

---

## 2026-10-27 — patch 0008 合入 main（kernel 拆分 + 帧间低差异采样），等 GPU 计时

合并树 CPU 验证：8 个 patch 干净应用（0001–0007 逐字节不变）；clang 29/29；parity `--require-twin` 通过（三种采样器、多帧号 1200/1200 逐位一致）；`test_interleave_proto.py` 17/17；`test_pipeline_cpu.py` 通过。**未经 nvcc 编译与 GPU 计时。**

- **kernel**：针孔/moment 路径恢复为 patch 0006 代码（diff 为零）；`splatGaussianPointsKernelInterleaved<R,MOTION>` 独立实例，主机分派；类表放 `__constant__`；R² 循环改为「类判定先行（每类 2 次 fmaf + floor/mod），只对接受的候选做边界/权重/深度/原子写」。预期寄存器：针孔 51，R=2 约 52–60（需 `cuobjdump --dump-resource-usage` 确认；若超 64 试 `__launch_bounds__(256,4)`）。
- **帧间采样**：默认 `frame_sampler: ld_fixed_jitter`（CP 平移按帧号取 R2 序列、快门黄金比相位、格内抖动每次运行固定）。关键发现：格内抖动每帧重抽会让镜头样本帧间 i.i.d.，R2 平移毫无收益；固定抖动后 64 帧镜头误差降到 random 的 0.15–0.43（R=2）。`ld`/`random` 保留；`random` 逐位等于 0007。数据与脚本：`docs/math.md` §11.7、`prototype/ld_study.py`。
- **默认 R=2**。headless 报告新增 `frame_sampler`、`frame_index[]`、`run_seed`、`run_offsets`。
- **评估**：`make_jobs` 写 `frame_sampler`；E0 配置固定 `random`（与 `shared_sample.py --sampler random` 对拍）；E1 新增 `r2_ld`，原 r1/r2/r4 固定为 `random` 以隔离采样器收益。
- **SSH agent 下一步**：用 0008 二进制 (1) `cuobjdump` 核对各 kernel 寄存器与 local memory；(2) 重测 E1 帧时间：针孔与 0006 二进制差 ≤ 3%，R=2 ≤ 1.3× 针孔；(3) E1 的 `r2_ld` vs `r2` 画质差；(4) 通过后跑 E4（R=2）。E3 按原计划。

---

## 2026-10-26（夜，方案侧）— E0/E1/E2 结论与 patch 0008 任务

- E0 通过（采样方式一致、多种子平均后 −0.07/−0.01 dB）；E1 画质通过（R=2 64 帧 35.7–36.3 dB，与模糊无关），速度不通过：patch 0007 把交错模板内联进同一 kernel，寄存器 51→152，针孔本身回退 65–70%。
- 决定（`docs/daily/2026-10-26.md` §25）：默认 R=2；帧间改低差异序列；**patch 0008** 按模式拆 kernel + 重排 R² 循环（类判定先行、常量内存样本），新判据针孔回退 ≤3%、R=2 ≤1.3×；E3 立即跑，E4 等 0008。

---

## 2026-10-26（晚）— 方案 v2 实现合入 main（patch 0007 + T3b + 评估管线），等待 GPU

三个并行分支（dof-kernel / dof-proto / dof-eval）无冲突合入。合并树上全部 CPU 验证通过：7 个 patch 在干净树上 `git am` 成功；clang 语法检查 29/29；`tests/test_camera_effects_parity.py --require-twin` 全部通过（splitmix64 流 C++ 与 Python 逐位一致，样本误差 4e-9，快门置换一致，每个 xy 期望接受候选 1.0007）；`tests/test_interleave_proto.py` 11/11；`tests/test_pipeline_cpu.py`、`tests/test_reference_cpu.py`、`prototype/test_gps_proto.py` 通过。

- **patch 0007**（`docs/math.md` §11）：交错采样 kernel，类循环以模板 `splatGaussianPointInterleaved<R, MOTION>` 展开（R ∈ {1,2,4}）；预处理用所有类的并集包围盒；v1 路径保留为 `method: moment`。偏离方案的两点：景深下 BVH 剔除绕过而非外扩（剪切视锥的并集不是视锥）；kernel 只平移均值、保留中心相机的 Σ 与 SH 颜色，而 `shared_sample.py` 是整机移动，E0 恰好测这个差别。
- **T3b**（`results/multilayer/`，72 组多层配置）：交错 R=1/2/4 不透明度质量 0.99–1.01、RMSE 在噪声底（无偏）；v1 矩匹配 1.05–2.65× 偏不透明且不收敛；逐点偏移 1.2–4.5×。R=2/4 比 R=1 在 4 帧时高约 4 dB。判据 A–D 全部通过（见 `results/multilayer/README.md` 中对判据的修订说明）。
- **评估管线**：`methods:` 扇出、`crops:` 指标、`reference_from:` 参考复用、`baselines:`、`scenes:`；E0/E1/E3/E4 配置；`scripts/run_e0_e1.sh`、`run_e3_e4.sh`。字段说明见 `docs/headless_jobs.md`。
- **下一步（SSH agent）**：按 `docs/plan_v2_interleaved.md` §5 从 **E0** 开始：编译 patch 0007，`interleaved R=1` 与 `shared_sample.py` 在 c050 dof16 / c000 mbcam48 上 64 帧对拍，差 ≤ 0.3 dB 再跑 E1。注意 `scripts/run_e0_e1.sh` 需要设置服务器上 T4/mb_ablation 的运行目录（`T4_RUN` / `MB_RUN`），E3 的 crop 坐标是从缩略图估的，需在服务器上微调。

---

## 2026-10-26（方案侧）— 决定：主线改为交错采样，矩匹配降为基线

- 审查了 patch 0001–0006、`reference/cameras.py`、评估流程：实现正确，T4 的偏差是算法层面的（逐高斯模糊 = 「期望的乘积」，物理是「乘积的期望」），推断成立。
- 新方案 **v2：交错镜头/快门采样**，见 [`docs/plan_v2_interleaved.md`](plan_v2_interleaved.md)。每帧 R² 个分层样本按子像素类 (x mod R, y mod R) 分配，点只溅射到类匹配的候选落点；每个类就是一次「相机偏移 a_s 的 GPS 针孔渲染」，无偏，期望溅射次数不变。R=1 即已验证的共享样本。
- 取消 v1 第 5.4 节「精确圆盘」；矩匹配保留为基线并用来量化 DOF-GS 类方法的多层偏差。
- 对 daily 第 6/12 节六个问题的答复见 plan_v2 第 6 节。下一步：Opus 实现 patch 0007（plan_v2 第 4 节），SSH agent 跑 E0–E7（第 5 节）。

---

## 2026-10-26（PDT 03:50–05:30）— 景深的共享镜头样本验证与低帧数观感

详见 [`docs/daily/2026-10-26.md`](daily/2026-10-26.md) 第三部分。

- patch 0006：headless 支持逐帧相机和主点偏移（`frame_cameras`），不改任何 kernel；与 gsplat 的单镜头样本对拍 35.6–35.8 dB。
- 共享样本 64 帧：dof4/8/16 分别为 36.3/36.3/36.0 dB（现方案 31.6/29.3/26.8），mbcam16/48 为 36.4/36.5 dB（现方案 26.5/22.8）。
- 低帧数观感：共享样本 4 帧时重影很重，16 帧时还有条纹，64 帧时与参考一致；PSNR、LPIPS、FLIP 都没反映出重影。建议用分层格子 + 格内剩余模糊的混合方案（第 17 节），待方案 AI 决定。

---

## 2026-10-26（PDT 03:10–03:50）— 运动模糊、消融、规模实验（不依赖景深方案）

详细记录见 [`docs/daily/2026-10-26.md`](daily/2026-10-26.md) 第二部分。

- 运动模糊：速度 ✅（0.95–1.03 倍针孔）。画质 mbcam16 26.5 dB、mbcam48 22.8 dB、mbobj32 33.2 dB，针孔 35.7 dB。原因和景深一样是多层不透明度偏差，而且更严重。
- **关键验证**：每帧共享一个快门样本（直接用 GPS 针孔模式模拟，现为 `eval/tools/shared_sample.py`）64 帧时达到 35–38 dB，现方案只有 20–29 dB。
- 消融：按 α 缩放截断阈值能避免偏暗；K=1 慢一倍；遮挡剔除在 A100 上更慢。
- 规模：2.5M–98M 高斯，5.3→13.6 ms，运动模糊最多多 7%。

---

## 2026-10-26（PDT 01:25–03:10）— A100 服务器：首次 nvcc 编译，第一周 T1–T4

详细记录见 [`docs/daily/2026-10-26.md`](daily/2026-10-26.md)。

- T1 ✅：编译一次通过；bicycle 1080p、2×2 SS 每帧 5.45 ms（A100）；GPS 与 gsplat 针孔对比 36.4 dB。
- T2 ✅：12 张景深参考图 PSNR(N=64 vs 256) 43.3–59.0 dB。
- T3 ✅：服务器上重跑通过。
- T4：速度 ✅（景深/针孔帧时间比 0.92–1.06）；画质存在**系统偏差**，64 帧时 dof4/8/16 分别为 31.6/29.3/26.8 dB。
- **新发现**：对多层叠加的不透明高斯逐个做模糊，会让前景离焦物过于不透明，T3 只测了单个高斯，没有覆盖这种情况。待方案 AI 决定怎么处理（见每日记录第 6 节）。
- 修复：patch 0005（headless 的相对路径）；参考渲染器自己合成背景（绕开 gsplat 1.5.3 的 bug）；`gpu_pick` 支持白名单。

---

## 2026-10-26 — 独立代码审查（子 agent）后的修复

审查结论：编译层面与核心公式/kernel 管线未发现问题；以下会导致“GPS 与参考图悄悄不一致”的问题已修复（patch 0001/0003 + Python）：

- 相机运动模糊时 BVH 层级剔除仍用快门关闭时的视锥 → 图像边缘的拖影会丢失。现在相机运动模糊下也绕过 BVH 剔除。
- headless 作业未写 `background` 时继承上一个作业的背景色 → 改为默认用命令行背景（与参考一致）。
- `dof` 缺字段时 GPS 与参考的默认值不同（GPS A=0.02、z_f=5；参考 A=0）→ 两边都要求 `aperture_radius` 和 `focus_distance`。
- `camera_index` 越界时 GPS 静默钳制 → 现在报错跳过；参考端同样报错。
- 分辨率：GPS 只用第 0 个相机定分辨率；参考端改为同样规则（`gps_camera(..., size_from=cams[0])`）。
- 各阶段计时原来在每个 pass 内同步，会把主机等待算进 `gpu_ms` → 改为所有事件记录完后只同步一次。
- `seed` 乘子可能导致 int 溢出 → 改小；报告中的 `hierarchical_culling` 改为实际生效值。

已知并写入 docs/math.md 的限制：快门关闭时在近平面后的高斯不产生拖影；快门打开位置在相机后的高斯不做运动模糊。

GPS 上游本身限制了与 gsplat 针孔图的最大一致度（解读像素对比时注意）：颜色以 `c*255` 截断存储（平均 −0.5/255 偏差，PSNR 上限约 54 dB）；没有 3DGS 的 α≤0.99 钳制和 T<1e-4 提前终止；默认压缩下运动物体的 AABB 选择用量化后的位置。

验证：clang CUDA 语法检查 29/29、参数对拍 2.2e-6、CPU 测试全部通过。

---

## 2026-10-25（W1 第 0 天）— 代码与 CPU 侧验证完成，等待 GPU 服务器

**完成**

| 步骤 | 内容 | 验证方式 | 状态 |
|---|---|---|---|
| 0 仓库 | GPS 以 submodule 固定在 54d1308；改动以 `patches/0001-0004` 维护（`scripts/apply_patches.sh` 生成 `build/gps`）；BSD-3 | `apply_patches.sh` 在干净 clone 上 4 个 patch 全部 `git am` 成功，结果与开发树逐字节一致 | ✅ |
| 1 结构 | `prototype/ reference/ eval/ docs/ scripts/ tests/` | — | ✅ |
| 2 原型 | NumPy 版 GPS（泊松点数、Li₂ 修正、逆 CDF、tile 边界、corner cutoff、64 位 atomicMin）及其闭式期望 | α=1 黑高斯：2·10⁵ spp 最大误差 0.0032（噪声 σ≈0.0011），闭式 0.0005 < 1/255；MC 与闭式一致（max z=2.8） | ✅ |
| T3 偏差实验 | 21 组配置 × 5 种方法，`results/bias/` | 见下方结论；`summary.json: T3_pass=true` | ✅（判据做了修订，见下） |
| 3 参考渲染器 | gsplat 后端 + NumPy 后端；薄透镜=相机平移+主点 shear；快门 lerp/slerp；物体运动 | `tests/test_reference_cpu.py`：离焦后二阶矩增加量 6.546 vs 预测 6.511 px²（c=f·A·|1/z−1/z_f|）；对焦平面不变；运动模糊质心移动 d/2、方差 +d²/12 | ✅（CPU）/ T2 需 GPU |
| 4 CUDA | DoF+MB 核心、GUI（光圈/对焦/点击对焦/运动模糊）、headless 批量渲染器（PFM/PNG/JSON 计时）、各阶段计时 | clang CUDA 语法检查（stub 头文件）29/29 通过（3 个未改动的上游文件跳过）；CUDA 头文件与 Python 公式 2000 组随机对拍，最大相对误差 2e-6 | ⚠️ 未经 nvcc 编译、未在 GPU 上运行 |
| 评估管线 | YAML → 作业 → 参考/GPS → 指标(PSNR/SSIM/LPIPS/FLIP) → 汇总/作图；`gpu_pick.py`（≤4 卡、按空闲显存选卡） | `tests/test_pipeline_cpu.py` 用合成场景端到端跑通 | ✅（CPU）|

**本机没有 GPU、不能 pip 安装 torch**，因此 T1/T2/T4 和 CUDA 编译交给能 SSH 到服务器的 agent（提示词见 `docs/ssh_agent_prompt.md`）。

**T3 结论（比方案文档更细，也更诚实）**

- 我们的方法（矩匹配 + 质量守恒 + GPS 泊松修正 + 缩放 cutoff）不透明度质量 0.980–0.997，无系统偏差。
- 逐点镜头偏移：α≤0.5 时质量 1.01–1.14，α≥0.9 时 1.14–1.63（α=1、c=8 为 1.59）→ 离焦物体偏不透明，符合 Jensen 分析。
- 只吹大 Σ 不改 α：质量 ×1.4–211，完全错误。
- **但**按整图 RMSE，逐点偏移在 21 组中有 7 组（多为低 α）优于我们：它卷积的是真实圆盘，而矩匹配有“形状误差”（软边散景）。方案里“有修正方案 RMSE 最小”的原判据因此不成立，T3 判据改为：A 质量无偏、B 逐点偏移偏不透明、C 优于“只吹 Σ”、E 闭式=蒙特卡洛。原判据的结果也写在 `summary.json` 里。
- “精确圆盘”（方案 5.4）在 21 组里全部最优（RMSE ≤ 0.0010），强烈建议 W4 实现，并作为 3 星论据。

**对方案文档（graphics.md）的修正**

1. **不能只改预处理 kernel。** GPS 的 splat kernel 对每个点重新调用 `loadAndTransformGaussian`，并在 `splatGaussianPoint` 里重新读不透明度。只改预处理会导致点数用 (Σ_b, α_b)、采样用 (Σ, α)。patch 改的是 `loadAndTransformGaussian`（两个 kernel 共用）和 `splatGaussianPoint` 的 α/cutoff 参数。
2. **1/255 cutoff 必须随模糊缩放（新发现）。** 固定 cutoff 会丢掉大部分强模糊的小高斯（α=0.5、c=16 只剩 58% 质量；α=0.2、c=32 完全消失）。改为 τ_b=(1/255)·α_b/α，无模糊时与 GPS 完全一致。
3. **模糊不会增加点数。** 质量守恒下 λ_b ≤ λ（去掉了 Li₂ 饱和开销）。方案中“点数随 c² 爆炸、需要 c_max 防爆”的风险判断不对；真正可能变慢的是更大的 tile 矩形、遮挡剔除失效和更分散的写入，要用 T4/扩展性实验实测。c_max 仍保留（限制近似误差与包围盒）。
4. **颜色空间：** 参考图应在 3DGS 颜色空间平均（GPS 就是在这个空间做随机透明度），而不是方案 10.3 说的线性空间。线性平均保留为 `--linear-average` 选项。
5. **CoC 公式：** 用物理参数 c=f·A·|1/z−1/z_f|（f 为像素焦距）。方案的 K·|…|·z_f 等价于 K=f·A/z_f。
6. **遮挡剔除在强模糊下有偏**（半透明前景使最近深度变成前景，背景小高斯被剔除）。质量实验默认关闭，单独做 `occl` 消融。
7. **大场景数据可能拿不到。** GPS README 只给了 Opole / 教堂 / Jastrzębia Góra 的视频链接（数据来自 Teleportour），仓库并不附带这些场景。备选：`eval/tools/replicate_scene.py` 把 bicycle 平铺成 2500 万–1 亿高斯做扩展性实验；或联系作者。
8. **GPS 在 Linux 上的编译问题：** `std::sinf/std::cosf` 在 GCC<14 的 libstdc++ 里不存在，patch 0004 修复。
9. GPS 自身的近似（会体现为“GPS 针孔 vs gsplat 针孔”的基线误差）：QN3 泊松采样在 λ≲0.5 时明显偏大（λ=0.05 时 P(k≥1)=0.15，正确值 0.049）；K=ss² 分组使点数不再是泊松分布；不透明度 8 位量化、位置压缩（可用 `GPS_DOF_NO_COMPRESSION=ON` 关闭）。

**待办（按优先级）**

1. [服务器] `scripts/setup_envs.sh` → `scripts/build_gps.sh` → 修复编译错误（若有）→ `scripts/run_week1.sh`，产出 `results/week1/report.md`。
2. [服务器] 用 GUI 版本（需要 X11/VNC）录 30 秒 demo，或用 headless 渲染相机路径帧序列再拼视频。
3. W2：后处理 DoF 基线（`eval/baselines/postprocess_dof.py`）、DOF-GS 式基线（`eval/baselines/dofgs_gsplat.py`）在 bicycle 上出图与计时。
4. W4：精确圆盘（拒绝采样 + λ 查表）的 CUDA 实现（B 负责）。
5. 大场景数据：确认能否获得，否则用平铺场景。

**风险/未验证**

- CUDA 代码只做了语法检查，未经 nvcc/真实 GPU 运行；headless 渲染器的相机、PFM 方向等约定已按源码逐行对照，但需要在服务器上用 T1/T4 的图像核对一次（GPS 针孔图应与 gsplat 针孔图几乎重合）。
- gsplat 的 `covars` 参数（DOF-GS 式基线用）依赖较新的 gsplat 版本。
