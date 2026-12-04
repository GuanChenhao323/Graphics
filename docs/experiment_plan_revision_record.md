# 实验设计精简记录（2026-12-04）

本记录对应用户第二轮修改要求。实验设计正文见 [可编辑方案](experiment_supplement_plan.md) 与 [PDF](experiment_supplement_plan.pdf)。本次只修改设计和呈现，未运行新的 GPU 实验。

## 主表只比较原始方法

主表固定为 **3DGS、GPS、DOF-GS、DoF-Gaussian、Ours**。保留原始 3DGS / GPS 的针孔结果，明确它们相对效果参考图评测、只作底层方法对照。DOF-GS 与 DoF-Gaussian 是新增外部方法，不是 GPS / 3DGS 的项目内变体。

从主表移除 accumulation N=16/64、DOF-GS-style / MB 扩展、GPS post-process DoF、moment matching、shared-sample 等行。高样本累积仍用于构建参考图；Ours 的共享样本退化形式只在采样消融中出现。已有变体结果继续保存在原 results 文件中，不删除、不重命名为官方结果。

已有主表数字来自 [E8 原始 CSV](../results/e8/main_table.csv)。以 CSV 的显示精度为准，Ours MB SSIM 为 0.903。

## 新增外部方法的接入前提

### DOF-GS

采用 [官方实现](https://github.com/rongduo/DOFGS_implementation) 的渲染核，使用显式 `focal_distance` 和 `K_apert`。优先沿用同一预训练模型，只适配输入 / 相机 / 光圈参数，不重训；保留官方 opacity 与 CoC 模型。

- 官方 [renderer 接口](https://github.com/rongduo/DOFGS_implementation/blob/main/src/model_dofgs/renderer/__init__.py) 支持显式镜头参数。
- 官方 [CoC CUDA](https://github.com/rongduo/DOFGS_implementation/blob/main/submodules/diff-gaussian-rasterization-dof/cuda_rasterizer/forward.cu) 使用半径 `0.5*K*abs(1/F-1/z)`，对应项目设置 `F=zf, K=2*f*A`；f 使用内部渲染分辨率的像素焦距。
- 原 PLY loader 需要额外字段，不能声称原 CLI 开箱兼容。计划写薄适配器，先校验零光圈针孔响应与单高斯 CoC，再做三视角评测。
- 固定官方 commit，记录低通、band-limit、颜色与 SH 处理。主表标待测；现有 style 分数不代替官方结果。MB 不自行扩展，记 N/A。

上述适配可行性来自源码检查，尚未经过本项目 GPU 运行验收。

### DoF-Gaussian

采用 [官方实现](https://github.com/leoShen917/DoF-Gaussian) 的 RGB / depth 渲染及 [scatter bokeh 流程](https://github.com/leoShen917/DoF-Gaussian/blob/main/bokeh_renderer/utils.py)。它直接处理可控景深，与 DOF-GS 的景深实现不同，故选作第二个外部方法。

接入时对齐深度定义、焦平面、CoC / defocus、gamma 和输出颜色空间，保存原始参数。优先以相同固定模型接入官方渲染流程；若原方法的完整流程必须重训，先确认训练图像与评测协议可比，另记训练数据、深度先验和训练开销，不把训练差异归因为渲染收益。不能把现有项目 post-process DoF 的数字当成 DoF-Gaussian 成绩。MB 不自行扩展，记 N/A。

Cinematic Gaussians、3DGRT / 3DGUT、StochasticSplats 本轮不扩大为必做 baseline：前者涉及 HDR / 曝光与训练协议差异，后两者会引入渲染响应、硬件或相机效果扩展的额外工作。具体比较仍以未来实际接入条件为准。

## 原第 4–7 节压缩为两张表

**表 2 只聚焦采样组织与效果扩展。** 只有 Ours：S1=R1/random、S2=R2/random、S3=R2/ld_fixed_jitter，均在 dof16 下比较；S4 在 S3 上仅加入 mbcam32，检验 DoF+MB 联合扩展。S4 使用独立联合参考，不与单效果行直接排名。不再为联合效果增加多种 baseline，也不新增固定配对消融。

**表 3 只聚焦 GPU 执行一致性与资源。** 完整版与分别关闭 mode kernel 拆分、class-test-first、warp compaction 的版本对比。表内只有寄存器 / 线程、local memory、像素差及 PFM 一致性，不含耗时。缺独立开关时先实现合法变体；不能使用只保留首个 accepted 候选的 perf0008 诊断版本。已有 [patch 0010 验证](../results/perf0010/README.md) 为压缩开 / 关 36/36 图像逐字节一致，新的独立消融仍待验。

[受控多层偏差结果](../results/multilayer/table.md) 与 [真实裁剪结果](experiments_record.md) 保留为论文分析依据，不再扩成新的主实验表。大光圈近似边界、R=4、ld 重抖动、ss×R 全组合、遮挡剔除及降噪扫参退出本轮主实验。原始记录不会因精简设计而删除。

## 耗时只写文字，原始记录留在仓库

PDF 与当前设计源文件没有耗时表，所有消融表也不含 ms / FPS / 相对耗时列。文字沿用已有 A100 结论：真实场景中 Ours 单随机帧约为 GPS 针孔耗时的 1.19–1.34 倍，属于相机效果的额外开销；不能直接等同于更快生成最终图像。

复核入口：

- [E8 原始质量 / 速度 / 内存 CSV](../results/e8/main_table.csv) 与 [速度明细目录](../results/e8/speed/)。
- [E9 累计耗时与质量记录](../results/e9/time_to_quality.md)，逐视角配对累计时间与画质，不拼接不同场景的质量和速度。
- [CoC 统计](../results/e4/coc_stats.md)，解释平铺大场景的模糊大小差异。
- [实验总记录 §4b](experiments_record.md)，区分 patch 0010 不截断主结果与旧截断结果。
- [GPU 正确性与资源检查](../results/perf0010/README.md)，区分历史性能诊断和保持估计器不变的消融。

原始计时使用同一 A100、固定模型 / 分辨率、预热和 GPU 同步，不含磁盘写入。历史显存口径不完全一致，不能直接排名。后续若比较新增方法，需在同一硬件与相同输出协议重测，完整运行元数据进入本记录或对应 results 目录；不向 PDF 增加耗时表。

## 交付与核查

- PDF 共两页，正文只有表 1、表 2、表 3。
- 主表只包含五个原始方法；新增方法标待测，公开实现不覆盖的效果标 N/A。
- 两张消融 / 扩展表都无耗时列，联合效果只有 Ours 的一项扩展。
- 已有数字按本地 CSV 复核；PDF 经逐页渲染检查。
- 方案、PDF、生成脚本与本记录提交到当前 `YJZ` 分支；GitHub 同步以本次 push 成功为准。

重新生成 PDF：安装 `reportlab`，设置可用中文字体后运行 `python scripts/build_experiment_plan_pdf.py`。跨平台可用 `PLAN_FONT_REGULAR` 与 `PLAN_FONT_BOLD` 指定字体路径。
