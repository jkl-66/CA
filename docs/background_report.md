# 背景报告：两篇相关论文分析

## 论文一：Medical World Model（MeWM）

**标题：** Medical World Model: Generative Simulation of Tumor Evolution for Treatment Planning
**作者：** Yijun Yang, Zhao-Yang Wang, Qiuping Liu, Shuwen Sun, Kang Wang, Rama Chellappa, Zongwei Zhou, Alan Yuille, Lei Zhu, Yu-Dong Zhang, Jieneng Chen
**发表：** arXiv:2506.02327, June 2025

### 核心贡献

MeWM 是第一个在医学领域用生成模型视觉化预测"基于临床决策的未来疾病状态"的 world model。它不是为了生成肿瘤本身，而是为了辅助**治疗决策**。

### 框架结构（三个组件）

| 组件 | 功能 | 技术 |
|------|------|------|
| **Policy Model（策略模型）** | 生成治疗方案 | Vision-Language Model |
| **Dynamics Model（动力学模型）** | 模拟给定治疗下的肿瘤进展/退缩 | Tumor Generative Model |
| **Inverse Dynamics Model（逆动力学模型）** | 评估治疗效果，选择最优方案 | Survival Analysis |

流程：Policy Model 出治疗方案 → Dynamics Model 模拟治疗后的肿瘤图像 → Inverse Dynamics Model 评估疗效 → 选出最优方案。

### 关键结果

- 放射科医生参与的 Turing Test 中，生成的术后肿瘤图像特异性达到 SOTA
- 逆动力学模型在优化个体化治疗方案上，全面超越 medical-specialized GPTs
- TACE（肝动脉化疗栓塞）方案选择 F1-score 提升 13%

### 与本工作的关联

MeWM 的 Dynamics Model 使用的是**黑盒生成模型**（论文没说具体是 diffusion 还是 GAN，但属于 generative model），它模拟肿瘤在治疗下的变化。这里没有明确的生物学规则约束——它学的是数据中的统计模式，不是物理规律。这是它和我们 CA 路线的本质区别。

---

## 论文二：Treatment-aware Diffusion Probabilistic Model

**标题：** Treatment-aware Diffusion Probabilistic Model for Longitudinal MRI Generation and Diffuse Glioma Growth Prediction
**作者：** Qinghui Liu, Elies Fuster-Garcia, Ivar Thokle Hovden, Bradley J MacIntosh, Edvard Grødem, Petter Brandal, Carles Lopez-Mateu, Donatas Sederevicius, Karoline Skogen, Till Schellhorn, Atle Bjørnerud, Kyrre Eeg Emblem
**发表：** IEEE TMI, 2025 （初版 arXiv:2309.05406, Sep 2023）

### 核心贡献

端到端的扩散模型，输入当前的多参数 MRI + 治疗信息 → 输出未来的肿瘤 mask 和多参数 MRI。

### 技术细节

- **输入：** Sequential multi-parametric MRI + treatment information
- **方法：** Diffusion Probabilistic Model + Deep Segmentation Networks
- **条件注入方式：** 治疗信息和时间点作为 conditioning inputs，引导扩散生成过程和分割过程
- **训练数据：** 真实术后 longitudinal MRI 数据（脑胶质瘤）
- **输出：** 任意未来时间点的肿瘤 mask + 多参数 MRI + 不确定性估计

### 关键结果

- 能生成高质量的多参数 MRI
- 能做时间序列上的肿瘤分割
- 提供不确定性估计

### 与本工作的关联

这篇同样是黑盒动力学生成——用 diffusion 模型学习肿瘤在治疗下的变化模式。它的 condition 包括治疗信息和时间点，但 condition 的注入方式是输入到 diffusion 模型的 latent space 中。这和 MeWM 一样，属于**数据驱动**的建模路径，没有显式的物理或生物学规则。

---

## 两篇论文的共同特征与局限

### 共同特征

| 维度 | MeWM | Treatment-aware Diffusion |
|------|------|-------------------------|
| 任务 | 辅助治疗决策 | 肿瘤生长预测 + MRI生成 |
| 方法 | Policy Model + Generative Dynamics | Conditional Diffusion |
| 建模方式 | 数据驱动（黑盒） | 数据驱动（黑盒） |
| 生物学规则 | 无显式规则 | 无显式规则 |
| 训练需求 | 需要大量治疗前后配对数据 | 需要 longitudinal MRI 数据 |
| 适用场景 | 治疗后效果预测 | 肿瘤生长轨迹预测 |

### 共同局限（与本工作的 gap）

1. **没有显式的生物学规则**——两者都是纯数据驱动，肿瘤生长的物理约束（血管屏障、导管引导、包膜突破）完全由数据隐含，没有显式编码
2. **需要大量配对数据**——MeWM 需要治疗前后的肿瘤图像配对，Treatment-aware Diffusion 需要 longitudinal MRI。我们的 CA 方法是零样本，不需要配对数据
3. **不模拟从无到有的过程**——两者都是已有肿瘤 → 治疗后/未来状态。我们的 CA 从健康胰腺开始生成肿瘤，可以模拟 T1→T2→T3 的完整发生过程

---

## 背景汇报话术（直接可用）

> "目前有两篇相关的工作值得关注。
>
> 第一篇是 Medical World Model，发表在 arXiv，是第一个在医学上用生成模型做治疗决策预测的 world model。它的结构分三层：策略模型出治疗方案，动力学模型模拟治疗后肿瘤的图像变化，逆动力学模型评估疗效。这套框架在 TACE 方案选择上 F1 提升了 13%。但它的动力学模型是黑盒生成，没有显式的肿瘤生长规则。
>
> 第二篇是 Treatment-aware Diffusion Probabilistic Model，发表在 IEEE TMI。它用条件扩散模型，输入当前的多参数 MRI 和治疗信息，直接生成未来时间点的肿瘤 mask 和 MRI 图像。它能提供不确定性估计，这很好。但同样是数据驱动——condition 是 treatment 和时间，不是生物学结构。
>
> 这两篇工作的共同特点是数据驱动、黑盒建模。它们回答的是'如果给这个治疗，肿瘤会变成什么样'，不回答'肿瘤为什么这样长'。
>
> 我们目前的 CA 路线和它们互补。CA 的优势在于：零样本、有显式的生物学规则（导管、血管、包膜）、能模拟 T1→T2→T3 的完整发生过程。局限是纹理质量不如 diffusion。
>
> 所以现在的问题是：是沿着 diffusion 这条路（和这两篇类似方向）继续走，还是在 CA 的基础上利用 PDAC 的规则建模斥力场和浸润场，动态更新 PDE 方程，引入导管、血管、密度、氧气等因素对肿瘤生成的影响？这是需要讨论决定的方向问题。"
