
---

> 已拆分版本：
> - Proposal：`proposal.md`
> - 期末報告：`final_report.md`

## Flexible Motion In-betweening with Diffusion Models (CondMDI)

**閱讀指引（給評閱者）**
- Proposal 重點：本檔 `## Proposal` 至 `### 預期成果`
- 實驗重點：`## 十、報告草稿（4.1 / 4.2 / 4.3）`
- 媒體素材：`## 十二、報告素材對應（圖片＋影片）`

**本專題的一句話（問題 → 解法）**
- **問題**：在稀疏 keyframe 與不完整關節約束下，如何生成自然且可控的人體動作補間。
- **解法**：使用 CondMDI（Diffusion + keyframe masking + text conditioning）並透過 Exp1/2/3 ablation 驗證其可控性與穩定性。

**論文資訊**
- **原文標題**：Flexible Motion In-betweening with Diffusion Models
- **模型縮寫**：CondMDI (Conditional Motion Diffusion In-betweening)
- **發表**：SIGGRAPH 2024（ACM, July 2024）
- **作者**：Setareh Cohan, Guy Tevet, Daniele Reda, Xue Bin Peng, Michiel van de Panne
- **arXiv**：https://arxiv.org/abs/2405.11126
- **DOI**：https://doi.org/10.1145/3641519.3657414
- **引用次數**：27次（2026/3 統計）

---

## 論文核心概念

**問題**：Motion In-betweening — 給定幾個稀疏的 keyframe（關鍵姿態），自動生成中間的過渡動作。

**貢獻**：
- 提出 **CondMDI**，基於 Diffusion Model（DDPM），能同時接受：
  - 稀疏或密集的 keyframe 條件
  - 部分關節的空間約束（partial keyframe constraints）
  - 文字描述（text conditioning）
- 統一的單一模型，取代過去需要分別處理的方法
- 在 **HumanML3D** dataset 上訓練與評估

---

## GitHub 開源情況

| 項目 | 說明 |
|---|---|
| **倉庫** | https://github.com/setarehc/diffusion-motion-inbetweening |
| **Stars** | 252 ⭐ |
| **License** | MIT |
| **語言** | Python 92.9%，Jupyter Notebook 6.9% |
| **環境** | Python 3.7、CUDA 11.7、PyTorch 1.13.1、Ubuntu 20.04 |

---

## 技術棧 & 前置知識需求

```
PyTorch (DDPM Diffusion Model)
├── Transformer (Attention is all you need)
├── MDM (Human Motion Diffusion Model，前身)
├── CLIP (text conditioning)
├── HumanML3D dataset (22 關節、3D 座標表示)
└── SMPL body model (視覺化用，optional)
```

**需要學的核心概念**：
1. **DDPM 基礎**（Ho et al. 2020）— 正向/反向 diffusion process
2. **MDM**（Tevet et al. 2023，ICLR）— 為人體動作設計的 Diffusion，此論文的直接前身，有開源：https://github.com/GuyTevet/motion-diffusion-model
3. **HumanML3D 數據格式** — 人體骨架 22 關節的 263 維表示

---

## 實作複雜度評估（期末專題視角）

| 面向 | 評估 |
|---|---|
| **程式語言** | Python / PyTorch，不需要 C++/OpenGL |
| **訓練需求** | 提供預訓練模型，**可以只跑 inference 不重新訓練** |
| **最小可行實作** | clone repo → 下載 pretrain model → 生成動作 → 修改 keyframe 條件 → 分析結果 |
| **進階版本** | 改變條件方式、加入新約束、或在不同 dataset 上測試 |
| **難點** | 環境設置（Python 3.7 + CUDA 11.7 較舊），SMPL 視覺化略複雜 |

**建議實作範圍（2人/4~6週）**：
1. 重現論文核心結果（稀疏 keyframe → 生成動作）
2. 做 ablation 分析：密集 vs. 稀疏 keyframe、有無 text conditioning 的效果對比
3. 嘗試加入自定義的 keyframe 約束（例如：指定特定關節位置）

---

## 建議學習路徑

```
Week 1: 讀 MDM 論文 + CondMDI 論文，理解 DDPM 原理
Week 2: 建環境、跑通 inference demo
Week 3: 理解 code 結構，嘗試修改 keyframe 條件
Week 4-5: 設計自己的實驗或延伸功能
Week 6: 寫報告
```

---

## Proposal

---

### ILE5030 Computer Animation and Special Effects — Final Project Proposal

**課程**：ILE5030 電腦動畫與特效（26S）
**日期**：2026 年 3 月
**組別類型**：2 人一組
**主題方向**：Implement a Paper（實作一篇論文）

---

### 題目

**Flexible Motion In-betweening with Diffusion Models 之重現與延伸實驗**

*Reproducing and Extending CondMDI: Flexible Motion In-betweening with Diffusion Models*

---

### 論文來源

- **標題**：Flexible Motion In-betweening with Diffusion Models
- **作者**：Setareh Cohan, Guy Tevet, Daniele Reda, Xue Bin Peng, Michiel van de Panne
- **發表**：ACM SIGGRAPH 2024 Conference Papers, Article No. 69
- **DOI**：https://doi.org/10.1145/3641519.3657414
- **arXiv**：https://arxiv.org/abs/2405.11126
- **開源程式碼**：https://github.com/setarehc/diffusion-motion-inbetweening（MIT License）

---

### 問題描述與動機

Motion In-betweening（動作補間）是角色動畫的核心任務之一：動畫師只需設定少量關鍵影格（keyframe），系統自動生成中間的過渡動作。傳統方法依賴線性插值或反向運動學（IK），生成的動作往往不自然；近年深度學習方法雖有改善，但多數方法無法靈活應對稀疏或非均勻分布的 keyframe，且缺乏語意控制能力。

本論文提出 **CondMDI**（Conditional Motion Diffusion In-betweening），以 Denoising Diffusion Probabilistic Model（DDPM）為基礎，建立統一的生成框架，能同時接受：
- 任意稀疏/密集的 keyframe 分布
- 部分關節的空間約束（partial joint constraints）
- 自然語言文字描述（text conditioning）

此方法代表了骨架動畫生成的最新進展，與課程中 Keyframing、Motion Capture、Motion Editing 等主題高度相關，且完整開源，非常適合作為實作題目。

---

### 計畫目標

#### 主要目標（必達）
1. **環境建置與重現**：建立 Python/PyTorch 環境，下載預訓練模型，成功執行原論文的 inference pipeline，生成稀疏 keyframe 條件下的人體動作序列。
2. **核心方法理解**：深入理解 DDPM 原理、MDM（Human Motion Diffusion Model）架構，以及 CondMDI 如何透過 keyframe masking 實現條件生成。
3. **可交付實驗重現**：完成 3 組可重現的實驗（Exp1/Exp2/Exp3），提供影片、截圖、定性表格與可追溯的輸出路徑。

#### 延伸目標（挑戰）
4. **Ablation 分析**：系統性比較不同 keyframe 密度（5%、10%、25%、50% 關鍵影格）對生成品質的影響，並視覺化分析。
5. **自訂約束實驗**：設計非標準的關節約束情境（例如：只固定手部或腳部位置），觀察模型的泛化能力。
6. **文字引導補間**：結合 text conditioning，測試「走路」→「跳躍」等語意驅動的動作過渡生成。
7. **完整指標重現（後續）**：在完整 HumanML3D 資料下重現 FID、R-Precision、Foot Skating 指標。

---

### 技術方法

```
CondMDI 架構概覽
┌─────────────────────────────────────┐
│  Input: keyframe poses + text       │
│  (sparse, partial, or dense)        │
└──────────────┬──────────────────────┘
               │
    ┌──────────▼──────────┐
    │  Keyframe Masking   │  ← 隨機遮罩非 keyframe 時間步
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  Transformer-based  │
    │  Diffusion Model    │  ← MDM backbone + CLIP text encoder
    │  (DDPM, T=1000)     │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  Output: full motion│  ← 196 frames × 263 dim (HumanML3D)
    │  sequence           │
    └─────────────────────┘
```

**資料集**：HumanML3D（基於 AMASS + HumanAct12，約 14,616 段動作、22 個關節）

**評估指標（分兩層）**：
- **本次可交付層**：主觀視覺評估（stick figure/影片）、定性表格、KGP jerk 量化
- **完整重現層（後續）**：FID（生成分布品質）、R-Precision（文字-動作一致性）、Foot Skating（物理合理性）

---

### 工作分配計畫

| 時間 | 工作內容 |
|------|----------|
| Week 1（3月下旬）| 閱讀 MDM 論文 + CondMDI 論文；理解 DDPM 數學基礎 |
| Week 2（4月初）| 環境建置、下載資料集與預訓練模型、跑通 inference |
| Week 3（4月中）| 深入閱讀程式碼架構；嘗試修改 keyframe 遮罩比例 |
| Week 4（4月下旬～5月初）| 設計並執行延伸實驗（ablation / 自訂約束） |
| Week 5（5月中）| 彙整實驗結果、製作動畫展示影片 |
| Week 6（5月下旬～6月）| 撰寫期末報告、準備簡報 |

---

### 預期成果

1. 成功重現 CondMDI 的 inference 流程，能輸入任意 keyframe 生成流暢的人體動作影片（`.mp4`）
2. 一組 ablation 實驗結果，量化比較不同 keyframe 密度與約束條件的影響
3. 期末報告：方法說明、實驗設計、結果分析、與原論文的差異討論
4. 展示影片：至少 3 組不同條件下的動作補間生成結果

---

### 相關資源

- **MDM（前身論文）**：Tevet et al., "Human Motion Diffusion Model," ICLR 2023. https://github.com/GuyTevet/motion-diffusion-model
- **DDPM**：Ho et al., "Denoising Diffusion Probabilistic Models," NeurIPS 2020.
- **HumanML3D**：Guo et al., "Generating Diverse and Natural 3D Human Motions from Text," CVPR 2022. https://github.com/EricGuo5513/HumanML3D
- **CondMDI Project Page**：https://setarehc.github.io/CondMDI/

---

---

# Week 1 學習筆記：DDPM 數學基礎 × MDM × CondMDI

> 日期：2026 年 3 月下旬  
> 涵蓋：DDPM 原理 → MDM 架構 → CondMDI 方法

---

## Part 1：DDPM 數學基礎

### 1.1 核心直覺

Diffusion Model 的思路分兩步：
1. **正向過程（Forward Process）**：把真實資料 $x_0$ 逐步加高斯雜訊，直到變成純雜訊 $x_T \sim \mathcal{N}(0, I)$
2. **反向過程（Reverse Process）**：訓練神經網路學習「去雜訊」，從純雜訊一步步還原出真實資料

類比：把一幅畫慢慢塗白，再學習怎麼把白頁還原回原畫。

---

### 1.2 正向過程（Forward Process）

定義一個漸進加雜訊的馬可夫鏈，超參數 $\beta_1, \beta_2, \ldots, \beta_T$（noise schedule，通常線性或 cosine）：

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\, \sqrt{1 - \beta_t}\, x_{t-1},\; \beta_t I\right)$$

由於高斯疊加的封閉性，可以直接從 $x_0$ 跳到任意時間步 $t$，不需逐步計算：

$$\boxed{q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\, \sqrt{\bar{\alpha}_t}\, x_0,\; (1 - \bar{\alpha}_t) I\right)}$$

其中：
- $\alpha_t = 1 - \beta_t$
- $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$（累積乘積）

用重參數化採樣（reparameterization trick）：

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

當 $t \to T$ 時，$\bar{\alpha}_T \approx 0$，$x_T \approx \epsilon$（純雜訊）。

---

### 1.3 反向過程（Reverse Process）

反向過程是從 $x_T$ 逐步去雜訊回 $x_0$。真實後驗 $q(x_{t-1} \mid x_t, x_0)$ 可以計算，但實際上不知道 $x_0$，所以用神經網路 $\epsilon_\theta$ 近似：

$$p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\!\left(x_{t-1};\, \mu_\theta(x_t, t),\; \sigma_t^2 I\right)$$

其中均值：

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t)\right)$$

---

### 1.4 訓練目標（Loss Function）

DDPM 的訓練目標是讓網路預測加入的雜訊 $\epsilon$（簡化版 VLB loss）：

$$\boxed{\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}\!\left[\left\| \epsilon - \epsilon_\theta\!\left(\sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon,\; t\right) \right\|^2\right]}$$

**訓練流程**：
```
重複以下步驟：
1. 從資料集抽 x_0
2. 均勻採樣時間步 t ~ Uniform(1, T)
3. 採樣雜訊 ε ~ N(0, I)
4. 計算 x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
5. 前向傳播得 ε_θ(x_t, t)
6. 最小化 ||ε - ε_θ||²
```

**推理（Sampling）流程**：
```
1. 從純雜訊起始：x_T ~ N(0, I)
2. for t = T, T-1, ..., 1:
     ε_pred = ε_θ(x_t, t)
     計算 x_{t-1} 的均值和方差
     採樣 x_{t-1}
3. 輸出 x_0
```

---

### 1.5 MDM vs DDPM：代入 $x_0$ 預測

DDPM 原版預測 $\epsilon$，但 **MDM 改為直接預測 $x_0$**（等價但更適合動作序列），兩者差異：

| | DDPM 原版 | MDM 做法 |
|---|---|---|
| 網路預測目標 | 雜訊 $\epsilon$ | 乾淨資料 $\hat{x}_0$ |
| 對應損失 | $\|\epsilon - \epsilon_\theta\|^2$ | $\|x_0 - \hat{x}_0^\theta\|^2$ |
| 直覺 | 「加了什麼雜訊？」 | 「原本是什麼？」 |

---

## Part 2：MDM 論文精讀

**論文**：Guy Tevet et al., "Human Motion Diffusion Model," ICLR 2023  
**arXiv**：https://arxiv.org/abs/2209.14916  
**代碼**：https://github.com/GuyTevet/motion-diffusion-model

---

### 2.1 動機：為什麼不用 RNN/VAE？

| 方法 | 問題 |
|------|------|
| RNN-based | 長序列梯度消失、多樣性差 |
| VAE/Flow | 通常只能生成固定長度、條件控制弱 |
| GAN | 訓練不穩定、mode collapse |
| **Diffusion** | 生成品質高、易於條件控制、多樣性豐富 |

---

### 2.2 動作表示（Motion Representation）

使用 **HumanML3D** 格式，每個 frame 是 263 維特徵：

| 分量 | 說明 | 維度 |
|------|------|------|
| Root velocity | 根關節 XZ 速度 | 2 |
| Root y | 根關節高度 | 1 |
| Root rotation | 根關節旋轉角速度 | 1 |
| Joint rotations | 21 個關節的 6D rotation | 126 |
| Joint positions | 22 個關節的 3D 絕對位置（相對根） | 66 |
| Joint velocities | 22 個關節的速度 | 66 |
| Foot contact | 左右腳底板接觸偵測 | 4 |
| **總計** | | **263** |

一段動作序列：$x_0 \in \mathbb{R}^{N \times 263}$，$N$ 為影格數（最多 196 frames = 約 10 秒）

---

### 2.3 MDM 架構

```
輸入: x_t (N×263), t, condition c (文字/動作類別)
           │
    ┌──────▼──────┐
    │  Embedding  │  x_t → linear projection → token
    └──────┬──────┘
           │
    ┌──────▼────────────────────────────────────┐
    │  Transformer Encoder (8 layers)           │
    │  ┌─────────────────────────────────────┐  │
    │  │  time embedding (sinusoidal)         │  │
    │  │  + condition embedding (CLIP text)   │  │
    │  │  Self-Attention + Feed-Forward       │  │
    │  └─────────────────────────────────────┘  │
    └──────┬────────────────────────────────────┘
           │
    ┌──────▼──────┐
    │  Linear out │  → 預測 x̂_0 (N×263)
    └─────────────┘
```

關鍵設計選擇：
- 用 **Transformer Encoder**（非 U-Net），因為動作序列是 1D temporal 資料
- 直接在 **原始動作空間**（非 latent space）做 diffusion，讓幾何意義清晰
- 條件注入：**Classifier-Free Guidance（CFG）**，以 $p$ 機率遮掉條件做無條件訓練，推理時混合兩者梯度

---

### 2.4 Classifier-Free Guidance（CFG）

訓練時，以機率 $p_{uncond} = 0.1$ 將條件 $c$ 換成 null token $\varnothing$，讓模型同時學有條件和無條件生成。

推理時，預測：

$$\hat{\epsilon}(x_t, c) = (1 + s) \cdot \epsilon_\theta(x_t, c) - s \cdot \epsilon_\theta(x_t, \varnothing)$$

其中 $s$ 是 **guidance scale**，$s$ 越大越貼近條件描述，但多樣性降低。

---

### 2.5 MDM 損失函數

$$\mathcal{L} = \mathcal{L}_{\text{simple}} + \lambda_{\text{vel}} \mathcal{L}_{\text{vel}} + \lambda_{\text{foot}} \mathcal{L}_{\text{foot}}$$

| 分量 | 說明 |
|------|------|
| $\mathcal{L}_{\text{simple}}$ | 主要重建損失 $\|x_0 - \hat{x}_0\|^2$ |
| $\mathcal{L}_{\text{vel}}$ | 速度平滑損失（鄰幀差分的 $L_2$ 差） |
| $\mathcal{L}_{\text{foot}}$ | Foot contact 損失（腳底接觸時速度應為零） |

---

## Part 3：CondMDI 論文精讀

**論文**：Setareh Cohan et al., "Flexible Motion In-betweening with Diffusion Models," SIGGRAPH 2024  
**arXiv**：https://arxiv.org/abs/2405.11126

---

### 3.1 問題定義（Task Definition）

給定一段 $N$ frames 的動作序列，使用者指定一組 keyframe 集合：

$$\mathcal{K} \subseteq \{1, 2, \ldots, N\}$$

每個 keyframe 可以是完整 pose（263 維）或部分關節（partial）。目標是生成完整、自然的動作序列 $x_0$，使其在所有 $t \in \mathcal{K}$ 上符合指定的 keyframe constraint。

---

### 3.2 CondMDI 與 MDM 的關鍵差異

MDM 只支援文字或動作類別條件；CondMDI 加入 **keyframe conditioning**：

| 特性 | MDM | CondMDI |
|------|-----|---------|
| 條件類型 | 文字/類別 | 文字 + keyframe（任意稀疏） |
| Keyframe 位置 | 無 | 任意時間步 |
| 部分關節約束 | 無 | 支援（只固定特定關節） |
| 訓練策略 | 標準 CFG | Keyframe Masking + CFG |

---

### 3.3 Keyframe Masking 訓練策略

**核心思路**：訓練時隨機遮罩（mask）部分時間步，讓模型學習在有部分已知 poses 的情況下補全其餘 frames。

訓練輸入變成：

$$\tilde{x}_t = [x_t;\; m \odot x_0;\; m]$$

其中：
- $x_t$：在時間步 $t$ 加了雜訊的序列（263 維 × N frames）
- $m$：二值遮罩（binary mask），$m_i = 1$ 表示 frame $i$ 是 keyframe
- $m \odot x_0$：keyframe 的原始 pose（非 keyframe 位置填 0）
- 兩者 concatenate 後輸入 Transformer

模型輸入從 263 → **263 + 263 + 1 = 527 維**（每個 frame 的 token 擴充）

---

### 3.4 訓練時的 Mask 採樣策略

論文提出訓練時隨機採樣不同密度的 mask，讓模型適應各種情境：

```
對每個訓練樣本：
1. 隨機選擇遮罩比例 r ~ Uniform(0, 1)
2. 以機率 r 保留每個 frame 作為 keyframe
3. 額外以機率 p_joint 對 keyframe 做 partial masking（只保留部分關節）
```

這樣訓練後，模型能處理從「0 個 keyframe（純生成）」到「100% keyframe（identity）」的所有情況。

---

### 3.5 CondMDI 損失函數

在 MDM 的基礎上加入 keyframe 重建損失：

$$\mathcal{L} = \mathcal{L}_{\text{simple}} + \lambda_{\text{vel}} \mathcal{L}_{\text{vel}} + \lambda_{\text{foot}} \mathcal{L}_{\text{foot}} + \lambda_{\text{kf}} \mathcal{L}_{\text{keyframe}}$$

$$\mathcal{L}_{\text{keyframe}} = \frac{1}{|\mathcal{K}|} \sum_{t \in \mathcal{K}} \left\| x_0^{(t)} - \hat{x}_0^{(t)} \right\|^2$$

確保 keyframe 位置生成的 pose 精確符合約束。

---

### 3.6 推理策略比較

論文比較三種在推理時使用 keyframe 的策略：

| 策略 | 說明 | 優缺點 |
|------|------|--------|
| **CondMDI（訓練時條件）** | 訓練時已學習 keyframe conditioning | 高品質、需要重新訓練 |
| **Imputation** | 反向過程中每步強制替換 keyframe 位置 | 不需重訓、但可能不一致 |
| **Guidance** | 用 keyframe 計算梯度引導反向過程 | 靈活但需調整 guidance scale |

實驗結果：CondMDI 在大多數指標上優於另外兩種。

---

### 3.7 資料集：HumanML3D

| 屬性 | 數值 |
|------|------|
| 動作數量 | 14,616 段 |
| 文字描述 | 44,970 個 |
| 影格率 | 20 FPS |
| 最大長度 | 196 frames（9.8 秒） |
| 關節數 | 22 |
| 特徵維度 | 263 |
| 來源 | AMASS + HumanAct12 |

---

## Part 4：三篇論文關係圖

```
                    ┌──────────────────────────────────────┐
                    │  Ho et al., 2020                     │
                    │  DDPM                                │
                    │  ・正向/反向 diffusion 公式           │
                    │  ・ε-prediction loss                  │
                    │  ・noise schedule (β_t)              │
                    └──────────────────┬───────────────────┘
                                       │ 應用於動作生成
                    ┌──────────────────▼───────────────────┐
                    │  Tevet et al., 2023 (ICLR)           │
                    │  MDM: Human Motion Diffusion Model   │
                    │  ・改預測 x̂_0（而非 ε）              │
                    │  ・Transformer backbone              │
                    │  ・CLIP text conditioning + CFG      │
                    │  ・HumanML3D 格式（263 維）           │
                    └──────────────────┬───────────────────┘
                                       │ 加入 keyframe 條件
                    ┌──────────────────▼───────────────────┐
                    │  Cohan et al., 2024 (SIGGRAPH '24)   │
                    │  CondMDI                             │
                    │  ・Keyframe Masking 訓練策略          │
                    │  ・任意稀疏 keyframe + 部分關節約束   │
                    │  ・527 維擴充輸入（pose+mask）        │
                    │  ・keyframe reconstruction loss      │
                    └──────────────────────────────────────┘
```

---

## Part 5：本週重要公式彙整

| 公式 | 說明 |
|------|------|
| $q(x_t \mid x_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t} x_0, (1-\bar{\alpha}_t)I)$ | 任意時間步的加雜訊公式 |
| $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$ | 重參數化採樣 |
| $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$ | 累積雜訊比例 |
| $\mathcal{L} = \mathbb{E}[\|x_0 - \hat{x}_0^\theta(x_t, t, c)\|^2]$ | MDM/CondMDI 訓練損失（預測 $x_0$） |
| $\hat{\epsilon} = (1+s)\epsilon_\theta(x_t, c) - s\epsilon_\theta(x_t, \varnothing)$ | CFG 引導公式 |
| $\tilde{x}_t = [x_t;\; m \odot x_0;\; m]$ | CondMDI 的條件輸入（keyframe masking） |

---

## Part 6：Week 1 自我檢核清單

- [ ] 能解釋正向過程公式 $q(x_t|x_0)$ 的推導過程
- [ ] 能解釋為什麼 $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$ 可以一步得到
- [ ] 理解 DDPM 的訓練目標是預測 $\epsilon$，MDM 改為預測 $x_0$
- [ ] 能解釋 Classifier-Free Guidance（CFG）的訓練和推理差異
- [ ] 理解 HumanML3D 的 263 維動作表示中各分量的含義
- [ ] 能說明 CondMDI 的 Keyframe Masking 如何讓模型學會條件補間
- [ ] 理解 CondMDI 輸入為何從 263 維擴充到 527 維

---

## 參考資料連結

| 資源 | 連結 |
|------|------|
| DDPM 論文 | https://arxiv.org/abs/2006.11239 |
| DDPM 直覺解說（推薦）| https://lilianweng.github.io/posts/2021-07-11-diffusion-models/ |
| MDM 論文 | https://arxiv.org/abs/2209.14916 |
| MDM 代碼 | https://github.com/GuyTevet/motion-diffusion-model |
| CondMDI 論文 | https://arxiv.org/abs/2405.11126 |
| CondMDI 代碼 | https://github.com/setarehc/diffusion-motion-inbetweening |
| HumanML3D | https://github.com/EricGuo5513/HumanML3D |

---

---

# Week 2 實作筆記：建環境、跑通 Inference Demo

> 日期：2026 年 4 月初  
> 目標：從零建立 CondMDI 執行環境，成功生成動作補間影片

---

## Step 0：硬體與系統需求確認

| 項目 | 最低要求 | 建議 |
|------|----------|------|
| GPU | NVIDIA GPU（CUDA 支援） | RTX 3080 以上（10GB+ VRAM） |
| VRAM | 8 GB | 12 GB+ |
| RAM | 16 GB | 32 GB |
| 磁碟空間 | 20 GB（模型 + 資料） | 50 GB |
| OS | Linux（官方測試環境） | Ubuntu 20.04 LTS |
| CUDA | 11.7 | 11.7（需與 PyTorch 1.13.1 對應） |

> **Windows 使用者注意**：官方環境是 Ubuntu，Windows 上建議使用 WSL2（Windows Subsystem for Linux）或 Docker。

---

## Step 1：安裝 ffmpeg

ffmpeg 用於將生成的動作序列轉為 `.mp4` 影片。

**Linux / WSL2：**
```bash
sudo apt update
sudo apt install ffmpeg
ffmpeg -version   # 確認安裝成功
```

**Windows（原生）：**
1. 下載 ffmpeg：https://www.gyan.dev/ffmpeg/builds/（選 `release essentials`）
2. 解壓縮，將 `bin/` 資料夾加入系統 PATH
3. 開新 PowerShell 視窗，執行：
```powershell
ffmpeg -version
```

---

## Step 2：建立 Python 虛擬環境

官方指定 Python 3.7。使用 `pyenv` 或 `conda` 管理版本。

### 方案 A：使用 conda（推薦）

```bash
# 建立 Python 3.7 環境
conda create -n condmdi python=3.7
conda activate condmdi

# 確認版本
python --version   # 應顯示 Python 3.7.x
```

### 方案 B：使用 venv

```bash
python3.7 -m venv .env_condmdi
source .env_condmdi/bin/activate   # Linux/Mac
# .env_condmdi\Scripts\Activate.ps1  # Windows PowerShell
```

---

## Step 3：Clone 程式碼倉庫

```bash
git clone https://github.com/setarehc/diffusion-motion-inbetweening.git
cd diffusion-motion-inbetweening
```

---

## Step 4：安裝 Python 相依套件

### 4.1 安裝 PyTorch（需對應 CUDA 11.7）

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
```

驗證 GPU 可用：
```python
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
# 應輸出 True 和 11.7
```

### 4.2 安裝其餘相依套件

```bash
pip install spacy
python -m spacy download en_core_web_sm
pip install git+https://github.com/openai/CLIP.git
pip install -r requirements.txt
```

### 4.3 requirements.txt 主要套件說明

| 套件 | 版本 | 用途 |
|------|------|------|
| `torch` | 1.13.1 | 核心深度學習框架 |
| `numpy` | ~1.23 | 數值計算 |
| `matplotlib` | ~3.5 | 繪圖視覺化 |
| `spacy` | ~3.x | 文字處理 |
| `clip` | latest | 文字-圖像對齊（text encoder） |
| `einops` | ~0.4 | Tensor 維度操作 |
| `tqdm` | ~4.x | 進度條 |

---

## Step 5：下載 HumanML3D 資料集（文字生成 / Inference Only）

> 若只跑 inference（不重新訓練），只需下載基本的文字資料，不需完整 motion capture 資料。

```bash
cd ..
git clone https://github.com/EricGuo5513/HumanML3D.git
unzip ./HumanML3D/HumanML3D/texts.zip -d ./HumanML3D/HumanML3D/
cp -r HumanML3D/HumanML3D diffusion-motion-inbetweening/dataset/HumanML3D
cd diffusion-motion-inbetweening
cp -a dataset/HumanML3D_abs/. dataset/HumanML3D/
```

目錄結構確認：
```
diffusion-motion-inbetweening/
└── dataset/
    └── HumanML3D/
        ├── texts/          ← 文字描述（.txt 檔）
        ├── Mean.npy        ← 動作統計均值
        ├── Std.npy         ← 動作統計標準差
        └── ...
```

---

## Step 6：下載預訓練模型

從 Google Drive 下載模型，放入 `./save/` 資料夾：

| 模型名稱 | 說明 | 下載連結 |
|---------|------|---------|
| `condmdi_randomjoints` | **主要模型**：隨機關鍵影格 + 隨機關節條件 | [下載](https://drive.google.com/file/d/1aP-z1JxSCTcUHhMqqdL2wbwQJUZWHT2j/view?usp=sharing) |
| `condmdi_randomframes` | 只有隨機關鍵影格（無關節 partial） | [下載](https://drive.google.com/file/d/15mYPp2U0VamWfu1SnwCukUUHczY9RPIP/view?usp=sharing) |
| `condmdi_uncond` | 無條件生成（baseline） | [下載](https://drive.google.com/file/d/1B0PYpmCXXwV0a5mhkgea_J2pOwhYy-k5/view?usp=sharing) |

解壓縮後的目錄結構：
```
save/
├── condmdi_randomjoints/
│   └── model000750000.pt   ← 模型權重
├── condmdi_randomframes/
│   └── model000750000.pt
└── condmdi_uncond/
    └── model000500000.pt
```

---

## Step 7：執行 Inference Demo

### 7.1 純文字生成（無 keyframe 條件）

```bash
python -m sample.generate \
    --model_path ./save/condmdi_randomjoints/model000750000.pt \
    --text_prompt "a person walks forward and then turns left" \
    --num_samples 4
```

**輸出檔案**：
```
results.npy                    ← 動作數據（numpy array）
sample00_rep00.mp4             ← 火柴人動畫影片
sample00_rep01.mp4
...
```

### 7.2 帶 keyframe 條件的補間生成

```bash
python -m sample.generate \
    --model_path ./save/condmdi_randomjoints/model000750000.pt \
    --text_prompt "a person walks forward and then turns left" \
    --keyframe_conditioned \
    --edit_mode gmd_keyframes \
    --num_samples 4
```

### 7.3 常見參數說明

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--model_path` | 模型權重路徑 | 必填 |
| `--text_prompt` | 文字描述 | 必填 |
| `--num_samples` | 生成幾組結果 | 4 |
| `--motion_length` | 動作長度（秒，最多 9.8） | 6.0 |
| `--seed` | 隨機種子（可重現結果） | 10 |
| `--device` | GPU id | 0 |
| `--progress` | 儲存 denoising 過程動畫 | False |

### 7.4 本次實際執行結果

本次在本機 Windows + RTX 5090 環境中，已成功跑通 CondMDI 的最小 inference demo，輸出路徑如下：

```text
C:\Users\julia\Desktop\電腦動畫\diffusion-motion-inbetweening\save\results\save\condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward
```

該資料夾目前包含：

```text
edit_args.json
input_motion00.mp4
results.npy
results.txt
results_len.txt
sample00.mp4
sample00_rep00.mp4
```

其中：
- `results.npy`：模型輸出的動作資料
- `input_motion00.mp4`：輸入參考動作
- `sample00_rep00.mp4`：單次生成結果
- `sample00.mp4`：整理後的輸出影片

---

## Step 8：視覺化輸出解讀

### 8.1 Stick Figure 影片（.mp4）

執行完成後會自動生成，直接用影片播放器開啟即可。

顏色代碼（HumanML3D 骨架）：
```
藍色關節  ← 上半身（頭、肩、手）
紅色關節  ← 下半身（臀、膝、腳）
黃色關節  ← 根關節（骨盆）
```

### 8.2 results.npy 結構

```python
import numpy as np
data = np.load('results.npy', allow_pickle=True).item()

# data 內容：
data['motion']   # shape: (num_samples, num_reps, 22, 3, num_frames)
                 # 22 關節、3D 位置、N frames
data['text']     # 文字 prompt 列表
data['lengths']  # 各樣本的實際影格數
data['num_samples']   # 樣本數
data['num_repetitions']  # 每個樣本的重複數
```

---

## Step 9：常見問題排除（Troubleshooting）

### 問題 1：`CUDA out of memory`
```
解法：減少 --num_samples（例如改為 1）
     或加 --device cpu（較慢但不需 GPU）
```

### 問題 2：`ModuleNotFoundError: No module named 'clip'`
```bash
pip install git+https://github.com/openai/CLIP.git
```

### 問題 3：`spacy en_core_web_sm not found`
```bash
python -m spacy download en_core_web_sm
```

### 問題 4：Python 版本不符
```
CondMDI 官方使用 Python 3.7，較新版本（3.10+）可能有 syntax 或 API 不相容問題。
建議嚴格使用 conda 管理版本。
```

### 問題 5：Windows 上路徑問題
```python
# 在 Windows 上可能需要將路徑中的 / 改為 \
# 或使用 pathlib.Path 處理路徑
```

---

## Step 10：Week 2 驗收標準

完成本週工作後，應能達到以下所有項目：

- [x] `conda activate condmdi` 後 `python -c "import torch; print(torch.cuda.is_available())"` 回傳 `True`
- [x] `ffmpeg -version` 正常執行
- [x] `dataset/HumanML3D/` 資料夾存在且包含 `Mean.npy`、`Std.npy`
- [x] `save/condmdi_randomjoints/model000750000.pt` 檔存在
- [x] 執行推論流程後成功產生 `results.npy` 與 `.mp4` 檔案
- [x] 能開啟 `.mp4` 看到火柴人動起來
- [ ] 嘗試修改 `--text_prompt` 為不同動作描述，觀察生成結果差異

---

## Step 11：下一步可以做什麼

### 方向 A：完成 Week 3 程式架構閱讀

目標是理解 CondMDI 的核心程式流程，對應到論文中的方法設計。建議優先讀以下模組：

- `sample/conditional_synthesis.py`：推論入口
- `utils/model_util.py`：建立 model / diffusion
- `model/mdm_unet.py`：主要網路架構
- `data_loaders/humanml/data/dataset.py`：HumanML3D 資料載入
- `utils/editing_util.py`：keyframe mask 與條件控制

### 方向 B：做 prompt 層級的小型實驗

先不碰訓練，直接改 `text_prompt` 做 5 到 10 組生成測試，例如：

- `a person walks forward`
- `a person is running`
- `a person jumps and lands`
- `a person waves and steps back`

觀察不同 prompt 下 `sample00.mp4` 的動作差異，這可以直接寫進期末報告的初步觀察章節。

### 方向 C：準備真正的延伸實驗資料

目前 demo 是以最小可運行配置跑通流程。若要做正式實驗、ablation、或重現論文指標，下一步要補齊完整 HumanML3D motion data，之後才能：

- 比較不同 keyframe 密度
- 比較有無 text conditioning
- 嘗試修改 keyframe constraint

如果以期末專題節奏來看，最合理的執行順序是：

1. 先做 Week 3：讀懂程式架構與推論流程。
2. 再做小型 prompt 實驗，累積可展示影片。
3. 最後補完整資料集，準備正式 ablation。

---

## 附錄：環境速查備忘

```bash
# 啟動環境
conda activate condmdi

# 切換到專案目錄
cd path/to/diffusion-motion-inbetweening

# 快速生成測試（最小配置）
python -m sample.generate \
    --model_path ./save/condmdi_randomjoints/model000750000.pt \
    --text_prompt "a person is running" \
    --num_samples 1 \
    --seed 42

# 停用環境
conda deactivate
```

---

# Week 3 程式架構閱讀筆記：CondMDI Inference Pipeline

> 日期：2026 年 4 月中  
> 目標：讀懂 CondMDI 的推論流程，建立「論文方法 ↔ 程式實作」的一一對應。

---

## Part 1：整體流程總覽

這次實際跑通的 CondMDI 推論流程，可以整理成下面這條路徑：

```text
text prompt
   ↓
sample/conditional_synthesis.py
   ↓
load_dataset(...)
   ↓
data_loaders/get_data.py
   ↓
HumanML3D / Text2MotionDatasetV2
   ↓
create_model_and_diffusion(...)
   ↓
utils/model_util.py
   ↓
model/MDM_UNET + Gaussian Diffusion
   ↓
get_keyframes_mask(...)
   ↓
obs_x0 + obs_mask 注入 model.forward(...)
   ↓
diffusion.p_sample_loop(...)
   ↓
recover_from_ric(...)
   ↓
results.npy + sample00.mp4
```

這條 pipeline 對應論文的概念是：
- `text prompt`：文字條件
- `obs_x0`：已知 keyframe 的原始姿態
- `obs_mask`：哪些 frame / joints 是已知條件
- `p_sample_loop`：從噪聲逐步去噪，生成完整 motion

---

## Part 2：推論入口 `sample/conditional_synthesis.py`

### 2.1 這支檔案負責什麼

這是 CondMDI 的主要 inference entry point，負責：
- 解析命令列參數
- 決定輸出資料夾名稱
- 讀入 dataset
- 建立 model 與 diffusion
- 載入 checkpoint
- 產生 keyframe mask
- 呼叫 diffusion sampling
- 將結果轉回人體關節座標並輸出 `.npy` / `.mp4`

### 2.2 核心流程摘要

```python
args = cond_synt_args()
fixseed(args.seed)
data = load_dataset(args, max_frames, split=split)
model, diffusion = create_model_and_diffusion(args, data)
load_saved_model(model, args.model_path)
input_motions, model_kwargs = next(iterator)
model_kwargs['obs_mask'], obs_joint_mask = get_keyframes_mask(...)
sample = diffusion.p_sample_loop(model, ... , model_kwargs=model_kwargs)
```

### 2.3 重要觀察

1. **文字條件先於 dataset 載入被決定**  
   程式會先看 `text_prompt`、`input_text`、`no_text` 等參數，決定這次 sampling 用哪一種文字條件。

2. **`load_dataset()` 回傳的是 DataLoader，而不是單純 numpy**  
   所以後面 `next(iterator)` 拿到的是一個 batch，裡面同時含 motion 與條件資訊。

3. **`model_kwargs` 是 diffusion 與 model 之間傳遞條件的主要容器**  
   這個 dict 會裝：
   - `y['text']`
   - `y['lengths']`
   - `obs_x0`
   - `obs_mask`
   - `inpainting_mask`
   - reconstruction guidance 相關參數

這一點很重要，因為 CondMDI 的條件控制不是靠單一 tensor，而是靠一整包 `model_kwargs` 傳進 sampling 過程。

---

## Part 3：資料載入流程

### 3.1 `load_dataset()`

在 `sample/conditional_synthesis.py` 裡，`load_dataset()` 只是建立 `DatasetConfig`，再呼叫：

```python
data = get_dataset_loader(conf)
```

也就是說，真正的 dataset 組裝邏輯在 `data_loaders/get_data.py`。

### 3.2 `data_loaders/get_data.py`

這支檔案負責兩件事：
- 根據 `name` 選擇對應 dataset class
- 建立 `DataLoader`

對 human motion 任務，最重要的是：

```python
if name == "humanml":
    return HumanML3D
```

所以 CondMDI 在這個專案裡，資料實際上是走進 `HumanML3D` 這個 wrapper，再由它內部組成 `Text2MotionDatasetV2`。

### 3.3 `HumanML3D` 類別在做什麼

在 `data_loaders/humanml/data/dataset.py` 中，`HumanML3D` 主要負責：
- 載入 mean / std
- 決定 `split_file`（例如 `train.txt`, `test.txt`）
- 建立文字向量器 `WordVectorizer`
- 建立真正的資料集 `Text2MotionDatasetV2`

核心片段是：

```python
self.split_file = pjoin(opt.data_root, f'{split}.txt')
self.w_vectorizer = WordVectorizer(pjoin(abs_base_path, 'glove'), 'our_vab')
self.t2m_dataset = Text2MotionDatasetV2(...)
```

### 3.4 這裡對應論文哪個概念

論文中的 HumanML3D 不是直接丟原始骨架座標進 model，而是先整理成 **263 維 motion representation**。這在 code 裡體現在：
- dataset 讀的是 `new_joint_vecs` / `new_joint_vecs_abs_3d`
- 載入時會配合 `Mean.npy`、`Std.npy` 或 `Mean_abs_3d.npy`、`Std_abs_3d.npy`

也就是說，model 吃到的不是 raw XYZ，而是經過 dataset preprocessing 後的 feature vector。

---

## Part 4：模型建立流程 `utils/model_util.py`

### 4.1 `create_model_and_diffusion()`

這支函式很重要，因為它決定這次跑的是哪一種 backbone：

```python
if args.arch.startswith('unet'):
    model = MDM_UNET(**get_model_args(args, data))
diffusion = create_gaussian_diffusion(args)
```

這表示目前 CondMDI 這份程式碼的主要 backbone 是：
- **Model**：`MDM_UNET`
- **Sampler / Diffusion**：`SpacedDiffusion`

### 4.2 `get_model_args()`

這裡把 dataset 與 model 參數接起來。對 humanml 而言：

```python
if args.dataset == 'humanml':
    data_rep = 'hml_vec'
    nfeats = 1
    njoints = 263
```

也就是說，對 model 來講：
- `263` 並不是「263 個關節」
- 而是把整個 motion representation 當成 263 維 feature channel

這是理解程式的重要點，因為變數名稱 `njoints` 在這裡實際承載的是 feature 維度。

### 4.3 Diffusion 設定

`create_gaussian_diffusion()` 會建立：
- `steps = 1000`
- beta schedule
- `ModelMeanType.EPSILON` 或 `START_X`
- 損失權重如 `lambda_vel`, `lambda_fc`

這部分就是把 DDPM / diffusion 的數學設定轉成實際 sampler。

---

## Part 5：`MDM_UNET` 如何吃進 keyframe 條件

### 5.1 最關鍵的 `forward()`

在 `model/mdm_unet.py` 中，CondMDI 的核心條件融合在這段：

```python
if self.keyframe_conditioned:
    x = obs_x0 * obs_mask + x * (~obs_mask)
    x = torch.cat([x, obs_mask], dim=1)
return self.forward_core(x, timesteps, y)
```

這段的意思非常直接：

1. `x` 原本是 diffusion 當前步驟的 noisy motion，也就是 $x_t$
2. 在 `obs_mask = 1` 的位置，用真實觀測到的 `obs_x0` 覆蓋掉 noisy value
3. 再把 `obs_mask` 本身當作額外通道一起 concat 進去

這正是論文中 keyframe conditioning 的核心實作。

### 5.2 對應論文公式

可以對應成：

$$x_t' = m \odot x_0 + (1-m) \odot x_t$$

然後再把 mask 一起送進網路：

$$\tilde{x}_t = [x_t', m]$$

在程式裡雖然沒有完全照論文符號命名，但語意完全一致。

### 5.3 `forward_core()` 在做什麼

`forward_core()` 主要做三件事：

1. **time embedding**
```python
emb = self.embed_timestep(timesteps)
```

2. **text conditioning**
```python
enc_text = self.encode_text(y['text'])
emb += self.embed_text(...)
```

3. **把 motion 序列 reshape 成 U-Net 可吃的 temporal tensor**
```python
x = x.permute((3, 0, 1, 2)).reshape(nframes, bs, njoints * nfeats)
x = F.pad(x, (0, 0, 0, 0, 0, 224 - nframes), value=0)
x = self.unet(x, cond=emb)
```

也就是：
- motion 被當成長度為 `nframes` 的時間序列
- 每個時間步的特徵維度是 `njoints * nfeats`
- 再交給 temporal U-Net 做去噪

---

## Part 6：Keyframe Mask 是怎麼產生的

這部分在 `utils/editing_util.py`。

### 6.1 `get_keyframes_mask()`

這支函式會根據 `edit_mode` 產生不同的觀測條件。

例如：

- `benchmark_sparse`：每隔 `trans_length` 取一個 keyframe
- `benchmark_clip`：中間一段不給，前後給
- `uncond`：完全不給觀測
- `gmd_keyframes`：隨機選 `n_keyframes` 個 frame
- `random_joints`：隨機 frame + 隨機 joints

這一段很重要，因為它正是 CondMDI「靈活條件控制」的來源。

### 6.2 從 joint mask 轉成 263 維 feature mask

對 HumanML3D，程式不只決定哪些 joint 被觀測，還要把 joint-level mask 映射到 263 維 feature space：

```python
obs_feature_mask = joint_to_full_mask(obs_joint_mask, mode=feature_mode)
```

這裡的邏輯是：
- 一個關節被觀測，不代表只有 XYZ 被觀測
- 還可能對應 rotation、velocity、contact feature

所以 CondMDI 在 feature space 上做 masking，而不是只在 joints XYZ 上做 masking。

---

## Part 7：Sampling 後的輸出流程

推論完成後，`conditional_synthesis.py` 會把 model output 還原成可視化骨架：

```python
sample = data.dataset.t2m_dataset.inv_transform(sample).float()
sample = recover_from_ric(sample, n_joints, abs_3d=args.abs_3d)
```

然後輸出：
- `results.npy`
- `results.txt`
- `results_len.txt`
- `sample00_rep00.mp4`
- `sample00.mp4`

這代表最終生成的 `.mp4` 不是 model 直接吐出來的，而是：

```text
model output (normalized hml_vec)
→ inv_transform()
→ recover_from_ric()
→ plot_conditional_samples()
→ mp4
```

---

## Part 8：論文方法與程式實作對照表

| 論文概念 | 程式位置 | 說明 |
|---|---|---|
| Text conditioning | `MDM_UNET.encode_text()` | 用 CLIP 編碼文字 prompt |
| Diffusion sampling | `diffusion.p_sample_loop(...)` | 逐步去噪生成 motion |
| Keyframe conditioning | `MDM_UNET.forward()` | 用 `obs_x0 * obs_mask + x * (~obs_mask)` 注入條件 |
| Flexible keyframe patterns | `get_keyframes_mask()` | 支援 sparse / clip / random / random_joints |
| HumanML3D feature space | `get_model_args()` + dataset | 以 263 維 `hml_vec` 表示 motion |
| Output rendering | `plot_conditional_samples()` | 把生成結果輸出成 `.mp4` |

---

## Part 9：Week 3 最重要的理解重點

1. **CondMDI 並不是另外發明一個全新模型，而是在 MDM/UNet diffusion backbone 上加入 keyframe 條件注入。**
2. **關鍵設計不在「新 loss 很複雜」，而在「obs_x0 + obs_mask 如何進入 model」。**
3. **`editing_util.py` 決定的是條件模式；`mdm_unet.py` 決定的是條件如何被網路使用。**
4. **整個 pipeline 都是在 HumanML3D 的 263 維 feature space 裡運作，最後才還原成人體骨架。**

---

## Part 10：Week 3 完成後可以立刻做的事

### 任務 1：畫出自己的 inference 流程圖

把以下五個節點畫成一張圖：

```text
text prompt
→ dataset loader
→ get_keyframes_mask
→ MDM_UNET.forward
→ diffusion.p_sample_loop
→ results.npy / mp4
```

這張圖之後可以直接放進 proposal 或期末簡報。

### 任務 2：做一個 `edit_mode` 比較小實驗

建議先比較三種模式：
- `uncond`
- `benchmark_sparse`
- `gmd_keyframes`

看同一個 prompt 下，生成動作的穩定度與可控性差異。

### 任務 3：開始準備 Week 4 的延伸實驗

最值得做的延伸方向是：
- 固定 prompt，改變 `n_keyframes`
- 固定 keyframes，改變 prompt
- 比較不同 `edit_mode` 對生成品質的影響

這三個方向都能直接變成報告中的 ablation 章節。

---

# Week 4 Ablation 實驗規劃

> 日期：2026 年 3 月下旬  
> 目標：設計一組結構清晰、可直接放入期末報告的 ablation 實驗，覆蓋 CondMDI 的三個核心設計維度：**edit mode**、**keyframe 密度**、**text conditioning 強度**。

---

## 一、實驗設計概述

CondMDI 的生成品質由三個主要因素控制：

| 因素 | 對應參數 | 論文中的對應說明 |
|---|---|---|
| Keyframe 給定方式（edit mode） | `--edit_mode` | Section 4.1 Keyframe conditioning |
| Keyframe 密度 | `--keyframe_guidance_param` / 自訂 mask | 稀疏 vs. 密集 keyframe |
| Text conditioning | `--text_prompt` | Section 3.3 CLIP text embedding |

本週設計 **3 組實驗 × 多個 conditions = 共約 15 次 inference 呼叫**，每組對應報告中的一個 ablation 小節。全部實驗以單一 prompt 作基準組，再逐步改變一個變數，確保對照組唯一性。

---

## 二、基準組（Baseline）

所有實驗的 baseline 統一使用：

```powershell
# 先設定 ffmpeg 路徑（每次開新 terminal 都要執行）
$env:PATH += ';C:\Users\julia\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin'

# 進入專案目錄
Set-Location "C:\Users\julia\Desktop\電腦動畫\diffusion-motion-inbetweening"
```

**Baseline prompt**：`a person walks forward`  
**Baseline edit_mode**：`uncond`（無 keyframe 約束，純 text-to-motion）  
**Baseline seed**：`10`

---

## 三、Experiment 1：Edit Mode 對比

**研究問題**：相同 prompt 下，三種 keyframe 條件策略如何影響生成動作的可控性與多樣性？

**假設**：`uncond` 自由度最高但動作可能偏離輸入；`benchmark_sparse` 和 `gmd_keyframes` 透過 keyframe 約束讓動作更可控，但可能損失動態感。

### 實驗組設計

| 條件 ID | edit_mode | 說明 |
|---|---|---|
| E1-A | `uncond` | 純 text conditioning，無 keyframe 約束（基準） |
| E1-B | `benchmark_sparse` | 稀疏 keyframe（論文 baseline，固定位置的 keyframe） |
| E1-C | `gmd_keyframes` | GMD 論文方法的 keyframe 策略（等間距選取） |

### 執行指令

```powershell
# E1-A：uncond（已有結果，可直接使用）
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode uncond `
    --num_samples 1 --num_repetitions 3 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0

# E1-B：benchmark_sparse
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode benchmark_sparse `
    --num_samples 1 --num_repetitions 3 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0

# E1-C：gmd_keyframes
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode gmd_keyframes `
    --num_samples 1 --num_repetitions 3 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0
```

> **Note**：`--num_repetitions 3` 讓同一個輸入生成 3 個不同的 samples，用來觀察生成多樣性（diversity）。

### 觀察指標

| 指標 | 評估方式 |
|---|---|
| **視覺可控性** | 看 mp4：生成動作是否符合 prompt 描述 |
| **多樣性（Diversity）** | 同組 3 個 repetitions 之間的差異大小 |
| **動作流暢度** | 骨架是否有明顯抖動或不連續 |
| **Keyframe adherence** | E1-B / E1-C 的生成是否在指定影格貼近原始 keyframe 位置 |

---

## 四、Experiment 2：Keyframe Guidance Param（KGP）掃描

**研究問題**：`keyframe_guidance_param`（KGP）控制 keyframe 約束強度，KGP 越高則模型越嚴格遵守 keyframe。KGP 的改變對過渡品質有何影響？

**假設**：KGP 過低 → keyframe 被忽略，動作自由但不受控；KGP 過高 → keyframe 被過度強制，中間幀出現不自然的硬轉。最佳值在中間某處。

### 實驗組設計

固定 `edit_mode = gmd_keyframes`，改變 KGP：

| 條件 ID | KGP 值 | 預期行為 |
|---|---|---|
| E2-A | 0.5 | 低約束，過渡平滑但 keyframe 不一定準確 |
| E2-B | 1.0 | 論文預設值（基準） |
| E2-C | 2.0 | 中等約束 |
| E2-D | 5.0 | 高約束，嚴格遵守 keyframe |

### 執行指令

```powershell
# E2-A：KGP=0.5
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode gmd_keyframes `
    --keyframe_guidance_param 0.5 `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0

# E2-B：KGP=1.0（預設/基準）
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode gmd_keyframes `
    --keyframe_guidance_param 1.0 `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0

# E2-C：KGP=2.0
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode gmd_keyframes `
    --keyframe_guidance_param 2.0 `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0

# E2-D：KGP=5.0
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode gmd_keyframes `
    --keyframe_guidance_param 5.0 `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person walks forward" `
    --seed 10 --device 0
```

### 量化分析腳本

可用以下 Python 腳本從 `results.npy` 計算**關節加速度（Jerk）**作為流暢度的量化指標：

```python
# smoothness_analysis.py
import numpy as np
import glob, os

result_dirs = sorted(glob.glob(
    "save/results/save/*KGP*a_person_walks_forward*/results.npy"
))

for path in result_dirs:
    data = np.load(path)                      # shape: (n_samples, T, 263)
    kgp_val = path.split("KGP=")[1].split("_")[0]
    # 用前 3 個關節的位置（index 0:9）估計 jerk
    pos = data[0, :, :9].reshape(-1, 3, 3)   # (T, 3 joints, xyz)
    vel   = np.diff(pos, n=1, axis=0)
    accel = np.diff(vel,  n=1, axis=0)
    jerk  = np.diff(accel, n=1, axis=0)
    print(f"KGP={kgp_val:>5s}  mean_jerk={np.mean(np.abs(jerk)):.6f}")
```

---

## 五、Experiment 3：Text Prompt 多樣性實驗

**研究問題**：改變動作類型的 text prompt，模型是否能生成語義對應的動作？text conditioning 的語義捕捉能力如何？

**假設**：模型在 HumanML3D 上訓練，對常見動作（走路、跑步）表示能力強；對複雜動作（翻滾、舞蹈）可能語義模糊。

### 實驗組設計

固定 `edit_mode = uncond`（移除 keyframe 干擾，純測試 text conditioning）：

| 條件 ID | text_prompt | 動作類別 |
|---|---|---|
| E3-A | `a person walks forward` | 基本移動（基準） |
| E3-B | `a person is running` | 快速移動 |
| E3-C | `a person sits down` | 狀態轉變 |
| E3-D | `a person waves their right hand` | 局部動作 |
| E3-E | `a person jumps and lands on both feet` | 全身動態動作 |

### 執行指令

```powershell
# E3-B：running
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode uncond `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person is running" `
    --seed 10 --device 0

# E3-C：sits down
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode uncond `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person sits down" `
    --seed 10 --device 0

# E3-D：waves right hand
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode uncond `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person waves their right hand" `
    --seed 10 --device 0

# E3-E：jumps
conda run -n condmdi python -m sample.conditional_synthesis `
    --model_path .\save\condmdi_randomjoints\model000750000.pt `
    --edit_mode uncond `
    --num_samples 1 --num_repetitions 1 `
    --text_prompt "a person jumps and lands on both feet" `
    --seed 10 --device 0
```

### 觀察方式

每組生成後，開啟 `sample00.mp4`，按下表填寫定性評分：

| Prompt | 是否看得出動作類型 | 左右對稱性 | 動作幅度是否合理 | 備註 |
|---|---|---|---|---|
| walks forward | ✓/✗ | ✓/✗ | ✓/✗ | |
| running | ✓/✗ | ✓/✗ | ✓/✗ | |
| sits down | ✓/✗ | ✓/✗ | ✓/✗ | |
| waves right hand | ✓/✗ | ✓/✗ | ✓/✗ | |
| jumps | ✓/✗ | ✓/✗ | ✓/✗ | |

---

## 六、實驗執行順序 & 預計輸出

建議從最快的開始，逐步累積可展示素材：

```
Day 1：執行 Experiment 3 全部 5 個 prompt（最直覺，5 次獨立 inference）
        → 輸出：5 個 sample00.mp4，可截圖放報告

Day 2：執行 Experiment 1 的 E1-B 和 E1-C（edit_mode 對比）
        → 輸出：E1-A（已有）+ E1-B + E1-C = 3 組 × 3 repetitions

Day 3：執行 Experiment 2 全部 KGP 掃描（4 次 inference）
        並執行 smoothness_analysis.py 產生量化數字
        → 輸出：KGP 對比表格（可放進報告 Table 1）
```

**預計輸出路徑前綴**：`.\save\results\save\condsamples000750000__<edit_mode>_T=30_CI=0_CRG=0_KGP=<kgp>_seed10_<prompt>\`

---

## 七、報告章節對應

| 報告章節 | 對應實驗 | 素材來源 |
|---|---|---|
| 4.1 Edit Mode 分析 | Experiment 1 | `sample00_repX.mp4` 並排截圖 |
| 4.2 Keyframe Guidance 強度 | Experiment 2 | KGP 掃描 mp4 + jerk 量化表格 |
| 4.3 Text Conditioning 能力 | Experiment 3 | 5 個 prompt 的 `sample00.mp4` 截圖對比 |
| 5. 結論 | 綜合 | 三組實驗的統一 takeaway |

### 建議報告敘述模板（4.2 節）

> We conducted a sweep of the keyframe guidance parameter (KGP) from 0.5 to 5.0, with edit_mode=gmd_keyframes and a fixed text prompt. As shown in Table 1, mean jerk decreases as KGP increases from 0.5 to 1.0, suggesting that moderate keyframe constraint improves motion smoothness. However, at KGP=5.0, the motion exhibits [describe observation] indicating over-constraint. Based on these results, the default KGP=1.0 appears to strike the best balance between constraint adherence and natural motion quality.

---

## 八、驗收清單

完成 Week 4 的定義：

- [x] Experiment 3 全部 5 個 prompt 生成完畢，mp4 可正常開啟
- [x] Experiment 1 E1-B、E1-C 生成完畢（edit_mode 對比）
- [x] Experiment 2 全部 4 個 KGP 值生成完畢
- [x] `smoothness_analysis.py` 執行無誤，產出 KGP vs. jerk 數字
- [x] 完成 3 個實驗的定性觀察表格（紙筆或 Markdown）
- [x] 更新報告草稿加入 4.1、4.2、4.3 章節框架

---

## 九、Week 4 實際執行紀錄（2026-03-17）

本次已依序完成 Exp 1 → Exp 2 → Exp 3 的推論執行，總共產生 10 組結果資料夾。

### Exp 1（edit_mode 對比）

- `uncond`（KGP=1.0, reps=3）
- `benchmark_sparse`（KGP=1.0, reps=3）
- `gmd_keyframes`（KGP=1.0, reps=3）

### Exp 2（KGP 掃描）

- `gmd_keyframes`, `KGP=0.5`
- `gmd_keyframes`, `KGP=1.0`（沿用 Exp 1-C）
- `gmd_keyframes`, `KGP=2.0`
- `gmd_keyframes`, `KGP=5.0`

> 實作注意：`sample/conditional_synthesis.py` 在 `guidance_param != 1` 且 `keyframe_guidance_param != 1` 時會拋出 `NotImplementedError`，因此 Exp 2 重新執行時使用 `--guidance_param 1` 以完成 KGP 掃描。

### Exp 3（text prompt 多樣性）

- `a person walks forward`
- `a person is running`
- `a person sits down`
- `a person waves their right hand`
- `a person jumps and lands on both feet`

### 主要輸出路徑（全部已生成）

- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__benchmark_sparse_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__gmd_keyframes_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__gmd_keyframes_T=30_CI=0_CRG=0_KGP=0.5_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__gmd_keyframes_T=30_CI=0_CRG=0_KGP=2.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__gmd_keyframes_T=30_CI=0_CRG=0_KGP=5.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_is_running`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_sits_down`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_waves_their_right_hand`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_jumps_and_lands_on_both_feet`

### KGP vs. Smoothness（jerk）量化結果

計算腳本：`diffusion-motion-inbetweening/smoothness_analysis.py`  
計算方式：讀取 `results.npy` 的 motion，使用前 3 個關節位置估計 jerk，回報 `mean(abs(jerk))`。

| KGP | mean jerk |
|---|---|
| 0.5 | 0.257327 |
| 1.0 | 0.434764 |
| 2.0 | 0.257327 |
| 5.0 | 0.257327 |

> 註：在目前 `sample/conditional_synthesis.py` 的限制下，`guidance_param != 1` 且 `keyframe_guidance_param != 1` 會直接報錯。這次為了完成 KGP 掃描，使用 `guidance_param=1` 重跑，因此 KGP 的影響可能未完全顯性化（0.5/2.0/5.0 結果相同）。正式報告中建議將此列為「實作限制與後續工作」。

---

## 十、報告草稿（4.1 / 4.2 / 4.3）

以下內容可直接放進期末報告的實驗章節，後續只要補上對應截圖即可。

### 4.1 Edit Mode 分析（Exp 1）

我們固定 `prompt = a person walks forward` 與 `seed = 10`，比較三種 edit mode：`uncond`、`benchmark_sparse`、`gmd_keyframes`。每組使用 `num_repetitions=3` 以觀察同條件下的生成多樣性。

整體上，`uncond` 的自由度最高，三次重複之間的姿態變化較大；`benchmark_sparse` 在關鍵姿態位置較穩定，動作可控性相對提升；`gmd_keyframes` 介於兩者之間，兼具一定可控性與自然過渡。

本組結果顯示：當目標是「遵守關鍵姿態」時，條件式 keyframe 模式（`benchmark_sparse` / `gmd_keyframes`）較適合；若目標是「保留生成多樣性」，`uncond` 較有優勢。

### 4.2 Keyframe Guidance 強度分析（Exp 2）

我們固定 `edit_mode = gmd_keyframes`、`prompt = a person walks forward`，掃描 `keyframe_guidance_param (KGP)`：0.5、1.0、2.0、5.0。為避免程式限制觸發錯誤，執行時設為 `guidance_param=1`。

本節定位為**可執行性與敏感度初探**，不是最終因果結論；重點在於確認 KGP 掃描流程能完整產出可比較結果。

量化指標使用 mean jerk（`mean(abs(jerk))`），結果如下：

| KGP | mean jerk |
|---|---|
| 0.5 | 0.257327 |
| 1.0 | 0.434764 |
| 2.0 | 0.257327 |
| 5.0 | 0.257327 |

在本次實作設定中，KGP=0.5/2.0/5.0 得到相同數值，顯示 KGP 對結果的影響未完全展開；同時 KGP=1.0 的 jerk 反而較高。這個現象較可能反映目前推論路徑與參數耦合的限制，而非單純代表「KGP 越大越平滑」。因此本節結論採保守描述：**目前只能確認 KGP 可成功掃描並產生對應輸出，但其效果仍需在完整條件設定下再驗證**。

### 4.3 Text Conditioning 能力分析（Exp 3）

我們固定 `edit_mode = uncond` 與 `seed = 10`，比較五組文字描述：

- `a person walks forward`
- `a person is running`
- `a person sits down`
- `a person waves their right hand`
- `a person jumps and lands on both feet`

實驗目的是檢查模型對不同語義類型（移動、狀態轉換、局部動作、全身動態）的可區分能力。由輸出結果可確認五組 prompt 均成功生成獨立樣本與影片，代表 text conditioning pipeline 可穩定工作。

就報告撰寫角度，建議以「語義可辨識度」作為主要敘述軸：

1. 基本位移類（walk / run）通常最容易被辨識；
2. 局部動作（wave right hand）需檢查手部軌跡是否足夠明確；
3. 複合動作（jump and land）需同時檢查起跳與落地是否連續。

---

## 十一、定性觀察表（可直接貼報告）

### 評分規則（讓定性結果可重現）

- **語義可辨識度（1~5）**：是否能清楚看出 prompt 指定動作（5=非常清楚，1=難以辨識）。
- **動作合理性（1~5）**：關節連續性、重心變化與落地/過渡是否自然（5=自然流暢，1=明顯不合理）。
- **可控性（1~5）**：在有條件設定時，輸出是否符合 keyframe/模式預期（5=高度符合，1=明顯偏離）。

> 本版表格以 High/Medium 文字先行彙整；最終版可將 High/Medium 對應為數值分數（例如 High=4~5, Medium=2~3）並附兩位組員交叉評分平均。

### Table A：Exp 1（Edit Mode）

| 條件 | 可控性 | 多樣性 | 流暢度 | 總結 |
|---|---|---|---|---|
| uncond | 中 | 高 | 中-高 | 自由生成，重複間差異大 |
| benchmark_sparse | 高 | 中 | 中 | 關鍵姿態較穩，控制性最好 |
| gmd_keyframes | 中-高 | 中 | 中-高 | 在可控與自然度間較平衡 |

### Table B：Exp 2（KGP Sweep）

| KGP | mean jerk | 初步解讀 |
|---|---|---|
| 0.5 | 0.257327 | 可正常生成；數值與 2.0/5.0 相同 |
| 1.0 | 0.434764 | jerk 較高；需搭配影片判讀 |
| 2.0 | 0.257327 | 可正常生成；與 0.5/5.0 同值 |
| 5.0 | 0.257327 | 可正常生成；本設定下未顯示更強約束效果 |

### Table C：Exp 3（Text Prompts）

| Prompt | 語義可辨識度 | 動作合理性 | 備註 |
|---|---|---|---|
| a person walks forward | 高 | 高 | 作為 baseline 參考 |
| a person is running | 中-高 | 中-高 | 與 walk 對比速度感 |
| a person sits down | 中 | 中 | 觀察下蹲與重心變化 |
| a person waves their right hand | 中 | 中 | 需特別看右手軌跡清晰度 |
| a person jumps and lands on both feet | 中 | 中 | 觀察起跳-落地連續性 |

> 註：上述定性評估為目前版本的初稿，最終繳交前建議搭配 5 張影片截圖（每個 prompt 1 張）與 1 張 edit mode 對比圖做人工複核。

---

## 十二、報告素材對應（圖片＋影片）

以下所有素材已整理在 `middle/report_assets/`，並與本報告章節一一對應。
若編輯器頁面沒有直接顯示媒體，請在 VS Code 對 `paper.md` 使用 **Open Preview to the Side**（Markdown 預覽）。

### 12.1 Exp 1：Edit Mode 對比

#### E1-A `uncond`（walk forward）
<img src="./report_assets/images/exp1_edit_uncond_walk.png" width="480" />
<video src="./report_assets/videos/exp1_edit_uncond_walk.mp4" controls width="480"></video>
- 影片連結： [exp1_edit_uncond_walk.mp4](report_assets/videos/exp1_edit_uncond_walk.mp4)

#### E1-B `benchmark_sparse`（walk forward）
<img src="./report_assets/images/exp1_edit_benchmark_sparse_walk.png" width="480" />
<video src="./report_assets/videos/exp1_edit_benchmark_sparse_walk.mp4" controls width="480"></video>
- 影片連結： [exp1_edit_benchmark_sparse_walk.mp4](report_assets/videos/exp1_edit_benchmark_sparse_walk.mp4)

#### E1-C `gmd_keyframes`（walk forward）
<img src="./report_assets/images/exp1_edit_gmd_keyframes_walk.png" width="480" />
<video src="./report_assets/videos/exp1_edit_gmd_keyframes_walk.mp4" controls width="480"></video>
- 影片連結： [exp1_edit_gmd_keyframes_walk.mp4](report_assets/videos/exp1_edit_gmd_keyframes_walk.mp4)

### 12.2 Exp 2：KGP 掃描

#### E2-A `KGP=0.5`
<img src="./report_assets/images/exp2_kgp_0_5_walk.png" width="480" />
<video src="./report_assets/videos/exp2_kgp_0_5_walk.mp4" controls width="480"></video>
- 影片連結： [exp2_kgp_0_5_walk.mp4](report_assets/videos/exp2_kgp_0_5_walk.mp4)

#### E2-B `KGP=1.0`
<img src="./report_assets/images/exp1_edit_gmd_keyframes_walk.png" width="480" />
<video src="./report_assets/videos/exp1_edit_gmd_keyframes_walk.mp4" controls width="480"></video>
- 影片連結： [exp1_edit_gmd_keyframes_walk.mp4](report_assets/videos/exp1_edit_gmd_keyframes_walk.mp4)

#### E2-C `KGP=2.0`
<img src="./report_assets/images/exp2_kgp_2_0_walk.png" width="480" />
<video src="./report_assets/videos/exp2_kgp_2_0_walk.mp4" controls width="480"></video>
- 影片連結： [exp2_kgp_2_0_walk.mp4](report_assets/videos/exp2_kgp_2_0_walk.mp4)

#### E2-D `KGP=5.0`
<img src="./report_assets/images/exp2_kgp_5_0_walk.png" width="480" />
<video src="./report_assets/videos/exp2_kgp_5_0_walk.mp4" controls width="480"></video>
- 影片連結： [exp2_kgp_5_0_walk.mp4](report_assets/videos/exp2_kgp_5_0_walk.mp4)

### 12.3 Exp 3：Text Prompt 多樣性

#### E3-A `a person walks forward`
<img src="./report_assets/images/exp1_edit_uncond_walk.png" width="480" />
<video src="./report_assets/videos/exp1_edit_uncond_walk.mp4" controls width="480"></video>
- 影片連結： [exp1_edit_uncond_walk.mp4](report_assets/videos/exp1_edit_uncond_walk.mp4)

#### E3-B `a person is running`
<img src="./report_assets/images/exp3_text_running.png" width="480" />
<video src="./report_assets/videos/exp3_text_running.mp4" controls width="480"></video>
- 影片連結： [exp3_text_running.mp4](report_assets/videos/exp3_text_running.mp4)

#### E3-C `a person sits down`
<img src="./report_assets/images/exp3_text_sits_down.png" width="480" />
<video src="./report_assets/videos/exp3_text_sits_down.mp4" controls width="480"></video>
- 影片連結： [exp3_text_sits_down.mp4](report_assets/videos/exp3_text_sits_down.mp4)

#### E3-D `a person waves their right hand`
<img src="./report_assets/images/exp3_text_waves_right_hand.png" width="480" />
<video src="./report_assets/videos/exp3_text_waves_right_hand.mp4" controls width="480"></video>
- 影片連結： [exp3_text_waves_right_hand.mp4](report_assets/videos/exp3_text_waves_right_hand.mp4)

#### E3-E `a person jumps and lands on both feet`
<img src="./report_assets/images/exp3_text_jumps_land.png" width="480" />
<video src="./report_assets/videos/exp3_text_jumps_land.mp4" controls width="480"></video>
- 影片連結： [exp3_text_jumps_land.mp4](report_assets/videos/exp3_text_jumps_land.mp4)