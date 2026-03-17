
---

## Flexible Motion In-betweening with Diffusion Models (CondMDI)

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
3. **定量重現**：在 HumanML3D dataset 上重現論文中報告的核心評估指標（FID、R-precision、foot skating）。

#### 延伸目標（挑戰）
4. **Ablation 分析**：系統性比較不同 keyframe 密度（5%、10%、25%、50% 關鍵影格）對生成品質的影響，並視覺化分析。
5. **自訂約束實驗**：設計非標準的關節約束情境（例如：只固定手部或腳部位置），觀察模型的泛化能力。
6. **文字引導補間**：結合 text conditioning，測試「走路」→「跳躍」等語意驅動的動作過渡生成。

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

**評估指標**：
- **FID**（Fréchet Inception Distance）— 生成動作分布品質
- **R-Precision** — 文字-動作一致性
- **Foot Skating** — 物理合理性
- 主觀視覺評估（stick figure 及 SMPL mesh 動畫）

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

- [ ] `conda activate condmdi` 後 `python -c "import torch; print(torch.cuda.is_available())"` 回傳 `True`
- [ ] `ffmpeg -version` 正常執行
- [ ] `dataset/HumanML3D/` 資料夾存在且包含 `Mean.npy`、`Std.npy`
- [ ] `save/condmdi_randomjoints/model000750000.pt` 檔存在
- [ ] 執行 `python -m sample.generate ...` 不報錯，產生 `.mp4` 檔案
- [ ] 能開啟 `.mp4` 看到火柴人動起來
- [ ] 嘗試修改 `--text_prompt` 為不同動作描述，觀察生成結果差異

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