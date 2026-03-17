# Final Project Proposal

## ILE5030 Computer Animation and Special Effects (26S)

**日期**：2026 年 3 月  
**組別類型**：2 人一組  
**主題方向**：Implement a Paper（實作一篇論文）

---

## 題目

**Flexible Motion In-betweening with Diffusion Models 之重現與延伸實驗**  
*Reproducing and Extending CondMDI: Flexible Motion In-betweening with Diffusion Models*

---

## 問題與解法（符合課程要求）

- **問題**：在稀疏 keyframe 與不完整關節約束下，如何生成自然且可控的人體動作補間。  
- **解法**：使用 CondMDI（Diffusion + keyframe masking + text conditioning）並透過 Exp1/Exp2/Exp3 ablation 驗證其可控性與穩定性。

---

## 可交 Proposal 版本（問題-方法-實驗設計-驗收指標）

### 1) 問題（Problem）

在 CondMDI 的條件式補間中，當 keyframe 約束變強或條件分布較稀疏時，容易出現**動作不自然（抖動/不連續）**與**可控性和流暢度難以同時兼顧**的現象。  
本專題要回答：

> 如何在維持 keyframe 可控性的前提下，提升生成動作的自然度與語義一致性？

### 2) 方法（Method）

本專題採用「重現 + 系統性 ablation」方法：

1. 以 CondMDI 預訓練模型作為基線，固定 seed 與輸入設定。  
2. 分三個軸進行對照：
  - **Exp1：Edit Mode**（`uncond / benchmark_sparse / gmd_keyframes`）
  - **Exp2：KGP 強度**（`0.5 / 1.0 / 2.0 / 5.0`）
  - **Exp3：Text Prompt 多樣性**（5 種語義動作）
3. 以影片觀察 + 定性量表 + jerk 指標做三重驗證。

### 3) 實驗設計（Experimental Design）

| 實驗 | 固定變數 | 改變變數 | 目的 |
|---|---|---|---|
| Exp1 | prompt + seed | edit_mode | 比較可控性與多樣性 |
| Exp2 | prompt + edit_mode | keyframe_guidance_param | 觀察約束強度對流暢度的影響 |
| Exp3 | edit_mode + seed | text_prompt | 驗證語義可辨識度與動作合理性 |

**輸出內容**：
- 每組 `results.npy` + `sample00.mp4`
- 報告素材圖與影片（`middle/report_assets/`）
- 定性觀察表（Table A/B/C）
- KGP jerk 量化表（`kgp_jerk_table.csv`）

### 4) 驗收指標（Acceptance Criteria）

#### A. 功能驗收
- 三組實驗（Exp1/Exp2/Exp3）皆可成功生成結果。
- 每組均有可播放影片與對應輸出檔案。

#### B. 分析驗收
- 完成 4.1 / 4.2 / 4.3 章節與定性表格。
- 完成至少一個量化指標（jerk）並可追溯到原始輸出路徑。

#### C. 可交付驗收
- Proposal 文件完整（問題、方法、實驗設計、驗收指標）。
- 期末報告具備：方法說明、結果圖表、限制討論、後續工作。

---

## 論文來源

- **標題**：Flexible Motion In-betweening with Diffusion Models  
- **作者**：Setareh Cohan, Guy Tevet, Daniele Reda, Xue Bin Peng, Michiel van de Panne  
- **發表**：ACM SIGGRAPH 2024 Conference Papers, Article No. 69  
- **DOI**：https://doi.org/10.1145/3641519.3657414  
- **arXiv**：https://arxiv.org/abs/2405.11126  
- **開源程式碼**：https://github.com/setarehc/diffusion-motion-inbetweening（MIT License）

---

## 問題描述與動機

Motion In-betweening（動作補間）是角色動畫的核心任務之一：動畫師只需設定少量關鍵影格（keyframe），系統自動生成中間的過渡動作。傳統方法依賴線性插值或反向運動學（IK），生成結果常不自然；深度學習方法雖有改善，但常無法同時兼顧稀疏 keyframe、部分關節約束、與語意控制。

CondMDI 以 DDPM 為基礎，提供統一條件生成框架，可同時處理 keyframe 條件與文字條件，與本課程 Keyframing / Motion Editing 主題高度對應。

---

## 計畫目標

### 主要目標（必達）
1. 建立環境並跑通 inference pipeline。  
2. 理解 DDPM、MDM 與 CondMDI 的 keyframe conditioning 機制。  
3. 完成 3 組可重現實驗（Exp1/Exp2/Exp3），提供影片、截圖、定性表格與可追溯輸出路徑。

### 延伸目標（挑戰）
4. 比較不同 keyframe 密度與約束設定的影響。  
5. 測試非標準關節約束（例如只固定手部/腳部）。  
6. 測試文字引導補間的語義可控性。  
7. 在完整 HumanML3D 上重現 FID / R-Precision / Foot Skating（後續）。

---

## 技術方法

```text
Input: sparse/partial keyframes + text
  -> keyframe masking
  -> transformer-based diffusion model (MDM backbone)
  -> output full motion sequence
```

**資料集**：HumanML3D（22 joints，263-dim representation）

**評估（兩層）**
- **本次可交付層**：影片觀察、定性表格、KGP jerk 量化
- **完整重現層（後續）**：FID、R-Precision、Foot Skating

---

## 工作分配計畫

| 時間 | 工作內容 |
|---|---|
| Week 1 | 閱讀 MDM + CondMDI，補 DDPM 基礎 |
| Week 2 | 環境建置、資料與模型下載、跑通 inference |
| Week 3 | 程式架構閱讀與條件機制理解 |
| Week 4 | 設計並執行 ablation / 自訂約束實驗 |
| Week 5 | 整理結果與展示素材 |
| Week 6 | 撰寫報告與簡報 |

---

## 預期成果

1. 可重現的 CondMDI inference 流程與 demo 影片。  
2. 一組有對照關係的 ablation 實驗結果。  
3. 期末報告（方法、實驗、分析、限制與後續工作）。

---

## 相關資源

- MDM（ICLR 2023）：https://github.com/GuyTevet/motion-diffusion-model  
- DDPM（NeurIPS 2020）  
- HumanML3D：https://github.com/EricGuo5513/HumanML3D  
- CondMDI Project Page：https://setarehc.github.io/CondMDI/
