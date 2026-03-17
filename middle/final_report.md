# Final Report

## Reproducing and Extending CondMDI for Motion In-betweening

**課程**：ILE5030 Computer Animation and Special Effects  
**日期**：2026-03-17

---

## 1. 問題與解法

- **問題**：在稀疏 keyframe 與部分關節約束下，如何生成自然且可控的人體動作補間。  
- **解法**：採用 CondMDI（Diffusion + keyframe masking + text conditioning），並透過三組 ablation（Exp1/Exp2/Exp3）驗證可控性、穩定性與語義能力。

---

## 2. 實驗設定

- **模型**：`save/model000750000.pt`  
- **資料表徵**：HumanML3D（22 joints，263-dim）  
- **固定 seed**：10  
- **主要 prompt baseline**：`a person walks forward`  
- **輸出目錄**：`diffusion-motion-inbetweening/save/results/save/`  
- **重點限制**：`guidance_param != 1` 且 `keyframe_guidance_param != 1` 時，程式會觸發 `NotImplementedError`。

---

## 3. 實驗設計

### Exp 1：Edit Mode 對比
固定 `prompt + seed`，比較 `uncond / benchmark_sparse / gmd_keyframes`。

### Exp 2：KGP 掃描
固定 `prompt + edit_mode=gmd_keyframes`，比較 KGP=`0.5 / 1.0 / 2.0 / 5.0`。  
（為避免限制，執行時使用 `guidance_param=1`。）

### Exp 3：Text Prompt 多樣性
固定 `edit_mode=uncond + seed`，比較 5 種文字描述。

---

## 4. 結果與分析

### 4.1 Edit Mode 分析（Exp 1）
固定 `a person walks forward` 與 `seed=10`：
- `uncond`：自由度高，多樣性高。
- `benchmark_sparse`：可控性較高，關鍵姿態較穩。
- `gmd_keyframes`：可控與自然度折衷。

### 4.2 Keyframe Guidance 強度（Exp 2）
本節定位為**可執行性與敏感度初探**，非最終因果結論。

| KGP | mean jerk |
|---|---|
| 0.5 | 0.257327 |
| 1.0 | 0.434764 |
| 2.0 | 0.257327 |
| 5.0 | 0.257327 |

解讀：KGP 在本次設定下影響未完全展開（0.5/2.0/5.0 同值），後續需在完整資料與完整條件下再驗證。

### 4.3 Text Conditioning 能力（Exp 3）
比較以下 5 組 prompt：
- `a person walks forward`
- `a person is running`
- `a person sits down`
- `a person waves their right hand`
- `a person jumps and lands on both feet`

五組均成功產生可播放結果，顯示 text conditioning pipeline 可穩定工作。

---

## 5. 定性觀察表

### 評分規則（可重現）
- **語義可辨識度（1~5）**
- **動作合理性（1~5）**
- **可控性（1~5）**（適用於有條件設定）

### Table A：Exp 1（Edit Mode）
| 條件 | 可控性 | 多樣性 | 流暢度 | 總結 |
|---|---|---|---|---|
| uncond | 中 | 高 | 中-高 | 自由生成，重複間差異大 |
| benchmark_sparse | 高 | 中 | 中 | 關鍵姿態較穩，控制性最好 |
| gmd_keyframes | 中-高 | 中 | 中-高 | 在可控與自然度間較平衡 |

### Table B：Exp 2（KGP Sweep）
| KGP | mean jerk | 初步解讀 |
|---|---|---|
| 0.5 | 0.257327 | 可正常生成；與 2.0/5.0 同值 |
| 1.0 | 0.434764 | jerk 較高；需搭配影片判讀 |
| 2.0 | 0.257327 | 可正常生成；與 0.5/5.0 同值 |
| 5.0 | 0.257327 | 可正常生成；未顯示更強約束效果 |

### Table C：Exp 3（Text Prompts）
| Prompt | 語義可辨識度 | 動作合理性 | 備註 |
|---|---|---|---|
| a person walks forward | 高 | 高 | baseline |
| a person is running | 中-高 | 中-高 | 與 walk 對比速度感 |
| a person sits down | 中 | 中 | 觀察下蹲與重心變化 |
| a person waves their right hand | 中 | 中 | 右手軌跡清晰度 |
| a person jumps and lands on both feet | 中 | 中 | 起跳-落地連續性 |

---

## 6. 媒體素材（圖片＋影片）

素材總表： [report_assets/ASSET_INDEX.md](report_assets/ASSET_INDEX.md)

量化表： [report_assets/kgp_jerk_table.csv](report_assets/kgp_jerk_table.csv)

### Exp 1 範例
<img src="./report_assets/images/exp1_edit_uncond_walk.png" width="480" />
<video src="./report_assets/videos/exp1_edit_uncond_walk.mp4" controls width="480"></video>

### Exp 2 範例
<img src="./report_assets/images/exp2_kgp_0_5_walk.png" width="480" />
<video src="./report_assets/videos/exp2_kgp_0_5_walk.mp4" controls width="480"></video>

### Exp 3 範例
<img src="./report_assets/images/exp3_text_running.png" width="480" />
<video src="./report_assets/videos/exp3_text_running.mp4" controls width="480"></video>

---

## 7. 限制與後續工作

- 目前採最小可運行資料配置，尚未完成完整指標重現（FID / R-Precision / Foot Skating）。
- KGP 掃描受程式條件限制，後續需在完整設定下再做因果驗證。
- 下一步：補齊完整 HumanML3D、擴大 prompt 與 keyframe 密度實驗，完成正式量化比較。

---

## 8. 實驗延伸目標（挑戰）

- 比較不同 keyframe 密度與約束設定的影響。
- 測試非標準關節約束（例如只固定手部/腳部）。
- 測試文字引導補間的語義可控性。
- 在完整 HumanML3D 上重現 FID / R-Precision / Foot Skating（後續）。

---

## 9. 延伸實驗執行結果

### 9.1 比較不同 keyframe 密度與約束設定的影響

已完成以下案例：
- `gmd_keyframes`, `n_keyframes=3`
- `gmd_keyframes`, `n_keyframes=8`
- `benchmark_sparse`, `transition_length=10`
- `benchmark_sparse`, `transition_length=30`

輸出位置：
- `save/results/extension/exp1_density_n3`
- `save/results/extension/exp1_density_n8`
- `save/results/save/condsamples000750000__benchmark_sparse_T=10_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__benchmark_sparse_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward`

#### `n_keyframes=3`
<img src="./report_assets/extensions/images/exp1_density_n3.png" width="480" />
<video src="./report_assets/extensions/videos/exp1_density_n3.mp4" controls width="480"></video>

#### `n_keyframes=8`
<img src="./report_assets/extensions/images/exp1_density_n8.png" width="480" />
<video src="./report_assets/extensions/videos/exp1_density_n8.mp4" controls width="480"></video>

#### `benchmark_sparse, transition_length=10`
<img src="./report_assets/extensions/images/exp1_constraint_sparse_t10.png" width="480" />
<video src="./report_assets/extensions/videos/exp1_constraint_sparse_t10.mp4" controls width="480"></video>

#### `benchmark_sparse, transition_length=30`
<img src="./report_assets/extensions/images/exp1_constraint_sparse_t30.png" width="480" />
<video src="./report_assets/extensions/videos/exp1_constraint_sparse_t30.mp4" controls width="480"></video>

### 9.2 測試非標準關節約束（只固定手部/腳部）

已完成以下案例：
- `right_wrist` + prompt=`a person waves their right hand`
- `pelvis_feet` + prompt=`a person walks forward`
- `lower_body` + prompt=`a person is running`

輸出位置：
- `save/results/save/condsamples000750000__right_wrist_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_waves_their_right_hand`
- `save/results/save/condsamples000750000__pelvis_feet_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_walks_forward`
- `save/results/save/condsamples000750000__lower_body_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_is_running`

#### `right_wrist`
<img src="./report_assets/extensions/images/exp2_right_wrist.png" width="480" />
<video src="./report_assets/extensions/videos/exp2_right_wrist.mp4" controls width="480"></video>

#### `pelvis_feet`
<img src="./report_assets/extensions/images/exp2_pelvis_feet.png" width="480" />
<video src="./report_assets/extensions/videos/exp2_pelvis_feet.mp4" controls width="480"></video>

#### `lower_body`
<img src="./report_assets/extensions/images/exp2_lower_body.png" width="480" />
<video src="./report_assets/extensions/videos/exp2_lower_body.mp4" controls width="480"></video>

### 9.3 測試文字引導補間的語義可控性

已完成以下新增 prompt：
- `a person is dancing`
- `a person kicks with the right leg`
- `a person turns around and walks away`
- `a person squats down and stands up`

輸出位置：
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_is_dancing`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_kicks_with_the_right_leg`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_turns_around_and_walks_away`
- `save/results/save/condsamples000750000__uncond_T=30_CI=0_CRG=0_KGP=1.0_seed10_a_person_squats_down_and_stands_up`

#### `a person is dancing`
<img src="./report_assets/extensions/images/exp3_text_dancing.png" width="480" />
<video src="./report_assets/extensions/videos/exp3_text_dancing.mp4" controls width="480"></video>

#### `a person kicks with the right leg`
<img src="./report_assets/extensions/images/exp3_text_kick.png" width="480" />
<video src="./report_assets/extensions/videos/exp3_text_kick.mp4" controls width="480"></video>

#### `a person turns around and walks away`
<img src="./report_assets/extensions/images/exp3_text_turn_away.png" width="480" />
<video src="./report_assets/extensions/videos/exp3_text_turn_away.mp4" controls width="480"></video>

#### `a person squats down and stands up`
<img src="./report_assets/extensions/images/exp3_text_squat_stand.png" width="480" />
<video src="./report_assets/extensions/videos/exp3_text_squat_stand.mp4" controls width="480"></video>

### 9.4 在完整 HumanML3D 上重現 FID / R-Precision / Foot Skating

此項已實際嘗試執行 `eval/eval_humanml_condmdi.py`，但目前**無法完成正式重現**，原因有兩個：

1. 目前本地 HumanML3D motion data 僅有 1 筆樣本，無法支撐正式統計指標。
2. evaluator 需要額外 checkpoint：`t2m/text_mot_match/model/finest.tar`，目前本地不存在，執行時會直接報 `FileNotFoundError`。

因此，第 4 項目前狀態為：
- **已完成可執行性驗證**：確認 evaluation entrypoint 可啟動到 evaluator 載入階段。
- **尚未完成正式指標重現**：需先補齊完整資料集與 evaluator checkpoint。

### 9.5 延伸素材整理

上述新實驗的影片與預覽圖已整理到：
- `middle/report_assets/extensions/videos/`
- `middle/report_assets/extensions/images/`
