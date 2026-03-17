# Report Assets Index (Week 4)

本資料夾整理了期末報告可直接使用的 demo 影片與預覽圖片。

## Folder Structure

- `videos/`：10 支報告 demo（`.mp4`）
- `images/`：對應 10 張預覽圖（由影片擷取第 1 秒畫面，`.png`）

---

## Experiment 1: Edit Mode 對比（固定 prompt + seed）

| ID | Video | Image | Condition |
|---|---|---|---|
| E1-A | `videos/exp1_edit_uncond_walk.mp4` | `images/exp1_edit_uncond_walk.png` | `edit_mode=uncond`, prompt=`a person walks forward`, seed=10 |
| E1-B | `videos/exp1_edit_benchmark_sparse_walk.mp4` | `images/exp1_edit_benchmark_sparse_walk.png` | `edit_mode=benchmark_sparse`, prompt=`a person walks forward`, seed=10 |
| E1-C | `videos/exp1_edit_gmd_keyframes_walk.mp4` | `images/exp1_edit_gmd_keyframes_walk.png` | `edit_mode=gmd_keyframes`, prompt=`a person walks forward`, seed=10 |

---

## Experiment 2: KGP 掃描（固定 prompt + edit_mode）

| ID | Video | Image | Condition |
|---|---|---|---|
| E2-A | `videos/exp2_kgp_0_5_walk.mp4` | `images/exp2_kgp_0_5_walk.png` | `edit_mode=gmd_keyframes`, `KGP=0.5`, prompt=`a person walks forward`, seed=10 |
| E2-B | `videos/exp1_edit_gmd_keyframes_walk.mp4` | `images/exp1_edit_gmd_keyframes_walk.png` | `edit_mode=gmd_keyframes`, `KGP=1.0`, prompt=`a person walks forward`, seed=10 |
| E2-C | `videos/exp2_kgp_2_0_walk.mp4` | `images/exp2_kgp_2_0_walk.png` | `edit_mode=gmd_keyframes`, `KGP=2.0`, prompt=`a person walks forward`, seed=10 |
| E2-D | `videos/exp2_kgp_5_0_walk.mp4` | `images/exp2_kgp_5_0_walk.png` | `edit_mode=gmd_keyframes`, `KGP=5.0`, prompt=`a person walks forward`, seed=10 |

---

## Experiment 3: Text Prompt 多樣性（固定 edit_mode + seed）

| ID | Video | Image | Condition |
|---|---|---|---|
| E3-A | `videos/exp1_edit_uncond_walk.mp4` | `images/exp1_edit_uncond_walk.png` | prompt=`a person walks forward`, `edit_mode=uncond`, seed=10 |
| E3-B | `videos/exp3_text_running.mp4` | `images/exp3_text_running.png` | prompt=`a person is running`, `edit_mode=uncond`, seed=10 |
| E3-C | `videos/exp3_text_sits_down.mp4` | `images/exp3_text_sits_down.png` | prompt=`a person sits down`, `edit_mode=uncond`, seed=10 |
| E3-D | `videos/exp3_text_waves_right_hand.mp4` | `images/exp3_text_waves_right_hand.png` | prompt=`a person waves their right hand`, `edit_mode=uncond`, seed=10 |
| E3-E | `videos/exp3_text_jumps_land.mp4` | `images/exp3_text_jumps_land.png` | prompt=`a person jumps and lands on both feet`, `edit_mode=uncond`, seed=10 |

---

## Suggested Usage in Report

- 4.1 Edit Mode：使用 E1-A / E1-B / E1-C 三張圖並排。
- 4.2 KGP Sweep：使用 E2-A / E2-B / E2-C / E2-D 四張圖或四支短片。
- 4.3 Text Conditioning：使用 E3-A~E3-E 五張圖做語義對比。

---

## Source

原始輸出來自：
`C:\Users\julia\Desktop\電腦動畫\diffusion-motion-inbetweening\save\results\save\`
