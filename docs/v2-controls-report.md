# Lazarus v2 Controls Report

Generated directly from saved model configs (`job.json`), saved analysis results (`result.json`), and cached IBL trial tables by [`generate_v2_controls_report.py`](generate_v2_controls_report.py). No p-values are reported here (they remain in raw `result.json` files only). All SGW ratios compare embedding geometry (`between / within`); the ratio is a shape-distance ratio, not a correlation.

## 1. Settings Used (Read from Saved Configs)

### Model Training Configs

| Setting | Step 3 (All Units) | Step 4 (Matched 34u / 217t) |
|---|---|---|
| Models (`job.json` verified) | 65 (64 on disk) | 135 (135 on disk) |
| Mode | time | time |
| Window | align=stimOn_times, pre_s=0.5, post_s=2.0 | align=stimOn_times, pre_s=0.5, post_s=2.0 |
| Bin size (ms) | 20 (125 bins/trial) | 20 (125 bins/trial) |
| Reaction-time filter (from root dataset specs) | rt_min_s=0.08, rt_max_s=2.0 | rt_min_s=0.08, rt_max_s=2.0 |
| CEBRA seeds | [0, 1, 2, 3, 4] | [0, 1, 2, 3, 4] |
| `batch_size` | `512` | `512` |
| `distance` | `"cosine"` | `"cosine"` |
| `learning_rate` | `0.0003` | `0.0003` |
| `max_iterations` | `5000` | `5000` |
| `model_architecture` | `"offset5-model"` | `"offset5-model"` |
| `output_dimension` | `8` | `8` |
| `temperature` | `1.0` | `1.0` |
| `time_offsets` | `5` | `5` |

### Post-Training Phase Cutting & SGW Analysis Configs

| Setting | Step 3 | Step 4 |
|---|---|---|
| Analyses (`result.json` verified) | 76 (76 on disk) | 180 (180 on disk) |
| `metric` | geodesic | geodesic |
| `normalize` | [False, True] | [False, True] |
| `n_quantile` | [100] | [100] |
| `max_points` | [0] (all points, no subsampling) | [0] (all points, no subsampling) |
| Phase cutting (`app/analysis/phases.py`) | 15 bins (300 ms) per phase, 2 edge bins free at each end; `pre_stim`: `stimOn - 0.34 s`, `stim`: `stimOn + 0.00 s`, `move`: `firstMovement - 0.10 s`, `feedback`: `feedback + 0.00 s`; drop trial from all 4 phases if any phase does not fit | Same |
| Unit/trial matching | All good (`label == 1`) units; all RT-filtered trials except `CSH_ZAD_029` (532 random trials, seed 0, shared by CA1 and DG) | 34 random units × 217 random trials per draw (seeds 0, 1, 2); same trials across regions in same session; same 34 units across Control 1 Split 42 halves A & B; no Step 3 model reuse |

## 2. Recordings

### Step 3 Recordings (All Units)

| Recording | Session (EID) | Region | Units | Trials Before RT Filter (Valid Events) | Trials After RT Filter | Trials Trained | Trials Dropped by Phase Cutting | Trials Kept | Points per Phase |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| PL015 2022-02-21 CA1 | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 434 | 34 | 400 | 6000 |
| Split 42 · A | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 217 | 21 | 196 | 2940 |
| Split 42 · B | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 217 | 13 | 204 | 3060 |
| Split 43 · A | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 217 | 16 | 201 | 3015 |
| Split 43 · B | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 217 | 18 | 199 | 2985 |
| Split 44 · A | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 217 | 20 | 197 | 2955 |
| Split 44 · B | `9a6e127b…` (PL015 2022-02-21) | CA1 | 62 | 627 | 434 | 217 | 14 | 203 | 3045 |
| PL015 2022-02-20 CA1 | `64977c74…` (PL015 2022-02-20) | CA1 | 34 | 786 | 498 | 498 | 17 | 481 | 7215 |
| KS096 2022-06-20 CA1 | `446f4724…` (KS096 2022-06-20) | CA1 | 39 | 701 | 532 | 532 | 2 | 530 | 7950 |
| CSH_ZAD_022 2020-05-21 VISp | `41431f53…` (CSH_ZAD_022 2020-05-21) | VISp | 63 | 569 | 315 | 315 | 25 | 290 | 4350 |
| CSH_ZAD_022 2020-05-21 MV | `41431f53…` (CSH_ZAD_022 2020-05-21) | MV | 103 | 569 | 315 | 315 | 25 | 290 | 4350 |
| CSH_ZAD_029 2020-09-14 CA1 (532t) | `fcd49e34…` (CSH_ZAD_029 2020-09-14) | CA1 | 82 | 1276 | 1204 | 532 | 13 | 519 | 7785 |
| CSH_ZAD_029 2020-09-14 DG (532t) | `fcd49e34…` (CSH_ZAD_029 2020-09-14) | DG | 90 | 1276 | 1204 | 532 | 13 | 519 | 7785 |

### Step 4 Recordings (Matched 34 Units × 217 Trials, Draws 0–2)

Every Step 4 recording uses 34 units and 217 trials per draw (the largest count every full recording and both halves of Control 1 Split 42 can supply: Split 42 splits the 434 RT-filtered trials of `PL015 2022-02-21` into 217 and 217 trials). Within each draw, same-session regions (`CSH_ZAD_022` VISp/MV and `CSH_ZAD_029` CA1/DG) share the exact same 217 trials, and Control 1 Split 42 halves A and B share the exact same 34 units.

| Recording | Units | Trials Trained | Draw 0: Dropped / Kept (Pts/Phase) | Draw 1: Dropped / Kept (Pts/Phase) | Draw 2: Dropped / Kept (Pts/Phase) |
|---|---:|---:|---|---|---|
| Split 42 · A (PL015 2022-02-21 CA1) | 34 | 217 | 21 / 196 (2940) | 21 / 196 (2940) | 21 / 196 (2940) |
| Split 42 · B (PL015 2022-02-21 CA1) | 34 | 217 | 13 / 204 (3060) | 13 / 204 (3060) | 13 / 204 (3060) |
| PL015 2022-02-21 CA1 | 34 | 217 | 15 / 202 (3030) | 14 / 203 (3045) | 17 / 200 (3000) |
| PL015 2022-02-20 CA1 | 34 | 217 | 9 / 208 (3120) | 10 / 207 (3105) | 7 / 210 (3150) |
| KS096 2022-06-20 CA1 | 34 | 217 | 2 / 215 (3225) | 1 / 216 (3240) | 1 / 216 (3240) |
| CSH_ZAD_022 2020-05-21 VISp | 34 | 217 | 17 / 200 (3000) | 17 / 200 (3000) | 20 / 197 (2955) |
| CSH_ZAD_022 2020-05-21 MV | 34 | 217 | 17 / 200 (3000) | 17 / 200 (3000) | 20 / 197 (2955) |
| CSH_ZAD_029 2020-09-14 CA1 | 34 | 217 | 7 / 210 (3150) | 7 / 210 (3150) | 5 / 212 (3180) |
| CSH_ZAD_029 2020-09-14 DG | 34 | 217 | 7 / 210 (3150) | 7 / 210 (3150) | 5 / 212 (3180) |

## 3. Results

`normalize = False` (raw geodesic) and `normalize = True` (normalized geodesic) are kept in separate tables. For Control 4, same-seed pairs are excluded from `between` and reported separately in the `Same-Seed` column (`—` for controls comparing distinct models).

### 3.1 Step 3 (All Units) — `normalize = False`

| Control | Phase / Pair | Between | Within A | Within B | Pooled Within | Ratio | Same-Seed | Above Noise? |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Control 1 (split 42) | `pre_stim` | 1.7127 | 0.4961 | 0.5714 | 0.5338 | **3.209** | — | baseline |
| Control 1 (split 42) | `stim` | 1.4700 | 0.4488 | 0.4044 | 0.4266 | **3.446** | — | baseline |
| Control 1 (split 42) | `move` | 1.5942 | 0.4424 | 0.4363 | 0.4394 | **3.628** | — | baseline |
| Control 1 (split 42) | `feedback` | 2.1234 | 0.4876 | 0.5505 | 0.5190 | **4.091** | — | baseline |
| Control 1 (split 43) | `pre_stim` | 1.1579 | 0.5651 | 0.6603 | 0.6127 | **1.890** | — | baseline |
| Control 1 (split 43) | `stim` | 0.9911 | 0.5212 | 0.4808 | 0.5010 | **1.978** | — | baseline |
| Control 1 (split 43) | `move` | 1.0752 | 0.5761 | 0.5799 | 0.5780 | **1.860** | — | baseline |
| Control 1 (split 43) | `feedback` | 1.4141 | 0.7070 | 0.8646 | 0.7858 | **1.800** | — | baseline |
| Control 1 (split 44) | `pre_stim` | 1.7470 | 0.4776 | 0.5132 | 0.4954 | **3.526** | — | baseline |
| Control 1 (split 44) | `stim` | 1.4143 | 0.4930 | 0.4080 | 0.4505 | **3.139** | — | baseline |
| Control 1 (split 44) | `move` | 1.4311 | 0.5687 | 0.4634 | 0.5161 | **2.773** | — | baseline |
| Control 1 (split 44) | `feedback` | 1.9029 | 0.6738 | 0.6887 | 0.6812 | **2.793** | — | baseline |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 1.7500 | 0.3400 | 0.8049 | 0.5725 | **3.057** | — | No |
| Control 2 (PL015 day1 vs day2) | `stim` | 1.5853 | 0.3554 | 0.6988 | 0.5271 | **3.008** | — | No |
| Control 2 (PL015 day1 vs day2) | `move` | 2.3225 | 0.3616 | 0.7654 | 0.5635 | **4.122** | — | **Yes** |
| Control 2 (PL015 day1 vs day2) | `feedback` | 2.8566 | 0.4266 | 1.0671 | 0.7469 | **3.825** | — | No |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 6.0779 | 0.1974 | 0.8049 | 0.5012 | **12.127** | — | **Yes** |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 4.2407 | 0.4380 | 0.6988 | 0.5684 | **7.461** | — | **Yes** |
| Control 3 (KS096 vs PL015 CA1) | `move` | 4.5961 | 0.4426 | 0.7654 | 0.6040 | **7.610** | — | **Yes** |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 4.0769 | 0.3547 | 1.0671 | 0.7109 | **5.735** | — | **Yes** |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 1.2655 | 0.8049 | 0.6988 | 0.7519 | **1.683** | 1.1200 | No |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 1.2663 | 0.8049 | 0.7654 | 0.7852 | **1.613** | 1.1319 | No |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 1.4490 | 0.8049 | 1.0671 | 0.9360 | **1.548** | 1.3309 | No |
| Control 4 (PL015 across phases) | `stim vs move` | 0.9013 | 0.6988 | 0.7654 | 0.7321 | **1.231** | 0.6515 | No |
| Control 4 (PL015 across phases) | `stim vs feedback` | 1.4653 | 0.6988 | 1.0671 | 0.8830 | **1.659** | 1.3945 | No |
| Control 4 (PL015 across phases) | `move vs feedback` | 1.2103 | 0.7654 | 1.0671 | 0.9163 | **1.321** | 0.9692 | No |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 1.9780 | 0.5252 | 0.8049 | 0.6651 | **2.974** | — | No |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 1.6061 | 0.3635 | 0.6988 | 0.5312 | **3.024** | — | No |
| Control 5 (VISp vs CA1, diff mice) | `move` | 1.5389 | 0.3524 | 0.7654 | 0.5589 | **2.753** | — | No |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 1.3726 | 0.3459 | 1.0671 | 0.7065 | **1.943** | — | No |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 3.3750 | 0.3524 | 0.5396 | 0.4460 | **7.567** | — | **Yes** |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 3.2962 | 0.3459 | 0.6269 | 0.4864 | **6.776** | — | **Yes** |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 3.3358 | 0.5252 | 0.4892 | 0.5072 | **6.577** | — | **Yes** |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 3.2155 | 0.3635 | 0.4967 | 0.4301 | **7.476** | — | **Yes** |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 2.8234 | 0.4779 | 0.4293 | 0.4536 | **6.224** | — | **Yes** |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 1.4738 | 0.6518 | 0.3420 | 0.4969 | **2.966** | — | No |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 1.4773 | 0.6703 | 0.3554 | 0.5129 | **2.880** | — | No |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 2.2246 | 0.6694 | 0.4403 | 0.5548 | **4.010** | — | No |

### 3.1 Step 3 (All Units) — `normalize = True`

| Control | Phase / Pair | Between | Within A | Within B | Pooled Within | Ratio | Same-Seed | Above Noise? |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Control 1 (split 42) | `pre_stim` | 1.3922 | 0.3174 | 0.3660 | 0.3417 | **4.074** | — | baseline |
| Control 1 (split 42) | `stim` | 1.2732 | 0.2942 | 0.2604 | 0.2773 | **4.591** | — | baseline |
| Control 1 (split 42) | `move` | 1.3420 | 0.2905 | 0.2888 | 0.2897 | **4.633** | — | baseline |
| Control 1 (split 42) | `feedback` | 1.3780 | 0.3133 | 0.3842 | 0.3488 | **3.951** | — | baseline |
| Control 1 (split 43) | `pre_stim` | 0.8649 | 0.3771 | 0.4658 | 0.4215 | **2.052** | — | baseline |
| Control 1 (split 43) | `stim` | 0.7597 | 0.3647 | 0.3288 | 0.3467 | **2.191** | — | baseline |
| Control 1 (split 43) | `move` | 0.7780 | 0.4246 | 0.3786 | 0.4016 | **1.937** | — | baseline |
| Control 1 (split 43) | `feedback` | 0.8115 | 0.4894 | 0.4408 | 0.4651 | **1.745** | — | baseline |
| Control 1 (split 44) | `pre_stim` | 1.3851 | 0.3017 | 0.3576 | 0.3296 | **4.202** | — | baseline |
| Control 1 (split 44) | `stim` | 1.2197 | 0.3031 | 0.2707 | 0.2869 | **4.251** | — | baseline |
| Control 1 (split 44) | `move` | 1.2012 | 0.3558 | 0.2956 | 0.3257 | **3.688** | — | baseline |
| Control 1 (split 44) | `feedback` | 1.2791 | 0.4378 | 0.3802 | 0.4090 | **3.127** | — | baseline |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 1.1283 | 0.2171 | 0.6400 | 0.4285 | **2.633** | — | No |
| Control 2 (PL015 day1 vs day2) | `stim` | 0.9513 | 0.2170 | 0.5650 | 0.3910 | **2.433** | — | No |
| Control 2 (PL015 day1 vs day2) | `move` | 1.3507 | 0.2262 | 0.5822 | 0.4042 | **3.342** | — | No |
| Control 2 (PL015 day1 vs day2) | `feedback` | 1.5244 | 0.2616 | 0.5978 | 0.4297 | **3.547** | — | No |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 3.8647 | 0.2001 | 0.6400 | 0.4200 | **9.201** | — | **Yes** |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 2.2763 | 0.3216 | 0.5650 | 0.4433 | **5.135** | — | **Yes** |
| Control 3 (KS096 vs PL015 CA1) | `move` | 2.4287 | 0.3240 | 0.5822 | 0.4531 | **5.360** | — | **Yes** |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 2.1498 | 0.2137 | 0.5978 | 0.4058 | **5.298** | — | **Yes** |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 0.8221 | 0.6400 | 0.5650 | 0.6025 | **1.364** | 0.6236 | No |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 0.8544 | 0.6400 | 0.5822 | 0.6111 | **1.398** | 0.6746 | No |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 0.9395 | 0.6400 | 0.5978 | 0.6189 | **1.518** | 0.8279 | No |
| Control 4 (PL015 across phases) | `stim vs move` | 0.6507 | 0.5650 | 0.5822 | 0.5736 | **1.134** | 0.3979 | No |
| Control 4 (PL015 across phases) | `stim vs feedback` | 0.8773 | 0.5650 | 0.5978 | 0.5814 | **1.509** | 0.7765 | No |
| Control 4 (PL015 across phases) | `move vs feedback` | 0.7155 | 0.5822 | 0.5978 | 0.5900 | **1.213** | 0.5079 | No |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 1.2217 | 0.3807 | 0.6400 | 0.5104 | **2.394** | — | No |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 0.9269 | 0.2294 | 0.5650 | 0.3972 | **2.334** | — | No |
| Control 5 (VISp vs CA1, diff mice) | `move` | 0.8680 | 0.2212 | 0.5822 | 0.4017 | **2.161** | — | No |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 0.8287 | 0.2212 | 0.5978 | 0.4095 | **2.024** | — | No |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 2.3562 | 0.2212 | 0.3120 | 0.2666 | **8.837** | — | **Yes** |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 2.0834 | 0.2212 | 0.4018 | 0.3115 | **6.688** | — | **Yes** |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 2.3825 | 0.3807 | 0.3127 | 0.3467 | **6.871** | — | **Yes** |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 2.2764 | 0.2294 | 0.2918 | 0.2606 | **8.736** | — | **Yes** |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 1.3798 | 0.3239 | 0.2588 | 0.2913 | **4.736** | — | **Yes** |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 0.9328 | 0.4534 | 0.2048 | 0.3291 | **2.835** | — | No |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 0.9002 | 0.4683 | 0.2095 | 0.3389 | **2.656** | — | No |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 1.1801 | 0.5081 | 0.2487 | 0.3784 | **3.119** | — | No |

### 3.2 Step 4 (Matched 34 Units × 217 Trials) — `normalize = False` (Mean Across Draws 0–2)

| Control | Phase / Pair | Draw 0 Ratio | Draw 1 Ratio | Draw 2 Ratio | Mean Between | Mean Within A | Mean Within B | Mean Pooled Within | Mean Ratio | Mean Same-Seed | Mean > Noise (Max Draw / Max Mean)? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Control 1 (split 42) | `pre_stim` | 3.459 | 1.962 | 3.225 | 1.1629 | 0.4589 | 0.3767 | 0.4178 | **2.882** | — | baseline |
| Control 1 (split 42) | `stim` | 2.977 | 1.799 | 2.218 | 0.8877 | 0.4190 | 0.3602 | 0.3896 | **2.331** | — | baseline |
| Control 1 (split 42) | `move` | 2.508 | 1.733 | 2.057 | 0.8705 | 0.4635 | 0.3755 | 0.4195 | **2.099** | — | baseline |
| Control 1 (split 42) | `feedback` | 2.398 | 2.012 | 2.239 | 1.0236 | 0.5164 | 0.4107 | 0.4636 | **2.216** | — | baseline |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 4.513 | 4.310 | 4.918 | 1.8356 | 0.4083 | 0.3948 | 0.4016 | **4.580** | — | Yes / Yes |
| Control 2 (PL015 day1 vs day2) | `stim` | 5.017 | 5.221 | 5.190 | 1.9764 | 0.4214 | 0.3474 | 0.3844 | **5.143** | — | Yes / Yes |
| Control 2 (PL015 day1 vs day2) | `move` | 4.657 | 5.956 | 6.136 | 2.3065 | 0.4309 | 0.4037 | 0.4173 | **5.583** | — | Yes / Yes |
| Control 2 (PL015 day1 vs day2) | `feedback` | 3.849 | 5.956 | 6.026 | 2.4232 | 0.4601 | 0.4791 | 0.4696 | **5.277** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 16.823 | 16.681 | 18.899 | 6.2056 | 0.3163 | 0.3948 | 0.3556 | **17.468** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 10.869 | 12.513 | 12.744 | 4.3992 | 0.3843 | 0.3474 | 0.3659 | **12.042** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `move` | 9.968 | 12.279 | 13.116 | 4.6732 | 0.3945 | 0.4037 | 0.3991 | **11.787** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 8.102 | 10.519 | 10.753 | 4.1286 | 0.3739 | 0.4791 | 0.4265 | **9.791** | — | Yes / Yes |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 2.810 | 3.567 | 3.682 | 1.2303 | 0.3948 | 0.3474 | 0.3711 | **3.353** | 1.2156 | No / Yes |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 2.444 | 2.659 | 2.990 | 1.0675 | 0.3948 | 0.4037 | 0.3993 | **2.698** | 1.0618 | No / No |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 2.658 | 2.303 | 2.596 | 1.1061 | 0.3948 | 0.4791 | 0.4370 | **2.519** | 1.1061 | No / No |
| Control 4 (PL015 across phases) | `stim vs move` | 2.055 | 2.066 | 2.149 | 0.7828 | 0.3474 | 0.4037 | 0.3756 | **2.090** | 0.7333 | No / No |
| Control 4 (PL015 across phases) | `stim vs feedback` | 3.415 | 3.479 | 3.874 | 1.4723 | 0.3474 | 0.4791 | 0.4133 | **3.589** | 1.4540 | Yes / Yes |
| Control 4 (PL015 across phases) | `move vs feedback` | 2.403 | 2.398 | 2.835 | 1.1121 | 0.4037 | 0.4791 | 0.4414 | **2.545** | 1.0565 | No / No |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 5.562 | 6.016 | 5.289 | 2.3668 | 0.4494 | 0.3948 | 0.4221 | **5.622** | — | Yes / Yes |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 5.248 | 5.177 | 6.935 | 2.2774 | 0.4465 | 0.3474 | 0.3969 | **5.787** | — | Yes / Yes |
| Control 5 (VISp vs CA1, diff mice) | `move` | 4.677 | 4.101 | 5.704 | 2.0389 | 0.4452 | 0.4037 | 0.4245 | **4.828** | — | Yes / Yes |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 3.317 | 3.663 | 4.693 | 1.7498 | 0.4315 | 0.4791 | 0.4553 | **3.891** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 6.941 | 7.820 | 10.080 | 3.6376 | 0.4452 | 0.4445 | 0.4449 | **8.280** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 5.659 | 8.972 | 9.024 | 3.6121 | 0.4315 | 0.5062 | 0.4689 | **7.885** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 7.149 | 10.114 | 10.320 | 4.0878 | 0.4494 | 0.4447 | 0.4470 | **9.194** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 7.259 | 8.110 | 11.205 | 3.8277 | 0.4465 | 0.4310 | 0.4387 | **8.858** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 6.891 | 4.582 | 5.163 | 2.3100 | 0.3976 | 0.4252 | 0.4114 | **5.546** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 3.054 | 5.457 | 2.982 | 1.5363 | 0.3962 | 0.4384 | 0.4173 | **3.831** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 3.174 | 5.365 | 3.143 | 1.6086 | 0.3950 | 0.4600 | 0.4275 | **3.894** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 4.191 | 5.487 | 5.078 | 2.3623 | 0.4163 | 0.5530 | 0.4847 | **4.919** | — | Yes / Yes |

### 3.3 Step 4 Per-Draw Detail — `normalize = False`

| Control | Phase / Pair | Draw | Between | Within A | Within B | Pooled Within | Ratio | Same-Seed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Control 1 (split 42) | `pre_stim` | 0 | 1.2707 | 0.3881 | 0.3467 | 0.3674 | 3.459 | — |
| Control 1 (split 42) | `pre_stim` | 1 | 0.9930 | 0.6437 | 0.3685 | 0.5061 | 1.962 | — |
| Control 1 (split 42) | `pre_stim` | 2 | 1.2249 | 0.3449 | 0.4147 | 0.3798 | 3.225 | — |
| Control 1 (split 42) | `stim` | 0 | 1.0445 | 0.3836 | 0.3180 | 0.3508 | 2.977 | — |
| Control 1 (split 42) | `stim` | 1 | 0.8407 | 0.5638 | 0.3708 | 0.4673 | 1.799 | — |
| Control 1 (split 42) | `stim` | 2 | 0.7779 | 0.3096 | 0.3918 | 0.3507 | 2.218 | — |
| Control 1 (split 42) | `move` | 0 | 0.9961 | 0.4493 | 0.3451 | 0.3972 | 2.508 | — |
| Control 1 (split 42) | `move` | 1 | 0.8376 | 0.6084 | 0.3583 | 0.4833 | 1.733 | — |
| Control 1 (split 42) | `move` | 2 | 0.7777 | 0.3329 | 0.4232 | 0.3781 | 2.057 | — |
| Control 1 (split 42) | `feedback` | 0 | 1.1187 | 0.5127 | 0.4204 | 0.4665 | 2.398 | — |
| Control 1 (split 42) | `feedback` | 1 | 1.0340 | 0.6524 | 0.3757 | 0.5140 | 2.012 | — |
| Control 1 (split 42) | `feedback` | 2 | 0.9182 | 0.3842 | 0.4362 | 0.4102 | 2.239 | — |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 0 | 1.9289 | 0.4204 | 0.4345 | 0.4274 | 4.513 | — |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 1 | 1.7372 | 0.4453 | 0.3608 | 0.4030 | 4.310 | — |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 2 | 1.8408 | 0.3593 | 0.3892 | 0.3743 | 4.918 | — |
| Control 2 (PL015 day1 vs day2) | `stim` | 0 | 1.9839 | 0.3816 | 0.4093 | 0.3954 | 5.017 | — |
| Control 2 (PL015 day1 vs day2) | `stim` | 1 | 2.0909 | 0.4584 | 0.3425 | 0.4005 | 5.221 | — |
| Control 2 (PL015 day1 vs day2) | `stim` | 2 | 1.8543 | 0.4241 | 0.2904 | 0.3573 | 5.190 | — |
| Control 2 (PL015 day1 vs day2) | `move` | 0 | 2.1650 | 0.4249 | 0.5049 | 0.4649 | 4.657 | — |
| Control 2 (PL015 day1 vs day2) | `move` | 1 | 2.4718 | 0.4497 | 0.3804 | 0.4150 | 5.956 | — |
| Control 2 (PL015 day1 vs day2) | `move` | 2 | 2.2826 | 0.4181 | 0.3259 | 0.3720 | 6.136 | — |
| Control 2 (PL015 day1 vs day2) | `feedback` | 0 | 2.1032 | 0.4926 | 0.6002 | 0.5464 | 3.849 | — |
| Control 2 (PL015 day1 vs day2) | `feedback` | 1 | 2.6451 | 0.4476 | 0.4405 | 0.4441 | 5.956 | — |
| Control 2 (PL015 day1 vs day2) | `feedback` | 2 | 2.5215 | 0.4402 | 0.3967 | 0.4184 | 6.026 | — |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 0 | 6.0065 | 0.2795 | 0.4345 | 0.3570 | 16.823 | — |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 1 | 6.0219 | 0.3613 | 0.3608 | 0.3610 | 16.681 | — |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 2 | 6.5883 | 0.3080 | 0.3892 | 0.3486 | 18.899 | — |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 0 | 4.0929 | 0.3438 | 0.4093 | 0.3766 | 10.869 | — |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 1 | 4.5312 | 0.3818 | 0.3425 | 0.3621 | 12.513 | — |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 2 | 4.5736 | 0.4274 | 0.2904 | 0.3589 | 12.744 | — |
| Control 3 (KS096 vs PL015 CA1) | `move` | 0 | 4.3113 | 0.3601 | 0.5049 | 0.4325 | 9.968 | — |
| Control 3 (KS096 vs PL015 CA1) | `move` | 1 | 4.7414 | 0.3919 | 0.3804 | 0.3861 | 12.279 | — |
| Control 3 (KS096 vs PL015 CA1) | `move` | 2 | 4.9668 | 0.4314 | 0.3259 | 0.3787 | 13.116 | — |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 0 | 3.9048 | 0.3637 | 0.6002 | 0.4819 | 8.102 | — |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 1 | 4.2858 | 0.3744 | 0.4405 | 0.4074 | 10.519 | — |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 2 | 4.1950 | 0.3835 | 0.3967 | 0.3901 | 10.753 | — |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 0 | 1.1853 | 0.4345 | 0.4093 | 0.4219 | 2.810 | 1.1582 |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 1 | 1.2542 | 0.3608 | 0.3425 | 0.3516 | 3.567 | 1.2413 |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 2 | 1.2513 | 0.3892 | 0.2904 | 0.3398 | 3.682 | 1.2474 |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 0 | 1.1480 | 0.4345 | 0.5049 | 0.4697 | 2.444 | 1.1328 |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 1 | 0.9852 | 0.3608 | 0.3804 | 0.3706 | 2.659 | 0.9803 |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 2 | 1.0692 | 0.3892 | 0.3259 | 0.3576 | 2.990 | 1.0722 |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 0 | 1.3754 | 0.4345 | 0.6002 | 0.5174 | 2.658 | 1.3663 |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 1 | 0.9228 | 0.3608 | 0.4405 | 0.4006 | 2.303 | 0.9319 |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 2 | 1.0202 | 0.3892 | 0.3967 | 0.3929 | 2.596 | 1.0203 |
| Control 4 (PL015 across phases) | `stim vs move` | 0 | 0.9391 | 0.4093 | 0.5049 | 0.4571 | 2.055 | 0.8672 |
| Control 4 (PL015 across phases) | `stim vs move` | 1 | 0.7468 | 0.3425 | 0.3804 | 0.3614 | 2.066 | 0.7023 |
| Control 4 (PL015 across phases) | `stim vs move` | 2 | 0.6624 | 0.2904 | 0.3259 | 0.3082 | 2.149 | 0.6305 |
| Control 4 (PL015 across phases) | `stim vs feedback` | 0 | 1.7239 | 0.4093 | 0.6002 | 0.5048 | 3.415 | 1.6866 |
| Control 4 (PL015 across phases) | `stim vs feedback` | 1 | 1.3621 | 0.3425 | 0.4405 | 0.3915 | 3.479 | 1.3484 |
| Control 4 (PL015 across phases) | `stim vs feedback` | 2 | 1.3308 | 0.2904 | 0.3967 | 0.3436 | 3.874 | 1.3270 |
| Control 4 (PL015 across phases) | `move vs feedback` | 0 | 1.3277 | 0.5049 | 0.6002 | 0.5526 | 2.403 | 1.2310 |
| Control 4 (PL015 across phases) | `move vs feedback` | 1 | 0.9844 | 0.3804 | 0.4405 | 0.4104 | 2.398 | 0.9386 |
| Control 4 (PL015 across phases) | `move vs feedback` | 2 | 1.0243 | 0.3259 | 0.3967 | 0.3613 | 2.835 | 1.0000 |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 0 | 2.4469 | 0.4453 | 0.4345 | 0.4399 | 5.562 | — |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 1 | 2.3369 | 0.4161 | 0.3608 | 0.3885 | 6.016 | — |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 2 | 2.3164 | 0.4868 | 0.3892 | 0.4380 | 5.289 | — |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 0 | 2.2796 | 0.4594 | 0.4093 | 0.4343 | 5.248 | — |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 1 | 2.0421 | 0.4465 | 0.3425 | 0.3945 | 5.177 | — |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 2 | 2.5105 | 0.4336 | 0.2904 | 0.3620 | 6.935 | — |
| Control 5 (VISp vs CA1, diff mice) | `move` | 0 | 2.2884 | 0.4736 | 0.5049 | 0.4893 | 4.677 | — |
| Control 5 (VISp vs CA1, diff mice) | `move` | 1 | 1.6501 | 0.4243 | 0.3804 | 0.4024 | 4.101 | — |
| Control 5 (VISp vs CA1, diff mice) | `move` | 2 | 2.1782 | 0.4378 | 0.3259 | 0.3819 | 5.704 | — |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 0 | 1.8226 | 0.4987 | 0.6002 | 0.5494 | 3.317 | — |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 1 | 1.4419 | 0.3468 | 0.4405 | 0.3937 | 3.663 | — |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 2 | 1.9849 | 0.4491 | 0.3967 | 0.4229 | 4.693 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 0 | 3.3626 | 0.4736 | 0.4953 | 0.4845 | 6.941 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 1 | 3.5284 | 0.4243 | 0.4781 | 0.4512 | 7.820 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 2 | 4.0218 | 0.4378 | 0.3602 | 0.3990 | 10.080 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 0 | 3.0850 | 0.4987 | 0.5916 | 0.5451 | 5.659 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 1 | 3.8791 | 0.3468 | 0.5179 | 0.4323 | 8.972 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 2 | 3.8722 | 0.4491 | 0.4091 | 0.4291 | 9.024 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 0 | 3.3406 | 0.4453 | 0.4892 | 0.4673 | 7.149 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 1 | 4.6630 | 0.4161 | 0.5060 | 0.4611 | 10.114 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 2 | 4.2599 | 0.4868 | 0.3388 | 0.4128 | 10.320 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 0 | 3.3505 | 0.4594 | 0.4637 | 0.4616 | 7.259 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 1 | 3.7828 | 0.4465 | 0.4864 | 0.4665 | 8.110 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 2 | 4.3496 | 0.4336 | 0.3428 | 0.3882 | 11.205 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 0 | 3.1069 | 0.4507 | 0.4510 | 0.4509 | 6.891 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 1 | 1.7477 | 0.3703 | 0.3924 | 0.3814 | 4.582 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 2 | 2.0753 | 0.3716 | 0.4323 | 0.4020 | 5.163 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 0 | 1.5607 | 0.5616 | 0.4604 | 0.5110 | 3.054 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 1 | 1.8503 | 0.2777 | 0.4004 | 0.3391 | 5.457 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 2 | 1.1978 | 0.3492 | 0.4542 | 0.4017 | 2.982 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 0 | 1.6364 | 0.5524 | 0.4787 | 0.5155 | 3.174 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 1 | 1.8811 | 0.2780 | 0.4233 | 0.3506 | 5.365 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 2 | 1.3084 | 0.3545 | 0.4780 | 0.4163 | 3.143 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 0 | 2.1802 | 0.5021 | 0.5382 | 0.5202 | 4.191 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 1 | 2.2069 | 0.2999 | 0.5045 | 0.4022 | 5.487 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 2 | 2.6997 | 0.4469 | 0.6164 | 0.5316 | 5.078 | — |

### 3.2 Step 4 (Matched 34 Units × 217 Trials) — `normalize = True` (Mean Across Draws 0–2)

| Control | Phase / Pair | Draw 0 Ratio | Draw 1 Ratio | Draw 2 Ratio | Mean Between | Mean Within A | Mean Within B | Mean Pooled Within | Mean Ratio | Mean Same-Seed | Mean > Noise (Max Draw / Max Mean)? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Control 1 (split 42) | `pre_stim` | 3.776 | 1.849 | 2.992 | 0.7929 | 0.3540 | 0.2372 | 0.2956 | **2.872** | — | baseline |
| Control 1 (split 42) | `stim` | 2.907 | 1.751 | 2.141 | 0.5813 | 0.3017 | 0.2337 | 0.2677 | **2.266** | — | baseline |
| Control 1 (split 42) | `move` | 2.562 | 1.782 | 2.013 | 0.5682 | 0.3121 | 0.2370 | 0.2745 | **2.119** | — | baseline |
| Control 1 (split 42) | `feedback` | 2.930 | 2.206 | 2.176 | 0.6635 | 0.2954 | 0.2551 | 0.2752 | **2.438** | — | baseline |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 4.141 | 3.983 | 4.908 | 1.1572 | 0.2624 | 0.2739 | 0.2681 | **4.344** | — | Yes / Yes |
| Control 2 (PL015 day1 vs day2) | `stim` | 4.686 | 4.983 | 5.663 | 1.2225 | 0.2574 | 0.2228 | 0.2401 | **5.111** | — | Yes / Yes |
| Control 2 (PL015 day1 vs day2) | `move` | 4.606 | 5.373 | 5.967 | 1.3757 | 0.2723 | 0.2481 | 0.2602 | **5.316** | — | Yes / Yes |
| Control 2 (PL015 day1 vs day2) | `feedback` | 4.180 | 5.250 | 5.287 | 1.4116 | 0.3003 | 0.2787 | 0.2895 | **4.905** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 14.325 | 11.325 | 12.007 | 3.6589 | 0.3086 | 0.2739 | 0.2913 | **12.552** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 9.710 | 8.093 | 9.415 | 2.2415 | 0.2720 | 0.2228 | 0.2474 | **9.073** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `move` | 9.581 | 7.901 | 9.089 | 2.3727 | 0.2871 | 0.2481 | 0.2676 | **8.857** | — | Yes / Yes |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 9.522 | 8.357 | 7.938 | 2.2457 | 0.2416 | 0.2787 | 0.2601 | **8.606** | — | Yes / Yes |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 2.661 | 2.692 | 3.488 | 0.7223 | 0.2739 | 0.2228 | 0.2483 | **2.947** | 0.7081 | No / Yes |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 2.649 | 2.191 | 2.946 | 0.6740 | 0.2739 | 0.2481 | 0.2610 | **2.595** | 0.6659 | No / No |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 2.378 | 2.233 | 2.401 | 0.6462 | 0.2739 | 0.2787 | 0.2763 | **2.337** | 0.6393 | No / No |
| Control 4 (PL015 across phases) | `stim vs move` | 1.910 | 1.880 | 2.013 | 0.4540 | 0.2228 | 0.2481 | 0.2355 | **1.934** | 0.4183 | No / No |
| Control 4 (PL015 across phases) | `stim vs feedback` | 2.913 | 2.634 | 2.975 | 0.7122 | 0.2228 | 0.2787 | 0.2507 | **2.841** | 0.7004 | No / No |
| Control 4 (PL015 across phases) | `move vs feedback` | 2.182 | 1.708 | 2.151 | 0.5328 | 0.2481 | 0.2787 | 0.2634 | **2.014** | 0.4982 | No / No |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 7.165 | 5.261 | 5.279 | 1.8169 | 0.3401 | 0.2739 | 0.3070 | **5.902** | — | Yes / Yes |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 6.983 | 5.692 | 6.972 | 1.7982 | 0.3252 | 0.2228 | 0.2740 | **6.549** | — | Yes / Yes |
| Control 5 (VISp vs CA1, diff mice) | `move` | 7.000 | 4.932 | 5.609 | 1.7084 | 0.3260 | 0.2481 | 0.2871 | **5.847** | — | Yes / Yes |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 5.052 | 3.371 | 4.405 | 1.3314 | 0.3281 | 0.2787 | 0.3034 | **4.276** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 9.711 | 11.779 | 12.080 | 3.2326 | 0.3260 | 0.2573 | 0.2917 | **11.190** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 7.344 | 9.215 | 10.060 | 2.8018 | 0.3281 | 0.3137 | 0.3209 | **8.873** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 11.328 | 10.458 | 11.537 | 3.4356 | 0.3401 | 0.2787 | 0.3094 | **11.108** | — | Yes / Yes |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 9.860 | 11.735 | 13.496 | 3.3153 | 0.3252 | 0.2473 | 0.2862 | **11.697** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 5.038 | 4.882 | 3.429 | 1.2795 | 0.2738 | 0.3040 | 0.2889 | **4.449** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 3.017 | 6.880 | 3.586 | 1.1672 | 0.2746 | 0.2887 | 0.2816 | **4.494** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 3.114 | 6.976 | 3.756 | 1.2161 | 0.2661 | 0.3027 | 0.2844 | **4.615** | — | Yes / Yes |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 3.740 | 7.832 | 3.708 | 1.4749 | 0.2552 | 0.3708 | 0.3130 | **5.093** | — | Yes / Yes |

### 3.3 Step 4 Per-Draw Detail — `normalize = True`

| Control | Phase / Pair | Draw | Between | Within A | Within B | Pooled Within | Ratio | Same-Seed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Control 1 (split 42) | `pre_stim` | 0 | 0.8663 | 0.2489 | 0.2099 | 0.2294 | 3.776 | — |
| Control 1 (split 42) | `pre_stim` | 1 | 0.7356 | 0.5635 | 0.2321 | 0.3978 | 1.849 | — |
| Control 1 (split 42) | `pre_stim` | 2 | 0.7768 | 0.2496 | 0.2697 | 0.2597 | 2.992 | — |
| Control 1 (split 42) | `stim` | 0 | 0.6172 | 0.2309 | 0.1938 | 0.2123 | 2.907 | — |
| Control 1 (split 42) | `stim` | 1 | 0.6207 | 0.4663 | 0.2427 | 0.3545 | 1.751 | — |
| Control 1 (split 42) | `stim` | 2 | 0.5059 | 0.2079 | 0.2646 | 0.2363 | 2.141 | — |
| Control 1 (split 42) | `move` | 0 | 0.5883 | 0.2655 | 0.1937 | 0.2296 | 2.562 | — |
| Control 1 (split 42) | `move` | 1 | 0.6126 | 0.4523 | 0.2352 | 0.3437 | 1.782 | — |
| Control 1 (split 42) | `move` | 2 | 0.5038 | 0.2184 | 0.2822 | 0.2503 | 2.013 | — |
| Control 1 (split 42) | `feedback` | 0 | 0.7149 | 0.2524 | 0.2355 | 0.2439 | 2.930 | — |
| Control 1 (split 42) | `feedback` | 1 | 0.7097 | 0.3940 | 0.2494 | 0.3217 | 2.206 | — |
| Control 1 (split 42) | `feedback` | 2 | 0.5660 | 0.2396 | 0.2805 | 0.2601 | 2.176 | — |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 0 | 1.1723 | 0.2620 | 0.3042 | 0.2831 | 4.141 | — |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 1 | 1.1166 | 0.2856 | 0.2750 | 0.2803 | 3.983 | — |
| Control 2 (PL015 day1 vs day2) | `pre_stim` | 2 | 1.1828 | 0.2395 | 0.2425 | 0.2410 | 4.908 | — |
| Control 2 (PL015 day1 vs day2) | `stim` | 0 | 1.1277 | 0.2316 | 0.2498 | 0.2407 | 4.686 | — |
| Control 2 (PL015 day1 vs day2) | `stim` | 1 | 1.2891 | 0.2829 | 0.2345 | 0.2587 | 4.983 | — |
| Control 2 (PL015 day1 vs day2) | `stim` | 2 | 1.2505 | 0.2576 | 0.1841 | 0.2208 | 5.663 | — |
| Control 2 (PL015 day1 vs day2) | `move` | 0 | 1.2587 | 0.2567 | 0.2898 | 0.2733 | 4.606 | — |
| Control 2 (PL015 day1 vs day2) | `move` | 1 | 1.4410 | 0.2903 | 0.2460 | 0.2682 | 5.373 | — |
| Control 2 (PL015 day1 vs day2) | `move` | 2 | 1.4274 | 0.2699 | 0.2085 | 0.2392 | 5.967 | — |
| Control 2 (PL015 day1 vs day2) | `feedback` | 0 | 1.3090 | 0.3014 | 0.3249 | 0.3132 | 4.180 | — |
| Control 2 (PL015 day1 vs day2) | `feedback` | 1 | 1.4367 | 0.2928 | 0.2546 | 0.2737 | 5.250 | — |
| Control 2 (PL015 day1 vs day2) | `feedback` | 2 | 1.4892 | 0.3068 | 0.2566 | 0.2817 | 5.287 | — |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 0 | 4.1952 | 0.2815 | 0.3042 | 0.2929 | 14.325 | — |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 1 | 3.2205 | 0.2938 | 0.2750 | 0.2844 | 11.325 | — |
| Control 3 (KS096 vs PL015 CA1) | `pre_stim` | 2 | 3.5609 | 0.3506 | 0.2425 | 0.2966 | 12.007 | — |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 0 | 2.4367 | 0.2521 | 0.2498 | 0.2509 | 9.710 | — |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 1 | 2.0607 | 0.2748 | 0.2345 | 0.2546 | 8.093 | — |
| Control 3 (KS096 vs PL015 CA1) | `stim` | 2 | 2.2272 | 0.2890 | 0.1841 | 0.2366 | 9.415 | — |
| Control 3 (KS096 vs PL015 CA1) | `move` | 0 | 2.6725 | 0.2680 | 0.2898 | 0.2789 | 9.581 | — |
| Control 3 (KS096 vs PL015 CA1) | `move` | 1 | 2.1026 | 0.2862 | 0.2460 | 0.2661 | 7.901 | — |
| Control 3 (KS096 vs PL015 CA1) | `move` | 2 | 2.3429 | 0.3070 | 0.2085 | 0.2578 | 9.089 | — |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 0 | 2.6520 | 0.2321 | 0.3249 | 0.2785 | 9.522 | — |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 1 | 2.0231 | 0.2296 | 0.2546 | 0.2421 | 8.357 | — |
| Control 3 (KS096 vs PL015 CA1) | `feedback` | 2 | 2.0619 | 0.2630 | 0.2566 | 0.2598 | 7.938 | — |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 0 | 0.7372 | 0.3042 | 0.2498 | 0.2770 | 2.661 | 0.7221 |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 1 | 0.6858 | 0.2750 | 0.2345 | 0.2547 | 2.692 | 0.6620 |
| Control 4 (PL015 across phases) | `pre_stim vs stim` | 2 | 0.7438 | 0.2425 | 0.1841 | 0.2133 | 3.488 | 0.7402 |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 0 | 0.7868 | 0.3042 | 0.2898 | 0.2970 | 2.649 | 0.7762 |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 1 | 0.5708 | 0.2750 | 0.2460 | 0.2605 | 2.191 | 0.5562 |
| Control 4 (PL015 across phases) | `pre_stim vs move` | 2 | 0.6643 | 0.2425 | 0.2085 | 0.2255 | 2.946 | 0.6653 |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 0 | 0.7480 | 0.3042 | 0.3249 | 0.3146 | 2.378 | 0.7377 |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 1 | 0.5913 | 0.2750 | 0.2546 | 0.2648 | 2.233 | 0.5832 |
| Control 4 (PL015 across phases) | `pre_stim vs feedback` | 2 | 0.5992 | 0.2425 | 0.2566 | 0.2495 | 2.401 | 0.5970 |
| Control 4 (PL015 across phases) | `stim vs move` | 0 | 0.5153 | 0.2498 | 0.2898 | 0.2698 | 1.910 | 0.4659 |
| Control 4 (PL015 across phases) | `stim vs move` | 1 | 0.4516 | 0.2345 | 0.2460 | 0.2403 | 1.880 | 0.4166 |
| Control 4 (PL015 across phases) | `stim vs move` | 2 | 0.3952 | 0.1841 | 0.2085 | 0.1963 | 2.013 | 0.3725 |
| Control 4 (PL015 across phases) | `stim vs feedback` | 0 | 0.8371 | 0.2498 | 0.3249 | 0.2874 | 2.913 | 0.8221 |
| Control 4 (PL015 across phases) | `stim vs feedback` | 1 | 0.6441 | 0.2345 | 0.2546 | 0.2445 | 2.634 | 0.6297 |
| Control 4 (PL015 across phases) | `stim vs feedback` | 2 | 0.6555 | 0.1841 | 0.2566 | 0.2203 | 2.975 | 0.6493 |
| Control 4 (PL015 across phases) | `move vs feedback` | 0 | 0.6707 | 0.2898 | 0.3249 | 0.3074 | 2.182 | 0.6351 |
| Control 4 (PL015 across phases) | `move vs feedback` | 1 | 0.4275 | 0.2460 | 0.2546 | 0.2503 | 1.708 | 0.3840 |
| Control 4 (PL015 across phases) | `move vs feedback` | 2 | 0.5002 | 0.2085 | 0.2566 | 0.2326 | 2.151 | 0.4755 |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 0 | 2.2569 | 0.3258 | 0.3042 | 0.3150 | 7.165 | — |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 1 | 1.4993 | 0.2950 | 0.2750 | 0.2850 | 5.261 | — |
| Control 5 (VISp vs CA1, diff mice) | `pre_stim` | 2 | 1.6945 | 0.3995 | 0.2425 | 0.3210 | 5.279 | — |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 0 | 2.1401 | 0.3631 | 0.2498 | 0.3064 | 6.983 | — |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 1 | 1.5100 | 0.2962 | 0.2345 | 0.2653 | 5.692 | — |
| Control 5 (VISp vs CA1, diff mice) | `stim` | 2 | 1.7444 | 0.3163 | 0.1841 | 0.2502 | 6.972 | — |
| Control 5 (VISp vs CA1, diff mice) | `move` | 0 | 2.3588 | 0.3841 | 0.2898 | 0.3370 | 7.000 | — |
| Control 5 (VISp vs CA1, diff mice) | `move` | 1 | 1.2691 | 0.2686 | 0.2460 | 0.2573 | 4.932 | — |
| Control 5 (VISp vs CA1, diff mice) | `move` | 2 | 1.4974 | 0.3253 | 0.2085 | 0.2669 | 5.609 | — |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 0 | 1.8184 | 0.3949 | 0.3249 | 0.3599 | 5.052 | — |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 1 | 0.8098 | 0.2258 | 0.2546 | 0.2402 | 3.371 | — |
| Control 5 (VISp vs CA1, diff mice) | `feedback` | 2 | 1.3660 | 0.3636 | 0.2566 | 0.3101 | 4.405 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 0 | 3.2396 | 0.3841 | 0.2831 | 0.3336 | 9.711 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 1 | 3.1973 | 0.2686 | 0.2743 | 0.2714 | 11.779 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `move` | 2 | 3.2608 | 0.3253 | 0.2145 | 0.2699 | 12.080 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 0 | 2.8291 | 0.3949 | 0.3756 | 0.3852 | 7.344 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 1 | 2.5443 | 0.2258 | 0.3264 | 0.2761 | 9.215 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `feedback` | 2 | 3.0321 | 0.3636 | 0.2392 | 0.3014 | 10.060 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 0 | 3.6194 | 0.3258 | 0.3132 | 0.3195 | 11.328 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 1 | 3.2387 | 0.2950 | 0.3244 | 0.3097 | 10.458 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `pre_stim` | 2 | 3.4487 | 0.3995 | 0.1984 | 0.2989 | 11.537 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 0 | 3.0873 | 0.3631 | 0.2631 | 0.3131 | 9.860 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 1 | 3.3656 | 0.2962 | 0.2774 | 0.2868 | 11.735 | — |
| Control 6a (CSH_ZAD_022 VISp vs MV) | `stim` | 2 | 3.4929 | 0.3163 | 0.2013 | 0.2588 | 13.496 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 0 | 1.6194 | 0.3541 | 0.2888 | 0.3215 | 5.038 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 1 | 1.1729 | 0.2068 | 0.2737 | 0.2403 | 4.882 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `pre_stim` | 2 | 1.0461 | 0.2606 | 0.3495 | 0.3051 | 3.429 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 0 | 1.1220 | 0.4392 | 0.3045 | 0.3719 | 3.017 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 1 | 1.4270 | 0.1580 | 0.2568 | 0.2074 | 6.880 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `stim` | 2 | 0.9526 | 0.2266 | 0.3047 | 0.2657 | 3.586 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 0 | 1.1445 | 0.4189 | 0.3162 | 0.3675 | 3.114 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 1 | 1.4729 | 0.1561 | 0.2662 | 0.2111 | 6.976 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `move` | 2 | 1.0308 | 0.2232 | 0.3256 | 0.2744 | 3.756 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 0 | 1.2657 | 0.3172 | 0.3597 | 0.3384 | 3.740 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 1 | 1.7695 | 0.1597 | 0.2921 | 0.2259 | 7.832 | — |
| Control 6b (CSH_ZAD_029 CA1 vs DG) | `feedback` | 2 | 1.3893 | 0.2888 | 0.4606 | 0.3747 | 3.708 | — |

### 3.4 Control 6a (`CSH_ZAD_022` VISp vs MV) Predicted vs Observed Phase Order

Predicted order from lowest to highest ratio: `move` < `feedback` < `pre_stim` ≈ `stim`.

| Phase (Predicted Order) | Step 3 Raw (Betw / With / Ratio) | Step 3 Norm (Betw / With / Ratio) | Step 4 Mean Raw (Betw / With / Ratio) | Step 4 Mean Norm (Betw / With / Ratio) |
|---|---|---|---|---|
| `move` | 3.3750 / 0.4460 / **7.567** | 2.3562 / 0.2666 / **8.837** | 3.6376 / 0.4449 / **8.280** | 3.2326 / 0.2917 / **11.190** |
| `feedback` | 3.2962 / 0.4864 / **6.776** | 2.0834 / 0.3115 / **6.688** | 3.6121 / 0.4689 / **7.885** | 2.8018 / 0.3209 / **8.873** |
| `pre_stim` | 3.3358 / 0.5072 / **6.577** | 2.3825 / 0.3467 / **6.871** | 4.0878 / 0.4470 / **9.194** | 3.4356 / 0.3094 / **11.108** |
| `stim` | 3.2155 / 0.4301 / **7.476** | 2.2764 / 0.2606 / **8.736** | 3.8277 / 0.4387 / **8.858** | 3.3153 / 0.2862 / **11.697** |

- **Step 3 (`normalize = False`):** `pre_stim` (6.577) < `feedback` (6.776) < `stim` (7.476) < `move` (7.567) — matches predicted order: **No**
- **Step 3 (`normalize = True`):** `feedback` (6.688) < `pre_stim` (6.871) < `stim` (8.736) < `move` (8.837) — matches predicted order: **No**
- **Step 4 Mean (`normalize = False`):** `feedback` (7.885) < `move` (8.280) < `stim` (8.858) < `pre_stim` (9.194) — matches predicted order: **No**
- **Step 4 Mean (`normalize = True`):** `feedback` (8.873) < `pre_stim` (11.108) < `move` (11.190) < `stim` (11.697) — matches predicted order: **No**
- **`CSH_ZAD_022` `stim`/`move` overlap:** 90.7% of kept trials share bins (mean bin overlap 70.5% of the 15-bin phase).

## 4. Noise Level from Control 1 and Above-Noise Rows

| Setting | Noise Ceiling (Max Control 1 Ratio) | Where Achieved |
|---|---:|---|
| Step 3 — `normalize = False` (splits 42, 43, 44) | **4.091** | Split 42 `feedback` |
| Step 3 — `normalize = True` (splits 42, 43, 44) | **4.633** | Split 42 `move` |
| Step 4 — `normalize = False` (max individual draw, Split 42) | **3.459** | Draw 0 Split 42 `pre_stim` |
| Step 4 — `normalize = False` (max 3-draw mean, Split 42) | **2.882** | Split 42 `pre_stim` (3-draw mean) |
| Step 4 — `normalize = True` (max individual draw, Split 42) | **3.776** | Draw 0 Split 42 `pre_stim` |
| Step 4 — `normalize = True` (max 3-draw mean, Split 42) | **2.872** | Split 42 `pre_stim` (3-draw mean) |

- **Step 3 (`normalize = False`, > 4.091):** 10 of 26 non-Control-1 rows — Control 2 (PL015 day1 vs day2) `move` (4.122); Control 3 (KS096 vs PL015 CA1) `pre_stim` (12.127); Control 3 (KS096 vs PL015 CA1) `stim` (7.461); Control 3 (KS096 vs PL015 CA1) `move` (7.610); Control 3 (KS096 vs PL015 CA1) `feedback` (5.735); Control 6a (CSH_ZAD_022 VISp vs MV) `move` (7.567); Control 6a (CSH_ZAD_022 VISp vs MV) `feedback` (6.776); Control 6a (CSH_ZAD_022 VISp vs MV) `pre_stim` (6.577); Control 6a (CSH_ZAD_022 VISp vs MV) `stim` (7.476); Control 6b (CSH_ZAD_029 CA1 vs DG) `pre_stim` (6.224)
- **Step 3 (`normalize = True`, > 4.633):** 9 of 26 non-Control-1 rows — Control 3 (KS096 vs PL015 CA1) `pre_stim` (9.201); Control 3 (KS096 vs PL015 CA1) `stim` (5.135); Control 3 (KS096 vs PL015 CA1) `move` (5.360); Control 3 (KS096 vs PL015 CA1) `feedback` (5.298); Control 6a (CSH_ZAD_022 VISp vs MV) `move` (8.837); Control 6a (CSH_ZAD_022 VISp vs MV) `feedback` (6.688); Control 6a (CSH_ZAD_022 VISp vs MV) `pre_stim` (6.871); Control 6a (CSH_ZAD_022 VISp vs MV) `stim` (8.736); Control 6b (CSH_ZAD_029 CA1 vs DG) `pre_stim` (4.736)
- **Step 4 Mean (`normalize = False`, > max individual draw 3.459):** 21 of 26 rows — Control 2 (PL015 day1 vs day2) `pre_stim` (4.580); Control 2 (PL015 day1 vs day2) `stim` (5.143); Control 2 (PL015 day1 vs day2) `move` (5.583); Control 2 (PL015 day1 vs day2) `feedback` (5.277); Control 3 (KS096 vs PL015 CA1) `pre_stim` (17.468); Control 3 (KS096 vs PL015 CA1) `stim` (12.042); Control 3 (KS096 vs PL015 CA1) `move` (11.787); Control 3 (KS096 vs PL015 CA1) `feedback` (9.791); Control 4 (PL015 across phases) `stim vs feedback` (3.589); Control 5 (VISp vs CA1, diff mice) `pre_stim` (5.622); Control 5 (VISp vs CA1, diff mice) `stim` (5.787); Control 5 (VISp vs CA1, diff mice) `move` (4.828); Control 5 (VISp vs CA1, diff mice) `feedback` (3.891); Control 6a (CSH_ZAD_022 VISp vs MV) `move` (8.280); Control 6a (CSH_ZAD_022 VISp vs MV) `feedback` (7.885); Control 6a (CSH_ZAD_022 VISp vs MV) `pre_stim` (9.194); Control 6a (CSH_ZAD_022 VISp vs MV) `stim` (8.858); Control 6b (CSH_ZAD_029 CA1 vs DG) `pre_stim` (5.546); Control 6b (CSH_ZAD_029 CA1 vs DG) `stim` (3.831); Control 6b (CSH_ZAD_029 CA1 vs DG) `move` (3.894); Control 6b (CSH_ZAD_029 CA1 vs DG) `feedback` (4.919)
- **Step 4 Mean (`normalize = False`, > max 3-draw mean 2.882):** 22 of 26 rows — Control 2 (PL015 day1 vs day2) `pre_stim` (4.580); Control 2 (PL015 day1 vs day2) `stim` (5.143); Control 2 (PL015 day1 vs day2) `move` (5.583); Control 2 (PL015 day1 vs day2) `feedback` (5.277); Control 3 (KS096 vs PL015 CA1) `pre_stim` (17.468); Control 3 (KS096 vs PL015 CA1) `stim` (12.042); Control 3 (KS096 vs PL015 CA1) `move` (11.787); Control 3 (KS096 vs PL015 CA1) `feedback` (9.791); Control 4 (PL015 across phases) `pre_stim vs stim` (3.353); Control 4 (PL015 across phases) `stim vs feedback` (3.589); Control 5 (VISp vs CA1, diff mice) `pre_stim` (5.622); Control 5 (VISp vs CA1, diff mice) `stim` (5.787); Control 5 (VISp vs CA1, diff mice) `move` (4.828); Control 5 (VISp vs CA1, diff mice) `feedback` (3.891); Control 6a (CSH_ZAD_022 VISp vs MV) `move` (8.280); Control 6a (CSH_ZAD_022 VISp vs MV) `feedback` (7.885); Control 6a (CSH_ZAD_022 VISp vs MV) `pre_stim` (9.194); Control 6a (CSH_ZAD_022 VISp vs MV) `stim` (8.858); Control 6b (CSH_ZAD_029 CA1 vs DG) `pre_stim` (5.546); Control 6b (CSH_ZAD_029 CA1 vs DG) `stim` (3.831); Control 6b (CSH_ZAD_029 CA1 vs DG) `move` (3.894); Control 6b (CSH_ZAD_029 CA1 vs DG) `feedback` (4.919)
- **Step 4 Mean (`normalize = True`, > max individual draw 3.776):** 20 of 26 rows — Control 2 (PL015 day1 vs day2) `pre_stim` (4.344); Control 2 (PL015 day1 vs day2) `stim` (5.111); Control 2 (PL015 day1 vs day2) `move` (5.316); Control 2 (PL015 day1 vs day2) `feedback` (4.905); Control 3 (KS096 vs PL015 CA1) `pre_stim` (12.552); Control 3 (KS096 vs PL015 CA1) `stim` (9.073); Control 3 (KS096 vs PL015 CA1) `move` (8.857); Control 3 (KS096 vs PL015 CA1) `feedback` (8.606); Control 5 (VISp vs CA1, diff mice) `pre_stim` (5.902); Control 5 (VISp vs CA1, diff mice) `stim` (6.549); Control 5 (VISp vs CA1, diff mice) `move` (5.847); Control 5 (VISp vs CA1, diff mice) `feedback` (4.276); Control 6a (CSH_ZAD_022 VISp vs MV) `move` (11.190); Control 6a (CSH_ZAD_022 VISp vs MV) `feedback` (8.873); Control 6a (CSH_ZAD_022 VISp vs MV) `pre_stim` (11.108); Control 6a (CSH_ZAD_022 VISp vs MV) `stim` (11.697); Control 6b (CSH_ZAD_029 CA1 vs DG) `pre_stim` (4.449); Control 6b (CSH_ZAD_029 CA1 vs DG) `stim` (4.494); Control 6b (CSH_ZAD_029 CA1 vs DG) `move` (4.615); Control 6b (CSH_ZAD_029 CA1 vs DG) `feedback` (5.093)
- **Step 4 Mean (`normalize = True`, > max 3-draw mean 2.872):** 21 of 26 rows — Control 2 (PL015 day1 vs day2) `pre_stim` (4.344); Control 2 (PL015 day1 vs day2) `stim` (5.111); Control 2 (PL015 day1 vs day2) `move` (5.316); Control 2 (PL015 day1 vs day2) `feedback` (4.905); Control 3 (KS096 vs PL015 CA1) `pre_stim` (12.552); Control 3 (KS096 vs PL015 CA1) `stim` (9.073); Control 3 (KS096 vs PL015 CA1) `move` (8.857); Control 3 (KS096 vs PL015 CA1) `feedback` (8.606); Control 4 (PL015 across phases) `pre_stim vs stim` (2.947); Control 5 (VISp vs CA1, diff mice) `pre_stim` (5.902); Control 5 (VISp vs CA1, diff mice) `stim` (6.549); Control 5 (VISp vs CA1, diff mice) `move` (5.847); Control 5 (VISp vs CA1, diff mice) `feedback` (4.276); Control 6a (CSH_ZAD_022 VISp vs MV) `move` (11.190); Control 6a (CSH_ZAD_022 VISp vs MV) `feedback` (8.873); Control 6a (CSH_ZAD_022 VISp vs MV) `pre_stim` (11.108); Control 6a (CSH_ZAD_022 VISp vs MV) `stim` (11.697); Control 6b (CSH_ZAD_029 CA1 vs DG) `pre_stim` (4.449); Control 6b (CSH_ZAD_029 CA1 vs DG) `stim` (4.494); Control 6b (CSH_ZAD_029 CA1 vs DG) `move` (4.615); Control 6b (CSH_ZAD_029 CA1 vs DG) `feedback` (5.093)

## 5. Old (v1) vs New (v2) Ratios Side by Side (Controls 1–5)

Old v1 analyses ran with `normalize = False` only, separate per-phase models, no reaction-time filter, and `time_offsets = 5` / `offset5-model` (saved in model configs; the old prose report erroneously wrote `time_offsets = 3`). Between v1 and v2, the **trial filter**, **training window & post-training phase cutting**, and **model/offset setup** changed together (plus unit/trial matching in Step 4); **do not credit any shift in ratio to a single change alone.**

| Control | Phase / Pair | v1 Ratio (`normalize=False`) | v2 Step 3 Ratio (`normalize=False`) | v2 Step 4 Mean Ratio (`normalize=False`) | v2 Step 3 Ratio (`normalize=True`) | v2 Step 4 Mean Ratio (`normalize=True`) |
|---|---|---:|---:|---:|---:|---:|
| Control 1 (Split 42) | `pre_stim` | 1.029 | 3.209 | 2.882 | 4.074 | 2.872 |
| Control 1 (Split 42) | `stim` | 0.978 | 3.446 | 2.331 | 4.591 | 2.266 |
| Control 1 (Split 42) | `move` | 1.020 | 3.628 | 2.099 | 4.633 | 2.119 |
| Control 1 (Split 42) | `feedback` | 1.120 | 4.091 | 2.216 | 3.951 | 2.438 |
| Control 2 | `pre_stim` | 3.201 | 3.057 | 4.580 | 2.633 | 4.344 |
| Control 2 | `stim` | 2.651 | 3.008 | 5.143 | 2.433 | 5.111 |
| Control 2 | `move` | 2.877 | 4.122 | 5.583 | 3.342 | 5.316 |
| Control 2 | `feedback` | 2.821 | 3.825 | 5.277 | 3.547 | 4.905 |
| Control 3 | `pre_stim` | 5.936 | 12.127 | 17.468 | 9.201 | 12.552 |
| Control 3 | `stim` | 3.901 | 7.461 | 12.042 | 5.135 | 9.073 |
| Control 3 | `move` | 4.555 | 7.610 | 11.787 | 5.360 | 8.857 |
| Control 3 | `feedback` | 5.251 | 5.735 | 9.791 | 5.298 | 8.606 |
| Control 4 | `pre_stim vs stim` | 1.157 | 1.683 | 3.353 | 1.364 | 2.947 |
| Control 4 | `pre_stim vs move` | 1.200 | 1.613 | 2.698 | 1.398 | 2.595 |
| Control 4 | `pre_stim vs feedback` | 1.268 | 1.548 | 2.519 | 1.518 | 2.337 |
| Control 4 | `stim vs move` | 0.958 | 1.231 | 2.090 | 1.134 | 1.934 |
| Control 4 | `stim vs feedback` | 1.025 | 1.659 | 3.589 | 1.509 | 2.841 |
| Control 4 | `move vs feedback` | 0.969 | 1.321 | 2.545 | 1.213 | 2.014 |
| Control 5 | `pre_stim` | 2.780 | 2.974 | 5.622 | 2.394 | 5.902 |
| Control 5 | `stim` | 1.742 | 3.024 | 5.787 | 2.334 | 6.549 |
| Control 5 | `move` | 1.664 | 2.753 | 4.828 | 2.161 | 5.847 |
| Control 5 | `feedback` | 2.028 | 1.943 | 3.891 | 2.024 | 4.276 |

## 6. Phase Overlap per Session

Computed over kept trials (post-RT filter and post-phase-cutting) for each session. Each cell shows `% of kept trials sharing ≥ 1 bin (mean fraction of the 15-bin phase shared)`.

| Session | Kept / RT Trials | `pre_stim` / `stim` | `pre_stim` / `move` | `pre_stim` / `feedback` | `stim` / `move` | `stim` / `feedback` | `move` / `feedback` |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSH_ZAD_022 2020-05-21 (all RT trials) | 290 / 315 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 90.7% (70.5%) | 34.1% (5.4%) | 60.7% (13.2%) |
| CSH_ZAD_029 2020-09-14 (all RT trials) | 1172 / 1204 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 96.9% (83.5%) | 50.4% (9.4%) | 65.8% (16.8%) |
| KS096 2022-06-20 (all RT trials) | 530 / 532 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 96.2% (80.5%) | 24.9% (3.7%) | 45.5% (8.4%) |
| PL015 2022-02-20 (all RT trials) | 481 / 498 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 91.3% (71.3%) | 35.8% (5.7%) | 69.6% (15.7%) |
| PL015 2022-02-21 (all RT trials) | 400 / 434 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 85.2% (65.6%) | 32.5% (5.7%) | 63.5% (14.6%) |
| CSH_ZAD_029 2020-09-14 (Step 3 532-trial sample, seed 0) | 519 / 532 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 96.7% (82.8%) | 48.7% (9.1%) | 63.8% (16.4%) |

## 7. Problems, Missing Items, and Deviations

- **Step 3 models:** 65 / 65 succeeded (0 failed/incomplete).
- **Step 3 analyses:** 76 / 76 succeeded with `result.json` on disk (0 failed/incomplete).
- **Step 4 models:** 135 / 135 succeeded (0 failed/incomplete).
- **Step 4 analyses:** 180 / 180 succeeded with `result.json` on disk (0 failed/incomplete).
- **Deviations / clarifications approved during the run:**
  - Training window set to `-0.5 s` to `+2.0 s` around `stimOn_times` (125 bins at 20 ms), chosen after inspecting trial-fit and overlap counts at 1.5 s / 2.0 s / 2.5 s.
  - Step 3 downsampled `CSH_ZAD_029` (CA1 and DG) to 532 randomly chosen trials (seed 0, identical trials for both regions) to match the other sessions' scale; all other Step 3 recordings kept all RT-filtered trials.
  - Step 4 matched **both** unit count (34 units) and trial count (217 trials, the maximum common count across all full recordings and Control 1 Split 42 halves) using draws `0, 1, 2` for both units and trials, with identical trials across regions of the same session and identical 34 units across Control 1 Split 42 halves A and B, and **no** reuse of Step 3 models for `PL015 2022-02-20` (135 Step 4 models total, 180 Step 4 analyses total).
  - Step 0 audit of old v1 results (untouched in DB/disk): v1 `Control 05 pre_stim` (Slurm `14636044`) actually has `within_a = 0.0870, within_b = 0.5661` in `result.json` (the old prose report had a transcription error copying `within_a = 0.3867` from Control 2); v1 saved model configs used `model_architecture = offset5-model` and `time_offsets = 5` (not `3` as written in the old prose report).
  - Note on saved model configs: 64 of the 65 Step 3 models ran on ARC and have `arc/<id>/job.json` on disk; the 1 remaining model (`PL015 2022-02-21 CA1` seed 0) was trained locally in Step 2 (pilot) and its config is verified from its DB `params`/`dataset_snapshot` and `models/<id>/result.json`.

## 8. Short Interpretation

*(Separate from the results tables above; SGW ratios measure geometric distance between embeddings relative to seed-to-seed variation, not firing-rate correlation.)*

1. **Control 1 noise ceiling is high under whole-trial v2 models:** Step 3 max Control 1 ratio is `4.091` (`normalize = False`) / `4.633` (`normalize = True`); Step 4 matched-count max is `3.459` (max draw) / `2.882` (max 3-draw mean) for `normalize = False`, and `3.776` (max draw) / `2.872` (max 3-draw mean) for `normalize = True`. Because split-half trial subsamples of the same recording already reach these ratios, only rows clearly exceeding the Control 1 ceiling separate from split-half variability.
2. **Matching unit and trial counts (Step 4) cleanly separates Controls 2, 3, 5, 6a, and 6b from Control 1:** In Step 3 (unmatched unit/trial counts), 10 of 26 non-Control-1 rows exceed the Control 1 ceiling (`normalize = False`) and 9 of 26 exceed it (`normalize = True`). In Step 4 (matched 34 units × 217 trials), the Control 1 ceiling drops while every row of Controls 2, 3, 5, 6a, and 6b (all 20 of 20 across-session/mouse/region rows) exceeds both the max 3-draw Control 1 mean and the max individual Control 1 draw, under both `normalize = False` (22/26 above max mean, 21/26 above max draw) and `normalize = True` (21/26 above max mean, 20/26 above max draw).
3. **Control 4 (across phases of the same whole-trial models) remains the lowest non-baseline control:** raw ratios span `1.231–1.683` in Step 3 (all 6 pairs below Control 1) and `2.090–3.589` in Step 4 3-draw means (most pairs remain at or below the Step 4 Control 1 ceiling, with only the non-adjacent `stim vs feedback` and `pre_stim vs stim` pairs modestly above the 3-draw mean ceiling). In `PL015 2022-02-21`, `stim` and `move` share bins on 85.2% of kept trials (mean 65.6% of the 15-bin phase), and `stim vs move` has the lowest ratio in Control 4 in both Step 3 and Step 4.
4. **Control 6a (`CSH_ZAD_022` VISp vs MV) phase order:** See Section 3.4 for the exact observed ratios vs the predicted `move < feedback < pre_stim ≈ stim` order. In `CSH_ZAD_022`, `stim` and `move` share bins on 90.7% of kept trials (mean 70.5% of the 15-bin phase), so those two phase clouds draw heavily from the same time bins.
