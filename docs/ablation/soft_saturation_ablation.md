# Soft saturation 三組對照（Cube Double Play）

## 1. 結論

**C 能否縮小 A/B 差距？只能縮小一小部分。在預先指定的校準強度（×1）下無法判斷，因為 B 和 C 都接近 0%；
把強度掃到 ×16 後，C 最高 23.4%，仍比 A（59.4%）低 36 個百分點。**

- **C 的成功率已不再隨強度上升。** ×4 為 23.4%，×16 為 21.4%。在測試的範圍內，加強限制無法讓 C 接近 A。
- **在相近強度下，C 比 B 高約 11 點。** B ×16（權重 40）和 C ×4（權重 52）的偏離分布幾乎重合，
  成功率為 12.8% 和 23.4%。這個差距與 run 間雜訊同量級，只能算是提示。
- **Soft saturation 不像是 A 優勢的主要來源。** Exact tanh 距離大幅減少了花在 soft-saturated entries 上的 penalty，
  但 A 與最佳 C 之間仍有 36 點差距。
- **差異最明顯的是偏離的分配。** A 緊守 low-variance entries，同時讓 high-variance entries 大幅偏離。
  固定權重在測試的強度中都做不到兩者兼顧。

以上都只有一個 training seed，是方向性證據，不是定論。

## 2. 設計

令 Δ = μπ − μp，mask 為 |tanh μp| > 0.99。Masked entries 三組都用 ½Δ²/σp²；其餘 entries 為：

| 組別 | 非飽和 entries 的 penalty | Arm |
|---|---|---|
| A | ½ Δ²/σp² | `sat_b100_fixed` |
| B | ½ cB Δ² | `soft_b` |
| C | ½ cC (tanh μπ − tanh μp)²，直接計算，不用 Jacobian 近似 | `soft_c` |

- **不變的設定：** 固定 α = 0.15、prior-noise sample guidance、tasks、1M joint schedule 停在 300k、evaluation。
  三組都用現有程式的 reduction，即對 entries 取平均，不是加總；兩者只差一個常數倍，保留平均才能沿用 α 並重用 A。
- **主要終點（訓練前指定）：** 250k 與 300k 成功率的平均。每個 task 50 episodes，evaluation seed 12345，執行 mean action。
- **Seed：** 原計畫為 3 個 paired seeds，訓練開始前依要求改為只跑 seed 0。
- **配對：** 同一個 seed 的初始化、資料順序和 noise 都相同。Critic 和 prior 不受 actor 影響，
  因此各組只有 GPU 浮點雜訊的差異。
- **既有 runs：** A seed 0 的設定完全相同，直接重用。上一輪的 `sat_b000_fixed` 每個 batch 都重算權重（約 85），
  不是固定 cB，只列為參考。

### 校準

取 A seed 0 的 150k checkpoint，以及 64 個 training minibatches（每個 512 chunks，抽樣 seed 20261226）。
選擇 cB、cC，使同一個 actor 在非飽和 entries 上的 penalty 總和與 A 相等，取兩位有效數字後固定：

**cB = 2.5，cC = 13**

| 參考 checkpoint | cB | cC |
|---|---:|---:|
| 50k | 1.7 | 11.7 |
| **150k（採用）** | **2.47** | **13.3** |
| 300k | 3.7 | 17.6 |

換 checkpoint 帶來的變化，小於 sweep 的 ×¼ 到 ×16 範圍。

## 3. 實作與驗證

新增設定 `agent.nonsaturated_penalty`（`pre_tanh` 或 `executed`）和 `agent.nonsaturated_weight`，
程式在 [cvae.py](../../src/craft/agents/cvae.py) 的 `precision_weights` 與 `squared_deviation`。

| 檢查 | 結果 |
|---|---|
| 參考 minibatches 上的總 penalty（A / B / C，中位數） | 0.289 / 0.286 / 0.284 |
| 對 μπ 的 autodiff gradient 與閉式解 | 相對誤差 < 2e-7 |
| Penalty 對 actor 參數的 gradient norm（A / B / C，中位數） | 0.95 / 1.40 / 0.65 |
| 飽和與非飽和 penalty 相加等於 regularizer；prior 與 α 不更新 | 單元測試通過 |
| 新程式重跑 A 2,000 步，與既有 A 比較 | 差異中位數 < 1e-3；critic 與 prior 的差異和兩個舊 run 之間的雜訊同量級 |
| 完整測試 | 全部通過 |

Penalty 對齊不等於 gradient 對齊：B 的 gradient norm 約為 A 的 1.5 倍，C 約為 0.7 倍。

## 4. 成功率

單位為 %，全部是 seed 0。

| 組別 | c | 50k | 100k | 150k | 200k | 250k | 300k | 250–300k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | 1/σp² | 12.8 | 16.0 | 38.4 | 42.0 | 57.6 | 61.2 | **59.4** |
| **B** | 2.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** |
| **C** | 13 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | **0.2** |
| B ×4 | 10 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| C ×4 | 52 | 9.2 | 8.4 | 12.8 | 19.2 | 22.0 | 24.8 | 23.4 |
| B ×¼ | 0.625 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| C ×¼ | 3.25 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| B ×16 | 40 | 8.0 | 7.2 | 5.2 | 9.2 | 13.6 | 12.0 | 12.8 |
| C ×16 | 208 | 8.0 | 14.0 | 26.0 | 27.6 | 20.8 | 22.0 | 21.4 |
| *上一輪 uniform（參考）* | 約 85 | 2.4 | 9.6 | 13.2 | 20.8 | 22.0 | 17.6 | 19.8 |

Paired differences（百分點，250–300k，n = 1，因此沒有信賴區間）：

| 比較 | ×1（主要） | ×4（探索性） | ×16（探索性） | 各取最佳強度（探索性） |
|---|---:|---:|---:|---:|
| A − B | +59.4 | +59.4 | +46.6 | +46.6（B ×16） |
| A − C | +59.2 | +36.0 | +38.0 | +36.0（C ×4） |
| C − B | +0.2 | +23.4 | +8.6 | +10.6 |

A 維持原設定，只有 B、C 改變強度。若把上一輪每個 batch 重算權重的 uniform（19.8%）也算作 B 的一種，
最佳的 C − B 只剩 +3.6。作為雜訊參考，先前四個 β = 1 runs（兩個 seeds、兩種 α 模式）的標準差是 7.0 點。

各 task（250k 與 300k 平均）：

| 組別 | Single | Double 1 | Double 2 | Swap | Stack |
|---|---:|---:|---:|---:|---:|
| A | 99 | 75 | 75 | 5 | 43 |
| B | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 0 | 0 | 1 |
| C ×4 | 64 | 11 | 16 | 3 | 23 |
| B ×16 | 51 | 0 | 7 | 0 | 6 |
| C ×16 | 56 | 24 | 10 | 2 | 15 |
| *上一輪 uniform* | 52 | 10 | 20 | 4 | 13 |

![成功率與強度、偏離分布、critic gain](figures/soft_saturation.png)

## 5. 分組診斷

以同一批 8,192 個 validation chunks 測量，取 250k 與 300k 的平均。Variance 百分位只在非飽和 entries 內計算。

### Penalty 佔比（%）

| 分組 | Entries 佔比 | A | B | C | B ×4 | C ×4 | B ×16 | C ×16 | *上一輪 uniform* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| \|tanh μp\| ≤ 0.5 | 77.5 | 53.9 | 56.6 | 72.6 | 48.5 | 58.6 | 30.6 | 46.5 | 27.5 |
| 0.5–0.76 | 8.6 | 19.0 | 11.9 | 9.1 | 10.4 | 12.3 | 12.5 | 17.7 | 14.1 |
| 0.76–0.9 | 2.6 | 5.7 | 6.3 | 3.3 | 8.4 | 7.5 | 11.5 | 12.2 | 12.3 |
| 0.9–0.95 | 1.1 | 1.7 | 3.8 | 1.6 | 5.1 | 4.0 | 10.7 | 7.3 | 8.9 |
| 0.95–0.99 | 1.6 | 2.5 | 8.1 | 2.5 | 17.0 | 6.8 | 27.6 | 11.0 | 32.7 |
| > 0.99（masked） | 8.6 | 17.2 | 13.4 | 10.8 | 10.6 | 10.8 | 7.1 | 5.3 | 4.5 |
| Variance 0–25% | 22.9 | 6.1 | 15.5 | 19.4 | 11.4 | 9.3 | 3.9 | 1.7 | 1.5 |
| Variance 25–50% | 22.9 | 7.3 | 15.4 | 19.2 | 12.3 | 10.1 | 4.4 | 2.1 | 1.4 |
| Variance 50–75% | 22.9 | 23.8 | 17.0 | 20.5 | 13.9 | 16.9 | 8.2 | 10.6 | 6.3 |
| Variance 75–90% | 13.7 | 29.1 | 14.7 | 15.0 | 13.9 | 18.1 | 15.3 | 22.4 | 15.7 |
| Variance 90–100% | 9.1 | 16.6 | 24.1 | 15.1 | 37.9 | 34.7 | 61.0 | 57.9 | 70.6 |
| 總 penalty（數值） | | 0.38 | 0.49 | 0.54 | 0.64 | 0.52 | 1.09 | 1.12 | 2.00 |

### Executed deviation：(tanh μπ − tanh μp)² 的平均

| 分組 | A | B | C | B ×4 | C ×4 | B ×16 | C ×16 | *上一輪 uniform* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| \|tanh μp\| ≤ 0.5 | 0.013 | 0.173 | 0.078 | 0.060 | 0.015 | 0.017 | 0.0065 | 0.010 |
| 0.5–0.76 | 0.065 | 0.238 | 0.088 | 0.067 | 0.029 | 0.024 | 0.022 | 0.024 |
| 0.76–0.9 | 0.170 | 0.198 | 0.103 | 0.060 | 0.057 | 0.045 | 0.051 | 0.047 |
| 0.9–0.95 | 0.261 | 0.211 | 0.129 | 0.079 | 0.078 | 0.064 | 0.074 | 0.066 |
| 0.95–0.99 | 0.325 | 0.191 | 0.129 | 0.088 | 0.086 | 0.066 | 0.076 | 0.067 |
| > 0.99（masked） | 0.271 | 0.134 | 0.102 | 0.057 | 0.047 | 0.033 | 0.038 | 0.031 |
| Variance 0–25% | 0.0013 | 0.168 | 0.070 | 0.053 | 0.0082 | 0.0088 | 0.0008 | 0.0029 |
| Variance 25–50% | 0.0019 | 0.160 | 0.070 | 0.053 | 0.0089 | 0.0093 | 0.0010 | 0.0026 |
| Variance 50–75% | 0.0095 | 0.183 | 0.075 | 0.059 | 0.015 | 0.016 | 0.0050 | 0.0089 |
| Variance 75–90% | 0.042 | 0.213 | 0.091 | 0.073 | 0.027 | 0.028 | 0.018 | 0.023 |
| Variance 90–100% | 0.215 | 0.210 | 0.137 | 0.092 | 0.076 | 0.070 | 0.068 | 0.071 |
| 非飽和合計 | 0.031 | 0.181 | 0.081 | 0.061 | 0.020 | 0.020 | 0.011 | 0.014 |

### Q gain

| | A | B ×¼ | B | B ×4 | B ×16 | C ×¼ | C | C ×4 | C ×16 | *上一輪 uniform* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q(actor) − Q(prior) | 0.66 | 2.59 | 2.10 | 1.37 | 0.63 | 2.41 | 1.65 | 0.73 | 0.14 | 0.31 |
| Q(actor) − Q(data) | 0.62 | 2.55 | 2.06 | 1.33 | 0.59 | 2.38 | 1.61 | 0.68 | 0.10 | 0.27 |
| 成功率（%） | 59.4 | 0.0 | 0.0 | 0.0 | 12.8 | 0.0 | 0.2 | 23.4 | 21.4 | 19.8 |

## 6. 分析

**為什麼 ×1 會失敗？** 校準用的是 A 的 actor，它的偏離原本就集中在 variance 高的 entries。換成固定權重重新訓練後，
actor 會把偏離移到以前受 1/σp² 嚴格限制的 entries。結果 B 和 C 的 validation penalty 只比 A 高三到四成，low-variance entries
卻大幅偏離 prior。因此，在 A 的 actor 上對齊 penalty，不代表訓練後的限制強度相同。

**高 Q gain 不代表高成功率。** 成功率接近 0 的 runs，Q gain 反而最高（1.3 以上），符合 actor 利用 critic 誤差的情況，
但這裡沒有直接測量 critic 誤差。A、C ×4 和 B ×16 的 Q gain 都在 0.6 左右，成功率卻是 59%、23% 和 13%。

**A 的特點是分配，不是總偏離較小。** 固定權重在兩端各有代價：

- **放寬（C ×4）：** low-variance entries 的偏離是 A 的約 6 倍。
- **收緊（C ×16）：** low-variance entries 的偏離已低於 A（0.0008 對 0.0013），但 high-variance entries
  只剩 A 的約三分之一（0.068 對 0.215），Q gain 也降到 0.10，成功率沒有提升。

所以 A 的優勢不只是把 low-variance entries 守得夠緊，讓 high-variance entries 保有空間似乎也重要。
這是與數據一致的解釋，尚未用獨立的介入實驗證實。

**Exact tanh distance 有沒有用？** 可能有，但效果有限。最乾淨的比較是 B ×16 和 C ×4：權重相近（40 和 52），
各 variance 組的偏離相差不到 11%，主要差別是 0.9–0.99 區間的 penalty 佔比（38% 對 11%）。C 高 10.6 點，
但兩個 run 之差的雜訊標準差約為 10 點（由上述 7.0 點推估），單一 seed 無法確認。

## 7. 不確定性

- **只有一個 seed。** 0% 對 59% 的差距遠大於已知雜訊；C ×4 與上一輪 uniform 的差距則不是。
- **最佳強度只粗略定位。** C 的相鄰測試點相差 4 倍，×4 和 ×16 之間可能還有較高的點；若要追上 A，
  那裡必須再高出 36 點。B 在測試上緣仍在上升，最佳強度未定。
- **相同倍率下的 B 和 C 強度不同。** 在 tanh 接近線性的區域，C 的有效權重是 B 的 5.2 倍，
  所以同倍率的 C − B 混合了距離形式和限制強度，應優先參考 B ×16 對 C ×4。
- **校準方式是一種選擇。** 若改以 gradient norm、訓練後實際的 penalty，或 low-variance entries 的偏離來對齊，
  會得到不同的 c。
- **Sweep 是探索性的。** ×16 是看過前面結果才加的，而且用同一個 seed 挑選最佳強度會略微高估 B 和 C。
  這些比較不能取代預先指定的 ×1 比較。
- **適用範圍有限。** 只測了一個環境、300k updates 和一個固定 α。

## 8. 建議的下一步

**為 A、B ×16、C ×4 各補兩個 seeds。** 這能回答剩下的兩個問題：

- A 與最佳固定權重的差距是否穩定。目前的 36 點很大，但只有一個 seed。
- 在相近強度下，exact tanh distance 是否真的優於 pre-tanh。這個 10.6 點的差距目前無法與雜訊區分。

若 A 的優勢穩定，再測試 variance 資訊需要多細，例如只分高低兩級的權重。

## 9. 執行環境與重現

- **沒有使用 Nano5。** 這台機器上沒有 Nano5 設定、Slurm 或適用的 CLAUDE.md，因此沿用上一輪的本機 GPU，
  並遵守專案的 AGENTS.md。沒有提交叢集 job，所以沒有 job ID。
- 八個新 runs 都完成 300k updates，沒有失敗，也沒有覆蓋舊結果。
- 新 runs 的 source hash 為 `6717b8b1`，重用的 A 為 `ef6394d6`。
- 訓練前的預測、seed 變更與 ×16 的追加記錄在 `runs/cvae_mechanism/results/soft_saturation_predictions.md`。

```bash
A=scripts/soft_saturation_analysis.py; R=runs/cvae_mechanism/results
RUNS="sat_b100_fixed:0 soft_b:0 soft_c:0 soft_b_x4:0 soft_c_x4:0 soft_b_x025:0 soft_c_x025:0 sat_b000_fixed:0"
export JAX_PLATFORMS=cpu
.venv/bin/python $A calibrate --output $R/soft_saturation_calibration.json
scripts/run_saturation_ablation.sh train 4 soft_b:0 soft_c:0 soft_b_x4:0 soft_c_x4:0 soft_b_x025:0 soft_c_x025:0
scripts/run_saturation_ablation.sh eval 4 soft_b:0 soft_c:0 soft_b_x4:0 soft_c_x4:0 soft_b_x025:0 soft_c_x025:0
scripts/run_saturation_ablation.sh train 2 soft_b_x16:0 soft_c_x16:0
scripts/run_saturation_ablation.sh eval 4 soft_b_x16:0 soft_c_x16:0
X16="soft_b_x16:0 soft_c_x16:0"
.venv/bin/python scripts/saturation_ablation_analysis.py summary $X16 --output $R/soft_saturation_x16_summary.json
.venv/bin/python $A groups $X16 --steps 50000 150000 250000 300000 --output $R/soft_saturation_x16_groups.json
.venv/bin/python scripts/saturation_ablation_analysis.py summary $RUNS --output $R/soft_saturation_summary.json
.venv/bin/python $A groups $RUNS --steps 50000 150000 250000 300000 --output $R/soft_saturation_groups.json
uv run --no-project --with matplotlib python scripts/plot_soft_saturation.py $R docs/ablation/figures
```

分析指令遇到已存在的輸出檔會停止，不會覆蓋。
