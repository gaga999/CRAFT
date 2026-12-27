# CRAFT｜Latent geometry 能否縮小 direct 與 latent actor 的差距？

請在現有 repo 完整實作以下八組實驗。只跑測試，正式訓練由我啟動。

## 實驗組別

| ID | Actor | Geometry 或 loss |
|---|---|---|
| A | Direct | Uniform，$M=I$ |
| B | Direct | CVAE prior 的 executed action variance，$M_{ii}=1/(v_i+\lambda)$，其餘為零 |
| C1 | Direct | Deterministic decoder，diagonal |
| D1 | Direct | Deterministic decoder，full |
| C2 | Direct | CVAE decoder，diagonal |
| D2 | Direct | CVAE decoder，full |
| E1 | Deterministic latent | 原始 latent BC |
| E2 | CVAE latent | 原始 latent KL |

## 控制變因

- Cube Double Play，seed 0。八組共用同一個 frozen critic，在 executed action space 做 mean guidance。E1、E2 先 decode 再送進 Q。固定 representation 和 prior，保留 Q 對 actor 的梯度。
- Direct 六組共用架構、初始化、資料順序和 optimizer。每組只選一個固定 $\alpha$，優先根據歷史實驗換算 normalization 與 loss reduction，缺資料就自行估計並註明。不要 sweep 或動態調整。
- 沿用 1M schedule，跑到 300k。取 250k 和 300k 的平均成功率。每個 goal 50 episodes，evaluation seed 12345，執行 mean action。

## Direct actor loss

$a_D$ 是 dataset 的 executed action，chunk 按時間順序攤平。E1、E2 保留原本的 latent regularizer。

$$
\delta_a=\pi_\theta(x)-a_D,\qquad
\widetilde M=\frac{M}{\mathbb E_{\mathcal D_{\rm train}}[\operatorname{tr}(M)/d_a]}
$$

$$
L=\mathbb E\left[-Q(x,\pi_\theta(x))+
\frac{\alpha}{2d_a}\delta_a^\top\widetilde M\delta_a\right].
$$

每組用同一批固定 training samples 估計一個全域 normalization 常數，訓練前凍結。B 若為 pre-tanh Gaussian，先換算 squashing 後的 variance。

C/D 在 dataset latent code 計算 $J=\partial D_{\rm exec}(x,z)/\partial z$，CVAE 用 posterior mean。令 $G=JJ^\top$，同一 decoder 共用固定 damping $\lambda>0$。

$$
M_C=\operatorname{diag}\left((G_{ii}+\lambda)^{-1}\right),\qquad
M_D=(G+\lambda I)^{-1}.
$$

## 交付

1. 實作 preparation、calibration、training、resume、evaluation 和報表。比較成功率、各 prior variance 分組的 executed deviation，以及 $\operatorname{diag}(G)$ 與 executed prior variance 的 Spearman correlation。
2. 驗證共用 critic、Jacobian、metric normalization 和梯度，跑八組 smoke tests。缺 checkpoint 就提供建立指令，列出未驗證項目。
3. 回覆每組 $\alpha$ 與依據、測試結果，以及從 repo root 可直接執行的單組和全部八組指令。
