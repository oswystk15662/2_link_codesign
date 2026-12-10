# Plan

## Question (user 2026-12-06)

4リンクの前段として、2リンク鉛直跳びの設計を大域最適性の証明書つきで示す。
目的: **跳躍回数 n を指定し、n 回跳べる条件のもとで頂点高さを最大化する**（目標高さは置かない）。
1周期の銅損が熱の予算の 1/n 以下、電池エネルギーが電池容量の 1/n 以下、という凸の制約になる。
非凸なのは逆起電力の項だけで、内外の近似と最適性に基づく範囲の締め付けで挟み、gap を報告する。

対象機（user 2026-12-06）: `C:\Users\oswys\Desktop\CADkei\kenkyu\ishiyama\all.STEP` の脚。
- リニアモータ版（CAD そのもの）: シャフト型リニアモータ。大腿中央のピン A と下腿のピン B（膝から 100 mm、内側 22 mm）の間に働く。
- R100 版（これから設計）: 同じ脚の膝を、股スライダ上の R100 が減速比 N で駆動する。N を掃引する。

## Model (two_link_jump/model.py, cycle.py)

- 平面2リンク。足先は原点に固定（滑りなし、摩擦は計算しない）。股関節は x = 0 の鉛直レール上で回転しないスライダ。股関節は受動。
- 駆動: 回転モータは一定比 N（減速機の効率 η は、押し出しでは駆動側、しゃがみでは制動側にかける）。ロータの運動エネルギーは ½ J_r (N ṡ)²。
  リニアモータは変速比 g(s) = dL/ds。可動部（磁石棒側・コイル側）は脚のボディとして運動エネルギーに入る。
- モータは等価直流モデル: V = Ke ω + R i ≤ V_bus、|i| ≤ I_max、速度 ≤ 上限、銅損 R i²（R は一定）。バスは理想（電圧降下なし）。
- 1周期（4リンクと同じ、user 2026-12-06）: 離地姿勢で立つ → しゃがみ（2 s、半余弦、準静的、軌道は固定）→ 押し出し（最適化）→ 滞空 → 離地姿勢のまま着地 → すぐ次へ。
  着地の衝撃と回復は計算しない。周期 = 2 s + 押し出し時間 + 2 v/g。
- 熱: 2ノード回路の値が入るまでは、銅だけの断熱（4リンクと同じ、上昇 20 K）。2ノードでは周期を不動点反復で決める。
- 離散化: 区間ごとに加速度一定、係数は区間中点、電圧は区間の両端で検査。

## Open decisions (user)

1. R100 の2ノード熱回路（2026-12-06 測定予定）。入るまでは断熱の銅 0.15 kg（assumed）。
2. リニアモータの定数（推力定数、逆起電力定数、コイル抵抗、電流上限、電源電圧、速度上限）。CAD にも手元の資料にも無い。
   user 2026-12-10: 手持ちの N40 Φ8×30（軸方向着磁）と PTFE 8/10 で磁石棒を作り、Φ0.6 を自分で巻く。巻数は設計変数。電源は R100 と同じ 44.4 V。棒はリンク長程度（200 mm）に縮める。
   → `scripts/tubular_motor.py` で計算した（測定ではない）。ドライバ（電流上限）は未定。
3. R100 版の構成: R100 の置き場所（今は股スライダ）、減速機と膝への伝達の質量（今は入れていない）。
4. スライダに載せる質量（CAD のままなら 67 g で、脚だけが跳ぶ状態）。
5. 部品の材料: CAD に材料が無い。manu/ の STL がある部品は PLA（中実）、下腿 sigh も PLA と仮定。
6. 電池の電圧降下を入れるか（試験台を直流電源で動かすなら電池の制約は不要）。

## Scope added (user 2026-12-10: three shared ChatGPT conversations — outer-rotor BLDC shape model, convex strength/heat conduction on a fixed design domain, McCormick bounds)

1. **Motor shape as a continuous variable** (`two_link_jump/shape.py`, `families.py`). One shape variable x, all else fixed (user):
   R100-like stack length x = l / 20 mm in [0.5, 2] (`configs/shape_r100_stack.toml`) and the tubular motor's winding layers in [1, 12]
   (axial length is quantised by the 30 mm magnets, so the user chose the winding depth instead; `configs/shape_tube_layers.toml`).
   Certified by spatial branch and bound on x with McCormick envelopes of the shape-trajectory products (user: keep the certificate).
   The gear ratio stays enumerated. Thermal: adiabatic copper only. Objective: flight rise v^2/2g (= hip apex above take-off),
   because the COM apex moves with the body's mass by itself.
2. **Thigh link instead of the uniform bar** (`two_link_jump/link.py`, `scripts/thigh_link_study.py`, `configs/thigh_link.toml`).
   The R100 is fixed to the thigh (user) — placed between the two plates at the thigh midpoint (old coil stack; gap 42 mm, R100 40.5 mm) —
   and the plate it bolts to carries its heat to air (natural convection). Joint axes and the region where material may exist come from
   all.STEP (user): current plate outline (stadium r 29.5 mm) plus the R100 seat; bearing lands and the seat flange are kept solid.
   Plates designed by one SOCP on a ground structure: min mass s.t. compliance <= the CAD PLA plate, an equilibrium stress field within
   the allowable stress, housing-to-air resistance <= target. Aluminium and PLA both (user). Mesh dependence is reported with two spacings.
3. Evaluation by the achievement ratio H(design, n) / H*(n) over jump counts (conversation 3): not yet done.

Decisions taken here and open for the user: R100 at the thigh midpoint (position not yet a variable); the design load
(N = 6 at full current, quasi-static foot reaction, torque split 1/N at the seat); stiffness reference = the CAD PLA plate;
strength guaranteed only against plastic collapse — elastic peaks sit in vanishing bars (singular optimum) and need a
manufacturable shape and an FE check before building; two-node thermal is not yet in the shape mode.
