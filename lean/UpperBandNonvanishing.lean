import Mathlib.Tactic

/-!
# Formal Algebraic Certification: Breaking the 5/13-Barrier for Non-Vanishing of
# Dirichlet L-Functions Modulo a Prime via a Decoupled Upper-Band Three-Piece Mollifier

Author: Leonardo Arzeno (2026)

This file formally certifies over `ℚ` (zero `sorry`, zero warnings, standard axioms only):
1. Proposition 1.2 (polynomial specialization of Čech–Matomäki [arXiv:2501.12526]):
   Exact orthogonality cancellation for `θ₃ ≤ θ₂` and strict positivity of the active
   upper-band residual density `8*(u - 1/4)/13` on `(1/4, 3/8)`.
2. Remark 1.3 (1-variable Bui benchmark): Sylvester positive-definiteness, exact linear
   solve `G * c = b`, and strict improvement `15069/39179 = 5/13 + 2/509327 > 5/13`.
3. Theorem 1.1(i) (Decoupled 3×3 Gram matrix with linear `P₁, P₂` and bell `f(u)=(u-1/4)(3/8-u)`):
   Sylvester positive-definiteness, exact linear solve, and `82915/215567 = 5/13 + 60/2802371 > 5/13`.
4. Theorem 1.1(ii) (Decoupled 4×4 Gram matrix with quadratic `P₁`, linear `P₂`, and quadratic bell):
   Sylvester positive-definiteness, exact linear solve, and
   `2393605/6223013 = 5/13 + 1800/80899169 > 5/13`.
5. Proposition 4.2 error-exponent polytope (`2θ₃ + θ₂ < 1`, `4θ₃ + 6θ₂ < 3`), Regime 1/2
   crossover savings, Regime-2 automatic vacuity `θ₃ < X₀` (hence `N₁ ≥ X > X₀ > L₃`),
   and `N₂ < p^((1 - θ₃)/2) < p`.
6. Remark 5.1(a): Strict optimality of `k = 2` (`5/13`) among all `2k`-th Kloosterman moments
   `(2k+1)/(6k+1) < 5/13` for `k ≥ 3`.
-/

namespace UpperBandNonvanishing

-- ============================================================================
-- 1. Matomäki–Čech Exact Orthogonality & Active Upper-Band Residual (Theorem 1.2)
-- ============================================================================

/-- Exact algebraic cancellation of the `∫(1-x)Q(x)dx` and `Q₁(1)` coefficients
    in Theorem 1.2 whenever `θ₃ ≤ θ₂`. -/
theorem matomaki_cech_exact_cancellation
    (θ₁ θ₂ θ₃ I0 I1 : ℚ) (h1 : 0 < θ₁) (h2 : 0 < θ₂) :
    let c₁ := θ₁ / (1 + θ₁ + θ₂)
    let c₂ := θ₂ / (1 + θ₁ + θ₂)
    let b₃ := (θ₃ / 2) * I0
    let G₁₃ := (θ₃ / 2) * (1 + 1 / θ₁) * I0 - (θ₃ ^ 2 / θ₁) * I1
    let G₂₃ := (θ₃ / 2) * I0 + (θ₃ ^ 2 / θ₂) * I1
    b₃ - c₁ * G₁₃ - c₂ * G₂₃ = 0 := by
  have hden : (1 + θ₁ + θ₂ : ℚ) ≠ 0 := by linarith
  have h1ne : θ₁ ≠ 0 := ne_of_gt h1
  have h2ne : θ₂ ≠ 0 := ne_of_gt h2
  dsimp only
  field_simp [hden, h1ne, h2ne]
  ring

/-- Active upper-band residual density for `ψ_up` at `(θ₁, θ₂) = (3/8, 1/4)`:
    equals `8*(u - 1/4)/13` identically, strictly positive on `(1/4, 3/8)`. -/
theorem active_band_residual_density (u : ℚ) :
    1 - (3 / 13 : ℚ) * (1 + (1 - u) / (3 / 8)) - (2 / 13 : ℚ) * 2
      = (8 / 13 : ℚ) * (u - 1 / 4) := by
  ring

theorem active_band_residual_pos (u : ℚ) (hu : (1 / 4 : ℚ) < u) :
    (0 : ℚ) < 1 - (3 / 13 : ℚ) * (1 + (1 - u) / (3 / 8)) - (2 / 13 : ℚ) * 2 := by
  rw [active_band_residual_density]
  linarith

-- ============================================================================
-- 2. Remark 1.2: 1-Variable Bui 3×3 Exact Rational Bound (15069/39179 > 5/13)
-- ============================================================================

theorem bui_1var_3x3_certified :
    let G₁₁ : ℚ := 11 / 3
    let G₁₂ : ℚ := 1
    let G₁₃ : ℚ := 9 / 32
    let G₂₂ : ℚ := 5
    let G₂₃ : ℚ := 53 / 288
    let G₃₃ : ℚ := 99 / 1024
    let b₁ : ℚ := 1
    let b₂ : ℚ := 1
    let b₃ : ℚ := 3 / 32
    let c₁ : ℚ := 9021 / 39179
    let c₂ : ℚ := 6021 / 39179
    let c₃ : ℚ := 288 / 39179
    -- Sylvester leading principal minors > 0
    0 < G₁₁
    ∧ 0 < G₁₁ * G₂₂ - G₁₂ ^ 2
    ∧ 0 < G₁₁ * (G₂₂ * G₃₃ - G₂₃ ^ 2) - G₁₂ * (G₁₂ * G₃₃ - G₂₃ * G₁₃)
            + G₁₃ * (G₁₂ * G₂₃ - G₂₂ * G₁₃)
    -- Exact linear system G * c = b
    ∧ G₁₁ * c₁ + G₁₂ * c₂ + G₁₃ * c₃ = b₁
    ∧ G₁₂ * c₁ + G₂₂ * c₂ + G₂₃ * c₃ = b₂
    ∧ G₁₃ * c₁ + G₂₃ * c₂ + G₃₃ * c₃ = b₃
    -- Exact proportion strictly beats 5/13
    ∧ b₁ * c₁ + b₂ * c₂ + b₃ * c₃ = 15069 / 39179
    ∧ (15069 / 39179 : ℚ) - 5 / 13 = 2 / 509327
    ∧ (5 / 13 : ℚ) < 15069 / 39179 := by
  norm_num

-- ============================================================================
-- 3. Theorem 1.1(i): Decoupled Upper-Band 3×3 Exact Rational Bound (82915/215567)
-- ============================================================================

theorem thm_1_1_i_decoupled_3x3_certified :
    let G₁₁ : ℚ := 11 / 3
    let G₁₂ : ℚ := 1
    let G₁₃ : ℚ := 17 / 18432
    let G₂₂ : ℚ := 5
    let G₂₃ : ℚ := 1 / 1536
    let G₃₃ : ℚ := 179 / 23592960
    let b₁ : ℚ := 1
    let b₂ : ℚ := 1
    let b₃ : ℚ := 1 / 3072
    let c₁ : ℚ := 49662 / 215567
    let c₂ : ℚ := 33133 / 215567
    let c₃ : ℚ := 368640 / 215567
    -- Decomposition G₃₃ = G₃₃_diag + G₃₃_off
    (109 / 15728640 : ℚ) + 31 / 47185920 = G₃₃
    -- Sylvester leading principal minors > 0
    ∧ 0 < G₁₁
    ∧ 0 < G₁₁ * G₂₂ - G₁₂ ^ 2
    ∧ G₁₁ * (G₂₂ * G₃₃ - G₂₃ ^ 2) - G₁₂ * (G₁₂ * G₃₃ - G₂₃ * G₁₃)
        + G₁₃ * (G₁₂ * G₂₃ - G₂₂ * G₁₃) = 215567 / 1698693120
    ∧ (0 : ℚ) < 215567 / 1698693120
    -- Exact linear system G * c = b
    ∧ G₁₁ * c₁ + G₁₂ * c₂ + G₁₃ * c₃ = b₁
    ∧ G₁₂ * c₁ + G₂₂ * c₂ + G₂₃ * c₃ = b₂
    ∧ G₁₃ * c₁ + G₂₃ * c₂ + G₃₃ * c₃ = b₃
    -- Exact Cauchy-Schwarz ratio (bᵀ c)² / (cᵀ G c) = 82915/215567 > 5/13
    ∧ b₁ * c₁ + b₂ * c₂ + b₃ * c₃ = 82915 / 215567
    ∧ (82915 / 215567 : ℚ) - 5 / 13 = 60 / 2802371
    ∧ (5 / 13 : ℚ) < 82915 / 215567
    ∧ (15069 / 39179 : ℚ) < 82915 / 215567 := by
  norm_num

-- ============================================================================
-- 4. Theorem 1.1(ii): Decoupled Upper-Band 4×4 Exact Rational Bound (2393605/6223013)
-- ============================================================================

/-- Determinant helper for 3×3 matrices. -/
def det3 (a b c d e f g h i : ℚ) : ℚ :=
  a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

/-- Determinant helper for 4×4 matrices (cofactor expansion along row 1). -/
def det4
    (a11 a12 a13 a14
     a21 a22 a23 a24
     a31 a32 a33 a34
     a41 a42 a43 a44 : ℚ) : ℚ :=
  a11 * det3 a22 a23 a24 a32 a33 a34 a42 a43 a44
  - a12 * det3 a21 a23 a24 a31 a33 a34 a41 a43 a44
  + a13 * det3 a21 a22 a24 a31 a32 a34 a41 a42 a44
  - a14 * det3 a21 a22 a23 a31 a32 a33 a41 a42 a43

theorem thm_1_1_ii_decoupled_4x4_certified :
    let g11 : ℚ := 11 / 3
    let g12 : ℚ := 11 / 3
    let g13 : ℚ := 1
    let g14 : ℚ := 17 / 18432
    let g22 : ℚ := 41 / 9
    let g23 : ℚ := 1
    let g24 : ℚ := 49 / 34560
    let g33 : ℚ := 5
    let g34 : ℚ := 1 / 1536
    let g44 : ℚ := 179 / 23592960
    let b1 : ℚ := 1
    let b2 : ℚ := 1
    let b3 : ℚ := 1
    let b4 : ℚ := 1 / 3072
    let c1 : ℚ := 1439718 / 6223013
    let c2 : ℚ := -6165 / 6223013
    let c3 : ℚ := 956452 / 6223013
    let c4 : ℚ := 11059200 / 6223013
    -- Sylvester leading principal minors (1×1, 2×2, 3×3, 4×4) all strictly positive
    0 < g11
    ∧ g11 * g22 - g12 ^ 2 = 88 / 27
    ∧ det3 g11 g12 g13 g12 g22 g23 g13 g23 g33 = 416 / 27
    ∧ det4 g11 g12 g13 g14 g12 g22 g23 g24 g13 g23 g33 g34 g14 g24 g34 g44
        = 6223013 / 57330892800
    ∧ (0 : ℚ) < 6223013 / 57330892800
    -- Exact linear system G₄ * c₄ = b₄
    ∧ g11 * c1 + g12 * c2 + g13 * c3 + g14 * c4 = b1
    ∧ g12 * c1 + g22 * c2 + g23 * c3 + g24 * c4 = b2
    ∧ g13 * c1 + g23 * c2 + g33 * c3 + g34 * c4 = b3
    ∧ g14 * c1 + g24 * c2 + g34 * c3 + g44 * c4 = b4
    -- Exact proportion 2393605/6223013 = 5/13 + 1800/80899169 > 82915/215567 > 5/13
    ∧ b1 * c1 + b2 * c2 + b3 * c3 + b4 * c4 = 2393605 / 6223013
    ∧ (2393605 / 6223013 : ℚ) - 5 / 13 = 1800 / 80899169
    ∧ (82915 / 215567 : ℚ) < 2393605 / 6223013
    ∧ (3846376 / 10000000 : ℚ) < 2393605 / 6223013 := by
  simp only [det3, det4]
  norm_num

-- ============================================================================
-- 5. Proposition 4.2: Error-Term Exponent Polytope & Regime-2 Automatic Vacuity
-- ============================================================================

theorem prop_4_2_error_exponents (ε : ℚ) (hε : 0 < ε) (hsmall : ε < 1 / 16) :
    let θ₁ := 3 / 8 - ε
    let θ₂ := 1 / 4 - ε
    let θ₃ := 3 / 8 - 2 * ε
    let X₀ := θ₃ + 2 * ε
    -- Strict KMN22 polytope conditions for both (θ₁, θ₂) and (θ₃, θ₂)
    2 * θ₁ + θ₂ < 1
    ∧ 4 * θ₁ + 6 * θ₂ < 3
    ∧ 2 * θ₃ + θ₂ < 1
    ∧ 4 * θ₃ + 6 * θ₂ < 3
    -- Bui Lemma 3.5 off-diagonal margins: θ₁ + θ₃ < 1 and 2θ₃ < 1
    ∧ θ₁ + θ₃ < 1
    ∧ 2 * θ₃ < 1
    -- Regime 1 (X ≤ X₀): θ₂ + θ₃ + X₀ - 1 = -3ε < 0
    ∧ θ₂ + θ₃ + X₀ - 1 = -3 * ε
    -- Regime 2 (X > X₀): first saving θ₃ - X₀ = -2ε, second saving 2θ₃ + 4θ₂ - 2X₀ - 1 = -8ε
    ∧ θ₃ - X₀ = -2 * ε
    ∧ 2 * θ₃ + 4 * θ₂ - 2 * X₀ - 1 = -8 * ε
    -- Automatic vacuity of n₁ m₂ s | ℓ in Regime 2: N₁ = X*N₂ ≥ X > X₀ > L₃ (since θ₃ < X₀),
    -- and N₂ < p^((1 - θ₃)/2) < p (since (1 - θ₃)/2 < 1).
    ∧ θ₃ < X₀
    ∧ (1 - θ₃) / 2 < 1 := by
  dsimp only
  refine ⟨by linarith, by linarith, by linarith, by linarith, by linarith,
          by linarith, by ring, by ring, by ring, by linarith, by linarith⟩

-- ============================================================================
-- 6. Remark 5.1(a): Strict Optimality of 4th Moment (k = 2) Among 2k-th Moments
-- ============================================================================

theorem fourth_moment_strictly_optimal (k : ℚ) (hk : 3 ≤ k) :
    (2 * k + 1) / (6 * k + 1) < (5 / 13 : ℚ) := by
  have hpos : (0 : ℚ) < 6 * k + 1 := by linarith
  rw [div_lt_div_iff₀ hpos (by norm_num : (0 : ℚ) < 13)]
  linarith

end UpperBandNonvanishing
