# Breaking the 5/13-Barrier for Non-Vanishing of Dirichlet L-Functions Modulo a Prime via a Decoupled Upper-Band Three-Piece Mollifier

**Author:** Leonardo Arzeno ([ORCID 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Date:** December 22, 2026  
**Zenodo Preprint (v1.0.0):** [doi:10.5281/zenodo.25547815](https://doi.org/10.5281/zenodo.25547815) (Concept DOI: [10.5281/zenodo.25547814](https://doi.org/10.5281/zenodo.25547814))  
**GitHub Release:** [v1.0.0](https://github.com/LeonardoArzeno/upper-band-mollifier-nonvanishing-5-13/releases/tag/v1.0.0)  

## Main Result

For every sufficiently large prime $p$, we prove unconditionally that the proportion of primitive Dirichlet characters $\chi \bmod p$ with $L(\frac{1}{2}, \chi) \neq 0$ exceeds the standing record $\frac{5}{13} = 0.38461538\dots$ of Khan, Milićević, and Ngo (*Math. Z.* 2022):

| Mollifier | Lengths $(\theta_1, \theta_2, \theta_3)$ | Exact rational | Decimal |
| :--- | :---: | :---: | :---: |
| Khan–Milićević–Ngo (2022) | $(3/8, 1/4, -)$ | $5/13$ | `0.38461538` |
| Remark 1.3: 1-variable Bui $\psi_{\mathrm{B}}$ (linear $P_1,P_2,Q$) | $(3/8, 1/4, 3/8)$ | $15069/39179$ | `0.38461931` |
| **Theorem 1.1(i):** $\psi_{\mathrm{up}}$ (linear $P_1,P_2$, quadratic bell) | $(3/8, 1/4, 3/8)$ | **`82915/215567`** | **`0.38463680`** |
| **Theorem 1.1(ii):** $\psi_{\mathrm{up}}$ (quadratic $P_1$, quadratic bell) | $(3/8, 1/4, 3/8)$ | **`2393605/6223013`** | **`0.38463763`** |
| Remark 1.4: $\psi_{\mathrm{up}}$ (numerical variational ceiling) | $(3/8, 1/4, 3/8)$ | — | `0.38463869` |

## Key Ingredients

1. **Closing the Fixed-Modulus Problem of Čech–Matomäki (`arXiv:2501.12526`, §10):** Čech and Matomäki proved optimality in the balanced case and predicted that appending a Bui-type piece supported on $(p^{\theta_2}, p^{\theta_1}]$ should improve KMN22's $\frac{5}{13}$ if the fixed-modulus twisted cross moment $\Psi_{M_2,N}(p)$ could be evaluated without averaging over $q$. Proposition 4.2 resolves that error term unconditionally for fixed prime $p$ via the quartic Kloosterman method of KMN22 ($2\theta_3+\theta_2 < 1$, $4\theta_3+6\theta_2 < 3$).
2. **Decoupled Upper-Band Channel $\psi_{\mathrm{up}}$:** Restricting $\ell$ strictly to primes in $(p^{1/4+\eta}, p^{3/8-\eta}]$ with $s \le p^{3/8}/\ell < p^{1/8}$ removes all variance from the inactive range $\ell \le p^{1/4}$, forces $(\ell, s) = 1$ automatically, eliminates $N_1$ and $N_2$ identically, and increases the gain over $\frac{5}{13}$ relative to Bui's one-variable piece by $5.45\times$ for linear weights ($2.59\times$ at the smooth variational optima).
3. **Exact Rational Certification:** With the quadratic bell profile $f(u) = (u - \frac{1}{4})(\frac{3}{8} - u)$, every entry of the Gram matrix is an exact rational number in $\mathbb{Q}$, formally machine-verified in Lean 4.

## Repository Contents

- `paper/upper_band_mollifier_nonvanishing.tex` & `.pdf` — Complete manuscript.
- `scripts/verify_upper_band_nonvanishing.py` & `_output.txt` — SymPy rational verification, Gauss–Legendre variational optimization, exact character sums up to $p = 786{,}433$ ($393{,}215$ even characters), and exact finite-$p$ arithmetic Gram matrices up to $p = 10^{13} + 37$.
- `lean/UpperBandNonvanishing.lean` & `_compile.log` — Lean 4 formal certification (zero `sorry`, zero warnings, standard axioms only).
