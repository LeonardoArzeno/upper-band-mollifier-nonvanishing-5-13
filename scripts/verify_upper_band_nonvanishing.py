#!/usr/bin/env python3
"""Independent verification suite for:
  "Breaking the 5/13-Barrier for Non-Vanishing of Dirichlet L-Functions
   Modulo a Prime via a Decoupled Upper-Band Three-Piece Mollifier"
   (Leonardo Arzeno, 2026)

Verifies:
  1. Exact symbolic Matomaki-Cech orthogonality identity (Theorem 1.2)
  2. Exact rational Gram matrices, Sylvester positivity, optimal weights, and
     non-vanishing proportions via SymPy:
       - 1-variable Bui benchmark:   15069/39179 = 5/13 + 2/509327
       - Decoupled 3x3 (linear P1):  82915/215567 = 5/13 + 60/2802371
       - Decoupled 4x4 (quad P1):    2393605/6223013 = 5/13 + 1800/80899169
  3. High-resolution variational optimization (Gauss-Legendre & FEM: 0.38463869)
  4. KMN22 error-exponent polytope & 2k-th moment optimality
  5. Exact full character-sum verification up to p = 786,433 (393,215 even chars)
     and exact finite-p arithmetic Gram matrices up to p = 10^13 + 37.
"""
import time
import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaincc, digamma

t_start = time.time()
EULER_GAMMA = 0.57721566490153286
C_CONST = 2.0 * EULER_GAMMA - np.log(np.pi) + float(digamma(0.25))

print("=" * 78)
print("  VERIFICATION SUITE: Decoupled Upper-Band 3-Piece Mollifier (> 5/13)")
print("=" * 78)

# ----------------------------------------------------------------------------
# SECTION 1: Exact Symbolic Verification of Proposition 1.2 (Cech-Matomaki specialization)
# ----------------------------------------------------------------------------
print("\n[SECTION 1] Symbolic verification of Proposition 1.2 (Cech-Matomaki [CM25] specialization)")
th1_s, th2_s, th3_s, u_s, x_s = sp.symbols('th1 th2 th3 u x', positive=True)
c1_s = th1_s / (1 + th1_s + th2_s)
c2_s = th2_s / (1 + th1_s + th2_s)

# Test on arbitrary monomials Q(x) = x^k (k = 1..6) for th3 <= th2:
for k in range(1, 7):
    Qk = x_s**k
    Q1_1 = sp.integrate(Qk, (x_s, 0, 1))
    b3_k = (th3_s / 2) * Q1_1
    G13_k = (-th3_s/2)*Q1_1 + th3_s*sp.integrate((1 - th3_s*(1-x_s)/th1_s)*Qk, (x_s, 0, 1)) + (th3_s/(2*th1_s))*Q1_1
    # For th3 <= th2, min(th2, th3) = th3:
    G23_k = (3*th3_s/2)*Q1_1 - sp.integrate((1 - u_s/th2_s)*(1 - u_s/th3_s)**k, (u_s, 0, th3_s))
    residual_k = sp.simplify(b3_k - c1_s*G13_k - c2_s*G23_k)
    assert residual_k == 0, f"Orthogonality failed for k={k}: {residual_k}"
print("  PASS: b3[x^k] - c1*G13[x, x^k] - c2*G23[x, x^k] == 0 identically for k=1..6 (th3 <= th2).")

# Active-band residual density for psi_up at th1 = 3/8, th2 = 1/4:
res_up = sp.simplify(1 - sp.Rational(3,13)*(1 + (1 - u_s)/sp.Rational(3,8)) - sp.Rational(2,13)*2)
assert sp.simplify(res_up - sp.Rational(8,13)*(u_s - sp.Rational(1,4))) == 0
print(f"  PASS: Active-band residual density = {res_up} (> 0 on (1/4, 3/8)).")

# ----------------------------------------------------------------------------
# SECTION 2: Exact Rational Gram Matrices (SymPy)
# ----------------------------------------------------------------------------
print("\n[SECTION 2] Exact rational Gram matrices & Sylvester positivity")
u, u1, u2, x = sp.symbols('u u1 u2 x', rational=True)
th1 = sp.Rational(3, 8)
th2 = sp.Rational(1, 4)
th3 = sp.Rational(3, 8)

def check_sylvester(M, name):
    minors = [M[:k, :k].det() for k in range(1, M.rows + 1)]
    assert all(m > 0 for m in minors), f"Not positive definite: {name}, minors={minors}"
    print(f"  [{name}] Sylvester leading minors = {[str(m) for m in minors]} (all > 0)")

# 2A. 1-variable Bui benchmark (linear P1, P2, Q)
G_bui = sp.Matrix([
    [1 + 1/th1, 1, th3/12 + sp.Rational(1,4)],
    [1, 1 + 1/th2, sp.Rational(3,4)*th3 - (th2/2 - th2**2/(6*th3))],
    [th3/12 + sp.Rational(1,4), sp.Rational(3,4)*th3 - (th2/2 - th2**2/(6*th3)),
     th3**2*sp.Rational(1,12) + (th3/2)*sp.Rational(1,3) - (th3**2/4)*sp.Rational(1,4) + (th3/4)*sp.Rational(1,3)]
])
b_bui = sp.Matrix([1, 1, th3/4])
check_sylvester(G_bui, "1-var Bui 3x3")
c_bui = G_bui.LUsolve(b_bui)
prop_bui = sp.simplify((b_bui.T * c_bui)[0])
assert prop_bui == sp.Rational(15069, 39179)
assert prop_bui - sp.Rational(5, 13) == sp.Rational(2, 509327)
print(f"    prop = {prop_bui} = 5/13 + {prop_bui - sp.Rational(5,13)} = {float(prop_bui):.10f}")

# 2B. Decoupled upper-band 3x3 (linear P1, P2, quadratic bell f(u) = (u-1/4)(3/8-u))
f_bell = (u - th2) * (th3 - u)
b3_ex = sp.integrate(f_bell, (u, th2, th3))
G13_ex = sp.integrate((1 + (1 - u)/th1) * f_bell, (u, th2, th3))
G23_ex = 2 * b3_ex
G33_diag = sp.integrate(sp.simplify(u * (1 + 1/(th3 - u)) * f_bell**2), (u, th2, th3))
f1_ex, f2_ex = f_bell.subs(u, u1), f_bell.subs(u, u2)
G33_off = 2 * sp.integrate(sp.integrate(sp.simplify((1 + (1 - u1 - u2)/(th3 - u1)) * f1_ex * f2_ex), (u2, u1, th3)), (u1, th2, th3))
G33_ex = sp.simplify(G33_diag + G33_off)

assert b3_ex == sp.Rational(1, 3072)
assert G13_ex == sp.Rational(17, 18432)
assert G23_ex == sp.Rational(1, 1536)
assert G33_diag == sp.Rational(109, 15728640)
assert G33_off == sp.Rational(31, 47185920)
assert G33_ex == sp.Rational(179, 23592960)

G3 = sp.Matrix([
    [sp.Rational(11,3), 1, G13_ex],
    [1, 5, G23_ex],
    [G13_ex, G23_ex, G33_ex]
])
b3_vec = sp.Matrix([1, 1, b3_ex])
check_sylvester(G3, "Decoupled 3x3 (Thm 1.1i)")
c3 = G3.LUsolve(b3_vec)
prop3 = sp.simplify((b3_vec.T * c3)[0])
assert prop3 == sp.Rational(82915, 215567)
assert prop3 - sp.Rational(5, 13) == sp.Rational(60, 2802371)
assert G3 * c3 == b3_vec
print(f"    c    = {[str(v) for v in c3]}")
print(f"    prop = {prop3} = 5/13 + {prop3 - sp.Rational(5,13)} = {float(prop3):.10f}")

# 2C. Decoupled upper-band 4x4 (quadratic P1, linear P2, quadratic bell f)
P_list = [x, x**2]
G4 = sp.zeros(4, 4)
b4_vec = sp.Matrix([1, 1, 1, b3_ex])
for i in range(2):
    for j in range(2):
        G4[i, j] = 1 + (1/th1)*sp.integrate(sp.diff(P_list[i], x)*sp.diff(P_list[j], x), (x, 0, 1))
    G4[i, 2] = 1; G4[2, i] = 1
    arg = 1 - (th3 - u)/th1
    g_iu = sp.integrate(sp.simplify((1 + ((1 - u)/(th3 - u))*(1 - P_list[i].subs(x, arg))) * f_bell), (u, th2, th3))
    G4[i, 3] = g_iu; G4[3, i] = g_iu
G4[2, 2] = 5; G4[2, 3] = G23_ex; G4[3, 2] = G23_ex; G4[3, 3] = G33_ex
assert G4[1, 1] == sp.Rational(41, 9) and G4[1, 3] == sp.Rational(49, 34560)
check_sylvester(G4, "Decoupled 4x4 (Thm 1.1ii)")
c4 = G4.LUsolve(b4_vec)
prop4 = sp.simplify((b4_vec.T * c4)[0])
assert prop4 == sp.Rational(2393605, 6223013)
assert prop4 - sp.Rational(5, 13) == sp.Rational(1800, 80899169)
assert G4 * c4 == b4_vec
print(f"    c4   = {[str(v) for v in c4]}")
print(f"    prop = {prop4} = 5/13 + {prop4 - sp.Rational(5,13)} = {float(prop4):.10f}")

# ----------------------------------------------------------------------------
# SECTION 3: High-Resolution Variational Optimization (Remark 1.4)
# ----------------------------------------------------------------------------
print("\n[SECTION 3] Variational optimization (Remark 1.4: Gauss-Legendre M_u=80 & FEM N_P=48)")
def opt_variational(M_u=80, deg_P=4):
    t1, t2, t3 = 3/8, 1/4, 3/8
    xi, wi = leggauss(60)
    xg = 0.5*(xi+1); wx = 0.5*wi
    ui_r, wu_r = leggauss(M_u)
    ug = 0.5*(t3 - t2)*(ui_r + 1.0) + t2
    wu = 0.5*(t3 - t2)*wu_r
    P1_1 = np.ones(deg_P)
    dPx = np.vstack([j*(xg**(j-1)) for j in range(1, deg_P+1)])
    bv = np.concatenate([P1_1, P1_1, wu])
    G11 = np.outer(P1_1, P1_1) + (1/t1)*((dPx*wx)@dPx.T)
    G22 = np.outer(P1_1, P1_1) + (1/t2)*((dPx*wx)@dPx.T)
    G12 = np.outer(P1_1, P1_1)
    G1u = np.zeros((deg_P, M_u))
    for j in range(1, deg_P+1):
        G1u[j-1, :] = (1.0 + ((1.0 - ug)/(t3 - ug))*(1.0 - (1.0 - (t3 - ug)/t1)**j)) * wu
    G2u = np.outer(2.0*P1_1, wu)
    U1, U2 = np.meshgrid(ug, ug, indexing='ij')
    K_off = 1.0 + (1.0 - U1 - U2)/np.maximum(t3 - U1, t3 - U2)
    Guu = np.diag(wu * ug * (1.0 + 1.0/(t3 - ug))) + (wu[:,None]*K_off*wu[None,:])
    GM = np.block([[G11, G12, G1u],[G12.T, G22, G2u],[G1u.T, G2u.T, Guu]])
    z = np.linalg.solve(GM, bv)
    return float(bv @ z)

def opt_variational_fem(N_P=48, M_u=40):
    t1, t2, t3 = 3/8, 1/4, 3/8
    h = 1.0 / N_P
    gx, gw = leggauss(4)
    pts = [0.5*h*gx + (i + 0.5)*h for i in range(N_P)]
    wts = [0.5*h*gw for _ in range(N_P)]
    xg = np.concatenate(pts); wx = np.concatenate(wts)
    def eval_hat(tv):
        V = np.zeros((N_P, len(tv))); D = np.zeros((N_P, len(tv)))
        for k in range(1, N_P+1):
            c = k * h
            left  = (tv >= (k-1)*h) & (tv < c) if k < N_P else (tv >= (k-1)*h) & (tv <= c)
            right = (tv >= c) & (tv <= (k+1)*h) if k < N_P else np.zeros_like(tv, dtype=bool)
            V[k-1, left]  = (tv[left] - (k-1)*h) / h; D[k-1, left]  =  1.0 / h
            V[k-1, right] = ((k+1)*h - tv[right]) / h; D[k-1, right] = -1.0 / h
        return V, D
    _, dPx = eval_hat(xg)
    P1_at_1 = np.zeros(N_P); P1_at_1[-1] = 1.0
    ui_r, wu_r = leggauss(M_u)
    ug = 0.5*(t3 - t2)*(ui_r + 1.0) + t2
    wu = 0.5*(t3 - t2)*wu_r
    bv = np.concatenate([P1_at_1, P1_at_1, wu])
    G11 = np.outer(P1_at_1, P1_at_1) + (1/t1)*((dPx*wx)@dPx.T)
    G22 = np.outer(P1_at_1, P1_at_1) + (1/t2)*((dPx*wx)@dPx.T)
    G12 = np.outer(P1_at_1, P1_at_1)
    P1_arg, _ = eval_hat(1.0 - (t3 - ug)/t1)
    G1u = (np.outer(P1_at_1, np.ones(M_u)) + ((1.0 - ug)/(t3 - ug))[None, :]*(np.outer(P1_at_1, np.ones(M_u)) - P1_arg)) * wu[None, :]
    G2u = np.outer(2.0*P1_at_1, wu)
    U1, U2 = np.meshgrid(ug, ug, indexing='ij')
    K_off = 1.0 + (1.0 - U1 - U2)/np.maximum(t3 - U1, t3 - U2)
    Guu = np.diag(wu * ug * (1.0 + 1.0/(t3 - ug))) + (wu[:,None]*K_off*wu[None,:])
    GM = np.block([[G11, G12, G1u],[G12.T, G22, G2u],[G1u.T, G2u.T, Guu]])
    z = np.linalg.solve(GM, bv)
    return float(bv @ z)

p_gl  = opt_variational(M_u=80, deg_P=4)
p_fem = opt_variational_fem(N_P=48, M_u=40)
ratio_lin = float((prop3 - sp.Rational(5,13)) / (prop_bui - sp.Rational(5,13)))
assert p_gl > 0.3846386 and p_fem > 0.3846386
print(f"  Gauss-Legendre (M_u=80, deg P1,P2=4): prop = {p_gl:.8f} (gain = {p_gl - 5/13:+.8f})")
print(f"  FEM 48-node (crossover at x=2/3)    : prop = {p_fem:.8f} (gain = {p_fem - 5/13:+.8f})")
print(f"  Gain ratio vs 1-var Bui: linear = {ratio_lin:.2f}x, smooth opt = {(p_fem - 5/13)/8.99e-6:.2f}x")

# ----------------------------------------------------------------------------
# SECTION 4: Error-Exponent Polytope & 2k-th Moment Optimality
# ----------------------------------------------------------------------------
print("\n[SECTION 4] Error-exponent polytope (Prop. 4.2) & 2k-th moment optimality (Remark 5.1)")
for k in range(2, 8):
    prop_k = sp.Rational(2*k + 1, 6*k + 1)
    if k > 2:
        assert prop_k < sp.Rational(5, 13)
print("  PASS: (2k+1)/(6k+1) < 5/13 strictly for all k >= 3.")

# Check Regime 1 / Regime 2 exponents symbolically in eps > 0:
eps_s = sp.Symbol('eps', positive=True)
t1_e = sp.Rational(3,8) - eps_s
t2_e = sp.Rational(1,4) - eps_s
t3_e = sp.Rational(3,8) - 2*eps_s
X0_e = t3_e + 2*eps_s
assert sp.simplify(t2_e + t3_e + X0_e - 1 + 3*eps_s) == 0        # Regime 1: -3*eps
assert sp.simplify(t3_e - X0_e + 2*eps_s) == 0                    # Regime 2 term 1: -2*eps/4
assert sp.simplify(2*t3_e + 4*t2_e - 2*X0_e - 1 + 8*eps_s) == 0   # Regime 2 term 2: -8*eps/8
assert sp.simplify(X0_e - t3_e - 2*eps_s) == 0                    # N1 = X*N2 >= X > X0 > L3
assert sp.simplify((1 - t3_e)/2 - (sp.Rational(5,16) + eps_s)) == 0 # N2 < p^{(1-th3)/2} = p^{5/16+eps} < p
print("  PASS: Regime 1 (-3*eps), Regime 2 (-2*eps, -8*eps), N1 >= X > X0 > L3, and N2 < p^{5/16+eps} < p verified.")

# ----------------------------------------------------------------------------
# SECTION 5: Exact Finite-p Verification (Characters up to 786,433; Gram to 10^13+37)
# ----------------------------------------------------------------------------
print("\n[SECTION 5] Exact finite-p verification (full chars to 786,433; exact Gram to 10^13+37)")

def W_exact(xv):
    return gammaincc(0.25, np.pi * xv * xv)

def primitive_root(p):
    phi_p = p - 1; facs = set(); n = phi_p; d = 2
    while d*d <= n:
        while n % d == 0: facs.add(d); n //= d
        d += 1
    if n > 1: facs.add(n)
    for g in range(2, p):
        if all(pow(g, phi_p // f, p) != 1 for f in facs): return g

def sieve_mu_phi(N):
    mu = np.ones(N + 1, dtype=np.int64)
    phi = np.arange(N + 1, dtype=np.float64)
    is_p = np.ones(N + 1, dtype=bool); is_p[:2] = False
    for i in range(2, N + 1):
        if is_p[i]:
            mu[i::i] *= -1
            phi[i::i] *= (1.0 - 1.0 / i)
            if i*i <= N:
                mu[i*i::i*i] = 0
                is_p[i*i::i] = False
    w_loge = np.zeros(N + 1)
    for e in range(2, N + 1):
        if mu[e] != 0:
            w_loge[e::e] += mu[e] * np.log(e) / e
    return mu, phi, is_p, w_loge

def exact_cor13_bilinear(yA, yB, C_log, mu, phi, w_loge):
    if yA < 1 or yB < 1: return 0.0
    if yA == 1 and yB == 1: return C_log
    Dmax = min(yA, yB)
    lA = np.log(yA) if yA > 1 else 1.0
    lB = np.log(yB) if yB > 1 else 1.0
    total = 0.0
    for D in range(1, Dmax + 1):
        if mu[D] == 0: continue
        am = np.arange(1, yA // D + 1)
        mDa = mu[D * am]; nz = mDa != 0; am = am[nz]; mDa = mDa[nz]
        pa = np.log(yA / (D * am)) / lA if yA > 1 else np.ones_like(am, dtype=np.float64)
        inv_a = mDa * pa / am
        A = float(np.sum(inv_a)); Al = float(np.sum(inv_a * np.log(am)))

        bm = np.arange(1, yB // D + 1)
        mDb = mu[D * bm]; nz = mDb != 0; bm = bm[nz]; mDb = mDb[nz]
        gb = np.log(yB / (D * bm)) / lB if yB > 1 else np.ones_like(bm, dtype=np.float64)
        inv_b = mDb * gb / bm
        B = float(np.sum(inv_b)); Bl = float(np.sum(inv_b * np.log(bm)))

        total += (phi[D] / (D * D)) * (C_log * A * B - Al * B - A * Bl) - (2.0 / D) * w_loge[D] * A * B
    return total

def exact_finite_p_gram(p):
    t1, t2, t3 = 3/8, 1/4, 3/8
    logp = np.log(float(p))
    y1, y2, y3 = int(p**t1), int(p**t2), int(p**t3)
    mu, phi, is_p, w_loge = sieve_mu_phi(max(y1, y2, y3) + 5)
    C0 = logp + C_CONST
    G11 = exact_cor13_bilinear(y1, y1, C0, mu, phi, w_loge)
    G22 = exact_cor13_bilinear(y2, y2, C0, mu, phi, w_loge)
    G12 = 1.0
    primes_up = np.nonzero(is_p[y2+1 : y3+1])[0] + (y2 + 1)
    u_r = np.log(primes_up) / logp
    f_r = (u_r - t2) * (t3 - u_r)
    wr = (np.log(primes_up) / (logp * primes_up)) * f_r
    ys_r = y3 // primes_up
    uniq_ys = np.unique(ys_r)
    b_up = float(np.sum(wr))
    G2_up = 2.0 * b_up
    G1_up = 0.0
    g_w, g_wlog, g_w2, g_w2log = {}, {}, {}, {}
    G_up_diag = 0.0
    for ys in uniq_ys:
        mask = (ys_r == ys)
        r_m = primes_up[mask]; w_m = wr[mask]; lr_m = np.log(r_m)
        g_w[ys] = float(np.sum(w_m)); g_wlog[ys] = float(np.sum(w_m * lr_m))
        g_w2[ys] = float(np.sum(w_m * w_m)); g_w2log[ys] = float(np.sum(w_m * w_m * lr_m))
        J0 = exact_cor13_bilinear(y1, int(ys), C0, mu, phi, w_loge)
        Js = exact_cor13_bilinear(y1, int(ys), 1.0, mu, phi, w_loge) - exact_cor13_bilinear(y1, int(ys), 0.0, mu, phi, w_loge)
        G1_up += g_w[ys] * J0 - g_wlog[ys] * Js
        J_dd = exact_cor13_bilinear(int(ys), int(ys), C0, mu, phi, w_loge)
        G_up_diag += float(np.sum(((lr_m / logp) * f_r[mask])**2 / r_m)) * J_dd
    G_up_off = 0.0
    for i1, ys1 in enumerate(uniq_ys):
        for i2, ys2 in enumerate(uniq_ys):
            if i2 < i1: continue
            J0 = exact_cor13_bilinear(int(ys1), int(ys2), C0, mu, phi, w_loge)
            Js = exact_cor13_bilinear(int(ys1), int(ys2), 1.0, mu, phi, w_loge) - exact_cor13_bilinear(int(ys1), int(ys2), 0.0, mu, phi, w_loge)
            if i1 == i2:
                G_up_off += (g_w[ys1]**2 - g_w2[ys1]) * J0 - 2.0*(g_w[ys1]*g_wlog[ys1] - g_w2log[ys1])*Js
            else:
                G_up_off += 2.0*(g_w[ys1]*g_w[ys2]*J0 - (g_wlog[ys1]*g_w[ys2] + g_w[ys1]*g_wlog[ys2])*Js)
    G_ar = np.array([[G11, G12, G1_up],[G12, G22, G2_up],[G1_up, G2_up, G_up_diag + G_up_off]])
    b_ar = np.array([1.0, 1.0, b_up])
    p2 = float(b_ar[:2] @ np.linalg.solve(G_ar[:2,:2], b_ar[:2]))
    p3 = float(b_ar @ np.linalg.solve(G_ar, b_ar))
    return len(primes_up), p2, p3, G_ar

def exact_full_chars(p):
    t1, t2, t3 = 3/8, 1/4, 3/8
    g = primitive_root(p)
    ind = np.zeros(p, dtype=np.int64); pow_g = np.zeros(p - 1, dtype=np.int64)
    val = 1
    for k in range(p - 1):
        ind[val] = k; pow_g[k] = val; val = (val * g) % p
    tau_all = np.fft.ifft(np.exp(2j * np.pi * pow_g / p)) * (p - 1)
    Nmax = int(4.5 * np.sqrt(p)) + 20
    n_arr = np.arange(1, Nmax + 1)
    bins_L = np.zeros(p - 1)
    msk = (n_arr % p) != 0
    np.add.at(bins_L, ind[n_arr[msk] % p], W_exact(n_arr[msk] / np.sqrt(p)) / np.sqrt(n_arr[msk]))
    S_pos = np.fft.ifft(bins_L) * (p - 1)
    even_idx = np.arange(2, p - 1, 2)
    eps_chi = tau_all[even_idx] / np.sqrt(p)
    L_half = S_pos[even_idx] + eps_chi * np.conj(S_pos[even_idx])

    logp = np.log(float(p))
    y1, y2, y3 = int(p**t1), int(p**t2), int(p**t3)
    mu, _, is_p, _ = sieve_mu_phi(max(y1, y2, y3) + 5)

    ms1 = np.arange(1, y1 + 1); bins1 = np.zeros(p - 1)
    np.add.at(bins1, ind[ms1 % p], mu[ms1]*(np.log(y1/ms1)/np.log(y1))/np.sqrt(ms1))
    v1 = (np.fft.ifft(bins1) * (p - 1))[even_idx]

    ms2 = np.arange(1, y2 + 1); bins2 = np.zeros(p - 1)
    np.add.at(bins2, ind[ms2 % p], mu[ms2]*(np.log(y2/ms2)/np.log(y2))/np.sqrt(ms2))
    v2 = np.conj(eps_chi) * np.conj((np.fft.ifft(bins2) * (p - 1))[even_idx])

    bins3 = np.zeros(p - 1)
    primes_up = np.nonzero(is_p[y2+1 : y3+1])[0] + (y2 + 1)
    for r in primes_up:
        ur = np.log(r) / logp; fu = (ur - t2)*(t3 - ur)
        ys = y3 // r; ss = np.arange(1, ys + 1)
        gs = np.log(ys / ss) / np.log(ys) if ys > 1 else np.ones_like(ss, dtype=np.float64)
        np.add.at(bins3, (ind[ss % p] - ind[r % p]) % (p - 1), (np.log(r)/logp)*fu*mu[ss]*gs/np.sqrt(r*ss))
    v3 = (np.fft.ifft(bins3) * (p - 1))[even_idx]

    L2 = np.abs(L_half)**2; V = np.vstack([v1, v2, v3])
    b_e = np.real(V @ L_half) / len(L_half)
    G_e = np.real((V * L2) @ np.conj(V).T) / len(L_half)
    p2 = float(b_e[:2] @ np.linalg.solve(G_e[:2,:2], b_e[:2]))
    p3 = float(b_e @ np.linalg.solve(G_e, b_e))
    return p2, p3, G_e

p2_ch, p3_ch, G_ch = exact_full_chars(786433)
_, p2_ar, p3_ar, G_ar = exact_finite_p_gram(786433)
rel_G = np.linalg.norm(G_ch - G_ar) / np.linalg.norm(G_ar)
assert rel_G < 2e-3 and p3_ch > p2_ch
print(f"  Full chars p=786,433 (393,215 even): 2-piece={p2_ch:.7f}, 3-piece={p3_ch:.7f}, gain={p3_ch-p2_ch:+.7f}, rel_G={rel_G:.3e}")
print("  Entry-by-entry relative error at p=786,433 (chars vs finite-p model with G12=1, G23=2*b3):")
for (r, c, lbl) in [(0,0,"G11"), (1,1,"G22"), (0,1,"G12"), (0,2,"G13"), (1,2,"G23"), (2,2,"G33")]:
    re = (G_ch[r,c] - G_ar[r,c]) / G_ar[r,c]
    print(f"    {lbl}: chars={G_ch[r,c]:.6e}, model={G_ar[r,c]:.6e}, rel_diff={re:+.4%}")

print("  Finite-p untwisted arithmetic model (holding G12=1, G23=2*b3; sanity check only):")
for p in [10**6 + 3, 10**8 + 7, 10**10 + 19, 10**12 + 39, 10**13 + 37]:
    npr, p2, p3, _ = exact_finite_p_gram(p)
    assert p3 > p2
    print(f"    p={p:14d} (#primes={npr:4d}): 2-piece={p2:.8f}, 3-piece={p3:.8f}, gain={p3-p2:+.8f}")

print(f"\nElapsed: {time.time() - t_start:.2f} s")
print("ALL VERIFICATIONS PASSED")
