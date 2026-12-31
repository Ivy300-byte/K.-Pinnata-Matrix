import sympy as sp
import torch

# ==============================================================================
# 1. SYMBOLIC DEFINITIONS FOR ALL VARIABLES & PARAMETERS (PAGES 1 - 11)
# ==============================================================================

# --- Page 1 & Page 7: Dynamical System, Vector Field & Sensitivities ---
t, x, y, z, w, wr = sp.symbols('t x y z w wr', real=True)
eps, alpha = sp.symbols('eps alpha', positive=True)
c1, c2, c3, c4, c5, c6, c7 = sp.symbols('c1 c2 c3 c4 c5 c6 c7', real=True)
Lk, Lt = sp.symbols('Lk Lt', positive=True)
C_ext, C_ext_prime = sp.symbols('C_ext C_ext_prime', real=True)
L_t, L_t_prime = sp.symbols('L_t L_t_prime', real=True)
T_t, f_y = sp.symbols('T_t f_y', real=True)

# --- Page 3: Stomata / Transpiration (S/T) ---
gs_max, Cg, Ci, Ca, Wa, Wi = sp.symbols('gs_max Cg Ci Ca Wa Wi', positive=True)

# --- Page 4: Photorespiration (P) ---
V_cyto, dC6_dt = sp.symbols('V_cyto dC6_dt', real=True)
v_Rubisco_C, v_PPDK, v_PEPC, Rd = sp.symbols('v_Rubisco_C v_PPDK v_PEPC Rd', real=True)

# --- Page 5: Ion Balance (I) & C/N Signalling ---
R_gas, T_abs, F_const, kB, ze = sp.symbols('R_gas T_abs F_const kB ze', positive=True)
H_o, H_i, Mal_o, Mal_i, Cl_o, Cl_i = sp.symbols('H_o H_i Mal_o Mal_i Cl_o Cl_i', positive=True)
D_diff, c_ion, v_vel, grad_phi, dA_dt = sp.symbols('D_diff c_ion v_vel grad_phi dA_dt', real=True)
sigma, V_max, Km, S_prev, RB_prev = sp.symbols('sigma V_max Km S_prev RB_prev', positive=True)
f0_z, M_mass, alpha_1, M_max = sp.symbols('f0_z M_mass alpha_1 M_max', positive=True)

# --- Page 6, 8, 11: Heating (T), Sun/Shade Plants & Membrane Function (M) ---
phi, cx, Tl, Gamma_star = sp.symbols('phi cx Tl Gamma_star', positive=True)
J_max0, HaJ, HdJ, Sr, T0 = sp.symbols('J_max0 HaJ HdJ Sr T0', positive=True)
lam, k2, Na, h_planck, c_light, J_var = sp.symbols('lam k2 Na h_planck c_light J_var', positive=True)

# --- Page 9, 10, 11: Xylem Flow [X], Metabolic Inductions [MI], Avoidance [AS] ---
qw_max, m_exp = sp.symbols('qw_max m_exp', positive=True)
qp_max, psi_x, psi_50, a_exp = sp.symbols('qp_max psi_x psi_50 a_exp', real=True)
nu_exp, c_avoid = sp.symbols('nu_exp c_avoid', positive=True)


# ==============================================================================
# 2. SYMBOLIC EQUATIONS (SYMPY)
# ==============================================================================

# --- PAGE 1: Non-Conservative Vector Field & Coupled ODEs ---
u3_expr = (c7 * Lk / (Lt + Lk)) * (wr / (w + wr))

# z = eps * w_dot
z_eq = -(c3 * w / x - c4 * x) + (c5 * ((C_ext - w) / sp.exp(alpha * w)) - c6 * L_t * w + u3_expr)
w_dot_eq = z_eq / eps

# x = eps * x_dot
x_eq = -(c1 * x - c2 * f_y * T_t * w) + (c3 * (w / x) - c4 * x)
x_dot_eq = x_eq / eps

# y = y_dot
y_eq = c1 * x - c2 * f_y * T_t * w
y_dot_eq = y_eq

# Vector Field F(x, y, z) = [x, y, z]
F_vec_eq = sp.Matrix([x_eq, y_eq, z_eq])


# --- PAGE 3: Stomata / Transpiration (S/T) ---
gs_eq = gs_max * Cg * sp.sqrt(1 - (Ci / Ca)**2) * (Wa / Wi)

# Component decomposition on Page 3: x = gs_max, y = Cg, z = sqrt(1 - (Ci/Ca)^2)*(Wa/Wi)
gs_x_comp = gs_max
gs_y_comp = Cg
gs_z_comp = sp.sqrt(1 - (Ci / Ca)**2) * (Wa / Wi)


# --- PAGE 4: Photorespiration (P) ---
# Cytosolic C6 rate of change
dC6_dt_eq = (
    sp.Rational(1, 6) * v_Rubisco_C
    + sp.Rational(1, 2) * v_PPDK
    - sp.Rational(1, 2) * v_PEPC
    - sp.Rational(1, 27) * v_PEPC
    - sp.Rational(1, 6) * Rd
    - sp.Rational(1, 12) * v_Rubisco_O
) / V_cyto

# Solved for v_Rubisco_O (with -1/2 - 1/27 = -29/54)
v_Rubisco_O_eq = -12 * (
    V_cyto * dC6_dt
    - sp.Rational(1, 6) * v_Rubisco_C
    - sp.Rational(1, 2) * v_PPDK
    + sp.Rational(29, 54) * v_PEPC
    + sp.Rational(1, 6) * Rd
)


# --- PAGE 5: Ion Balance (I) & C/N Signalling ---
# Membrane potential Vm
Vm_eq = (R_gas * T_abs / F_const) * sp.log((H_o + Mal_o + Cl_o) / (H_i + Mal_i + Cl_i))

# Electro-diffusion flux inside divergence: D*x - c*y + (D*z_e / (kB*T)) * Z
# where x = grad(c), y = v, Z = c * (grad(phi) + dA/dt)
nernst_planck_flux_eq = D_diff * x - c_ion * y + (D_diff * ze / (kB * T_abs)) * c_ion * (grad_phi + dA_dt)

# Nitrogen uptake & C/N ratio
sigma_Nmax_eq = (V_max * S_prev / (Km + S_prev)) * RB_prev
fc_zM_eq = (1 - f0_z) * (M_mass / (alpha_1 * M_max + M_mass))
CN_ratio_eq = fc_zM_eq / sigma_Nmax_eq


# --- PAGE 6 & PAGE 11: Heating (T) & Sun/Shade Plants ---
J_max_Tl_eq = J_max0 * sp.exp((HaJ / (R_gas * T0)) * (1 - T0 / Tl)) / (1 + sp.exp((Sr * Tl - HdJ) / (R_gas * Tl)))
J0_phi_eq = (phi * lam * k2) / (2 * Na * h_planck * c_light)

# Smooth min(J_max(Tl), J0(phi)) for PyTorch autograd compatibility
J_phi_Tl_eq = -sp.log(sp.exp(-J_max_Tl_eq) + sp.exp(-J0_phi_eq))
Ag_eq = (J_phi_Tl_eq / 4) * ((cx - Gamma_star) / (cx + 2 * Gamma_star))


# --- PAGE 7: Partial Derivatives & Full Slope ---
du3_dLk_eq = sp.diff(u3_expr, Lk)
du3_dLt_eq = sp.diff(u3_expr, Lt)

full_slope_eq = (
    -1 / sp.exp(alpha * w)
    + (alpha * w) / sp.exp(alpha * w)
    - c6 * L_t
    + (c7 * Lk / (Lt + Lk)) * ((-wr - wr**2) / (w + wr)**2)
    - ((c7 * Lk * w - c7 * Lk * wr**2) / ((Lt + Lk) * (w + wr)**2))
    + (C_ext_prime / sp.exp(alpha * w))
    - c6 * w * L_t_prime
    + c7 * (wr / (w + wr))
    - (c7 * Lk / Lt**2) * (wr / (w + wr))
)


# --- PAGE 8: Membrane Function (M) Diurnal Double Integrals ---
integrand_M = (J_var / 4) * ((cx - Gamma_star) / (cx + 2 * Gamma_star))

# Night Influx: t from 1 to 12, J from 0 to J0(phi)
night_influx_eq = sp.integrate(sp.integrate(integrand_M, (J_var, 0, J0_phi_eq)), (t, 1, 12))

# Day Influx: t from 1 to 12, J from J0(phi) to 0
day_influx_eq = sp.integrate(sp.integrate(integrand_M, (J_var, J0_phi_eq, 0)), (t, 1, 12))


# --- PAGE 9, 10, 11: Xylem Flow [X], Metabolic Inductions [MI], Avoidance [AS] ---
# Page 9: Xylem Flow
qw_eq = qw_max * (w ** m_exp)

# Page 9: Metabolic Inductions
qp_eq = qp_max * (1 + (psi_x / psi_50) ** a_exp) ** (-1)

# Page 10: Night & Day Metabolic Function Compounded by Water Stress Forces
night_metabolic_stress_eq = qp_eq * night_influx_eq
day_metabolic_stress_eq = qp_eq * day_influx_eq

# Page 11: Avoidance Strategies
psi_w_eq = (w ** nu_exp - 1) / c_avoid


# ==============================================================================
# 3. COMPILE ALL SYMPY EQUATIONS INTO VECTORIZED PYTORCH FUNCTIONS
# ==============================================================================

def to_torch(expr):
    """Automatically extracts free symbols in sorted order and compiles to PyTorch."""
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    fn = sp.lambdify(syms, expr, modules="torch")
    return fn, [s.name for s in syms]

torch_equations = {
    # Page 1
    "w_dot": to_torch(w_dot_eq),
    "x_dot": to_torch(x_dot_eq),
    "y_dot": to_torch(y_dot_eq),
    # Page 3
    "gs": to_torch(gs_eq),
    # Page 4
    "dC6_dt": to_torch(dC6_dt_eq),
    "v_Rubisco_O": to_torch(v_Rubisco_O_eq),
    # Page 5
    "Vm": to_torch(Vm_eq),
    "nernst_planck_flux": to_torch(nernst_planck_flux_eq),
    "sigma_Nmax": to_torch(sigma_Nmax_eq),
    "fc_zM": to_torch(fc_zM_eq),
    "CN_ratio": to_torch(CN_ratio_eq),
    # Page 6 & 11
    "J_max_Tl": to_torch(J_max_Tl_eq),
    "J0_phi": to_torch(J0_phi_eq),
    "Ag": to_torch(Ag_eq),
    # Page 7
    "du3_dLk": to_torch(du3_dLk_eq),
    "du3_dLt": to_torch(du3_dLt_eq),
    "full_slope": to_torch(full_slope_eq),
    # Page 8
    "night_influx": to_torch(night_influx_eq),
    "day_influx": to_torch(day_influx_eq),
    # Page 9, 10, 11
    "qw": to_torch(qw_eq),
    "qp": to_torch(qp_eq),
    "night_metabolic_stress": to_torch(night_metabolic_stress_eq),
    "day_metabolic_stress": to_torch(day_metabolic_stress_eq),
    "psi_w": to_torch(psi_w_eq),
}

# ==============================================================================
# 4. EXAMPLE EVALUATION WITH PYTORCH TENSORS
# ==============================================================================

# Print exact required argument order for every compiled PyTorch equation
for name, (fn, arg_names) in torch_equations.items():
    print(f"{name}({', '.join(arg_names)})")
