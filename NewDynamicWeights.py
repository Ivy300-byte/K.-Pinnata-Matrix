import sympy as sp
import torch

_safe_pow = (
    lambda b, e: torch.pow(b, e)
    if isinstance(b, torch.Tensor) or isinstance(e, torch.Tensor)
    else b ** e
)


def build_substantiated_equations():
    names = (
        "gs_max Cg Wa Wi Ci Ca R Tl T0 Haj Hdj SvQ phi lam k2 Na h c_light "
        "Jmax0 Gamma0 Gamma1 Gamma2 Cx w t F T_K "
        "p_H p_malate p_K H_o H_i malate_o malate_i Cl_o Cl_i V_cyto dC6_dt "
        "v_rubisco_C v_PPDK v_PEPC Rd psi_x psi_50 a_ws gp_max c_as qw_max m_xylem "
        "J_var Vmax_cn S_prev Km_cn RB_prev f0_z M alpha_1 M_max"
    )
    v = dict(zip(names.split(), sp.symbols(names, real=True)))
    w = v["w"]

    # Page 4: Stomata / Transpiration (S/T)
    stomata = (
        v["gs_max"]
        * v["Cg"]
        * sp.sqrt(1 - (v["Ci"] / v["Ca"]) ** 2)
        * (v["Wa"] / v["Wi"])
    )

    # Page 5: Photorespiration (P) -> v_Rubisco_O
    photoresp = -12 * (
        v["V_cyto"] * v["dC6_dt"]
        - sp.Rational(1, 6) * v["v_rubisco_C"]
        - sp.Rational(1, 2) * v["v_PPDK"]
        + sp.Rational(29, 54) * v["v_PEPC"]
        + sp.Rational(1, 6) * v["Rd"]
    )

    # Page 6: Ion Balance (I) -> V_m
    ion_balance = (v["R"] * v["T_K"] / v["F"]) * sp.log(
        (v["p_H"] * v["H_o"] + v["p_malate"] * v["malate_o"] + v["p_K"] * v["Cl_o"])
        / (v["H_i"] * v["malate_i"] * v["Cl_i"])
    )

    # Page 6 (add-on): Ion-electrochemical gradient
    N = CoordSys3D('N')

    # (SymPy is case-sensitive, so lowercase 'z' and uppercase 'Z' stay separate)
    D, z, e, k_B, T = sp.symbols('D z e k_B T', positive=True)
    c = sp.Function('c')(N.x, N.y, N.z)

    x_vec = (sp.Function('x_1')(N.x, N.y, N.z) * N.i +
             sp.Function('x_2')(N.x, N.y, N.z) * N.j +
             sp.Function('x_3')(N.x, N.y, N.z) * N.k)

    y_vec = (sp.Function('y_1')(N.x, N.y, N.z) * N.i +
             sp.Function('y_2')(N.x, N.y, N.z) * N.j +
             sp.Function('y_3')(N.x, N.y, N.z) * N.k)

    Z_vec = (sp.Function('Z_1')(N.x, N.y, N.z) * N.i +
             sp.Function('Z_2')(N.x, N.y, N.z) * N.j +
             sp.Function('Z_3')(N.x, N.y, N.z) * N.k)

    ion_electrochemical_gradient = D * x_vec - c * y_vec + (D * z * e / (k_B * T)) * Z_vec
    expr = divergence(ion_electrochemical_gradient)

    # C/N Signaling (Updated)
    sigma_Nmax = (v["Vmax_cn"] * v["S_prev"] / (v["Km_cn"] + v["S_prev"])) * v["RB_prev"]
    f_c = (1 - v["f0_z"]) * (v["M"] / (v["alpha_1"] * v["M_max"] + v["M"]))
    cn_ratio = f_c / sigma_Nmax

    # Pages 10 & 16: Heating (T) & Sun/Shade plants
    j_max = (
        v["Jmax0"]
        * sp.exp((v["Haj"] / (v["R"] * v["T0"])) * (1 - v["T0"] / v["Tl"]))
        / (1 + sp.exp((v["SvQ"] * v["Tl"] - v["Hdj"]) / (v["R"] * v["Tl"])))
    )
    sun_shade = (v["phi"] * v["lam"] * v["k2"]) / (2 * v["Na"] * v["h"] * v["c_light"])
    g_star = v["Gamma0"] * (
        1 + v["Gamma1"] * (v["Tl"] - v["T0"]) + v["Gamma2"] * (v["Tl"] - v["T0"]) ** 2
    )
    heating = (sp.Min(j_max, sun_shade) / 4) * (
        (v["Cx"] - g_star) / (v["Cx"] + 2 * g_star)
    )

    # Page 13: Membrane Function (M) - Night & Day Influx Integrals
    integrand_M = (v["J_var"] / 4) * ((v["Cx"] - g_star) / (v["Cx"] + 2 * g_star))
    night_influx = sp.integrate(
        sp.integrate(integrand_M, (v["J_var"], 0, sun_shade)), (v["t"], 1, 12)
    )
    day_influx = sp.integrate(
        sp.integrate(integrand_M, (v["J_var"], sun_shade, 0)), (v["t"], 1, 12)
    )

    # Pages 14-16: Xylem Flow [X], Metabolic Inductions [MI], & Avoidance Strategies [AS]
    xylem = v["qw_max"] * (w ** v["m_xylem"])
    metabolic_inductions = v["gp_max"] * (1 + (v["psi_x"] / v["psi_50"]) ** v["a_ws"]) ** (-1)
    night_metabolic_stress = metabolic_inductions * night_influx
    day_metabolic_stress = metabolic_inductions * day_influx
    avoidance_strategies = (w - 1) / v["c_as"]

    eqs = {
        "stomata": stomata,
        "photoresp": photoresp,
        "ion_balance": ion_balance,
        "ion_electrochemical_gradient": ion_electrochemical_gradient
        "sigma_Nmax": sigma_Nmax,
        "f_c": f_c,
        "cn_ratio": cn_ratio,
        "heating": heating,
        "sun_shade": sun_shade,
        "membrane_night": night_influx,
        "membrane_day": day_influx,
        "xylem": xylem,
        "metabolic_inductions": metabolic_inductions,
        "night_metabolic_stress": night_metabolic_stress,
        "day_metabolic_stress": day_metabolic_stress,
        "avoidance_strategies": avoidance_strategies,
    }

    mods = [{"Min": torch.minimum, "pow": _safe_pow}, "torch"]
    return {
        k: (
            sp.lambdify(
                s := sorted(e.free_symbols, key=lambda x: x.name), e, modules=mods
            ),
            [x.name for x in s],
        )
        for k, e in eqs.items()
    }


def eval_equation(compiled_eqs, key, state_tensors):
    fn, args = compiled_eqs[key]
    return fn(*(state_tensors[n] for n in args))


if __name__ == "__main__":
    eqs = build_substantiated_equations()
    all_vars = sorted({n for _, args in eqs.values() for n in args})
    state = {n: torch.rand(1, requires_grad=True) + 0.5 for n in all_vars}
    state["Ca"] = state["Ci"] + 1.0  # ensure Ci < Ca for real sqrt
    state["f0_z"] = torch.tensor([0.2], requires_grad=True)  # keep f0(z) in [0, 1)

    for name in eqs:
        val = eval_equation(eqs, name, state)
        print(f"{name:24s}: {val.item():.6f}")
