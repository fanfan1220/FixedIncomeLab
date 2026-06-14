import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from io import BytesIO
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from scipy.stats import norm


TRADING_DAYS = 252
EPS = 1e-10
MAX_MC_PATHS = 20000
MAX_PATH_STEPS = 1500
MAX_SURFACE_POINTS = 75


def positive(value, floor=EPS):
    return np.maximum(np.asarray(value, dtype=float), floor)


def finite_scalar(value, default=0.0):
    value = float(np.asarray(value))
    return value if np.isfinite(value) else default


def safe_exp(value):
    return np.exp(np.clip(value, -700, 700))


def sanitize_steps(t, steps=None):
    raw_steps = steps or max(2, int(TRADING_DAYS * max(float(t), EPS)))
    return int(np.clip(raw_steps, 2, MAX_PATH_STEPS))


def sanitize_paths(paths):
    return int(np.clip(int(paths), 1, MAX_MC_PATHS))


# =========================
# Quant helper functions
# =========================
@st.cache_data(show_spinner=False, max_entries=128)
def simulate_gbm(v0, drift, sigma, t, paths, seed, steps=None):
    """模拟几何布朗运动：dV = drift * V dt + sigma * V dW。"""
    v0 = finite_scalar(positive(v0), 1.0)
    sigma = finite_scalar(positive(sigma), 0.2)
    t = finite_scalar(positive(t), 1.0)
    paths = sanitize_paths(paths)
    steps = sanitize_steps(t, steps)
    rng = np.random.default_rng(seed)
    dt = t / steps
    z = rng.standard_normal((paths, steps))
    increments = (drift - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.cumsum(increments, axis=1)
    values = np.empty((paths, steps + 1))
    values[:, 0] = v0
    values[:, 1:] = v0 * safe_exp(log_paths)
    return np.linspace(0, t, steps + 1), values


def bs_d1_d2(s, k, r, sigma, t):
    sigma_safe = positive(sigma, 1e-8)
    s_safe = positive(s, EPS)
    k_safe = positive(k, EPS)
    t_safe = positive(t, EPS)
    d1 = (np.log(s_safe / k_safe) + (r + 0.5 * sigma_safe**2) * t_safe) / (sigma_safe * np.sqrt(t_safe))
    d2 = d1 - sigma_safe * np.sqrt(t_safe)
    return d1, d2


def black_scholes_price(s, k, r, sigma, t, option_type="call"):
    s = positive(s, EPS)
    k = positive(k, EPS)
    sigma = positive(sigma, 1e-8)
    t = finite_scalar(positive(t, EPS), 1.0)
    if t <= 0:
        return np.maximum(s - k, 0.0) if option_type == "call" else np.maximum(k - s, 0.0)
    d1, d2 = bs_d1_d2(s, k, r, sigma, t)
    if option_type == "call":
        return s * norm.cdf(d1) - k * safe_exp(-r * t) * norm.cdf(d2)
    return k * safe_exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


def black_scholes_greeks(s, k, r, sigma, t):
    s = finite_scalar(positive(s), 1.0)
    k = finite_scalar(positive(k), 1.0)
    sigma = finite_scalar(positive(sigma, 1e-8), 0.2)
    t = finite_scalar(positive(t), 1.0)
    d1, d2 = bs_d1_d2(s, k, r, sigma, t)
    pdf_d1 = norm.pdf(d1)
    call_delta = norm.cdf(d1)
    put_delta = call_delta - 1
    gamma = pdf_d1 / (s * sigma * np.sqrt(t))
    vega = s * pdf_d1 * np.sqrt(t) / 100
    call_theta = (-(s * pdf_d1 * sigma) / (2 * np.sqrt(t)) - r * k * safe_exp(-r * t) * norm.cdf(d2)) / 365
    put_theta = (-(s * pdf_d1 * sigma) / (2 * np.sqrt(t)) + r * k * safe_exp(-r * t) * norm.cdf(-d2)) / 365
    call_rho = k * t * safe_exp(-r * t) * norm.cdf(d2) / 100
    put_rho = -k * t * safe_exp(-r * t) * norm.cdf(-d2) / 100
    return {
        "Call": {"Delta": call_delta, "Gamma": gamma, "Vega": vega, "Theta": call_theta, "Rho": call_rho},
        "Put": {"Delta": put_delta, "Gamma": gamma, "Vega": vega, "Theta": put_theta, "Rho": put_rho},
    }


def bs_greek_surface(s_grid, sigma_grid, k, r, t, greek_name):
    ss, vv = np.meshgrid(s_grid, sigma_grid)
    ss = positive(ss)
    vv = positive(vv, 1e-8)
    k = finite_scalar(positive(k), 1.0)
    t = finite_scalar(positive(t), 1.0)
    d1, d2 = bs_d1_d2(ss, k, r, vv, t)
    pdf_d1 = norm.pdf(d1)
    if greek_name == "Delta":
        z = norm.cdf(d1)
    elif greek_name == "Gamma":
        z = pdf_d1 / (ss * vv * np.sqrt(t))
    elif greek_name == "Vega":
        z = ss * pdf_d1 * np.sqrt(t) / 100
    elif greek_name == "Theta":
        z = (-(ss * pdf_d1 * vv) / (2 * np.sqrt(t)) - r * k * safe_exp(-r * t) * norm.cdf(d2)) / 365
    else:
        z = k * t * safe_exp(-r * t) * norm.cdf(d2) / 100
    return ss, vv, z


def implied_volatility(market_price, s, k, r, t, option_type):
    """用 Brent 根搜索反解隐含波动率。"""
    intrinsic = max(s - k * np.exp(-r * t), 0.0) if option_type == "call" else max(k * np.exp(-r * t) - s, 0.0)
    upper = s if option_type == "call" else k * np.exp(-r * t)
    if market_price < intrinsic or market_price > upper:
        return None

    def objective(vol):
        return float(black_scholes_price(s, k, r, vol, t, option_type)) - market_price

    try:
        return brentq(objective, 1e-6, 5.0, maxiter=200)
    except ValueError:
        return None


def merton_values(v0, d, r, sigma, t):
    v0 = finite_scalar(positive(v0), 1.0)
    d = finite_scalar(positive(d), 1.0)
    sigma = finite_scalar(positive(sigma, 1e-8), 0.2)
    t = finite_scalar(positive(t), 1.0)
    d1, d2 = bs_d1_d2(v0, d, r, sigma, t)
    equity = float(v0 * norm.cdf(d1) - d * safe_exp(-r * t) * norm.cdf(d2))
    equity = float(np.clip(equity, 0.0, v0))
    debt = float(np.clip(v0 - equity, EPS, v0))
    pd_q = float(norm.cdf(-d2))
    spread = max(-np.log(np.clip(debt / d, EPS, None)) / t - r, 0.0)
    recovery = float(np.clip(debt / (d * safe_exp(-r * t)), 0.0, 2.0))
    lgd = float(np.clip(1.0 - recovery, 0.0, 1.0))
    return {
        "d1": float(d1),
        "d2": float(d2),
        "pd": pd_q,
        "equity": equity,
        "debt": debt,
        "spread": spread,
        "recovery": recovery,
        "lgd": lgd,
    }


@st.cache_data(show_spinner=False, max_entries=96)
def vasicek_paths(r0, kappa, theta, sigma_r, t, paths, seed, steps=None):
    """Euler 模拟 Vasicek: dr = kappa(theta-r)dt + sigma dW。"""
    kappa = finite_scalar(positive(kappa), 0.5)
    sigma_r = finite_scalar(positive(sigma_r), 0.01)
    t = finite_scalar(positive(t), 1.0)
    paths = sanitize_paths(paths)
    steps = sanitize_steps(t, steps)
    rng = np.random.default_rng(seed)
    dt = t / steps
    rates = np.empty((paths, steps + 1))
    rates[:, 0] = r0
    for i in range(steps):
        z = rng.standard_normal(paths)
        rates[:, i + 1] = rates[:, i] + kappa * (theta - rates[:, i]) * dt + sigma_r * np.sqrt(dt) * z
    return np.linspace(0, t, steps + 1), rates


def vasicek_zero_coupon_price(r_t, kappa, theta, sigma_r, tau):
    tau = positive(tau)
    kappa = finite_scalar(positive(kappa), 0.5)
    sigma_r = finite_scalar(positive(sigma_r), 0.01)
    b = (1 - np.exp(-kappa * tau)) / kappa
    a = ((b - tau) * (kappa**2 * theta - 0.5 * sigma_r**2)) / (kappa**2)
    a -= (sigma_r**2 * b**2) / (4 * kappa)
    return safe_exp(a - b * r_t)


@st.cache_data(show_spinner=False, max_entries=96)
def cir_paths(r0, kappa, theta, sigma, t, paths, seed, steps=None):
    """Full truncation Euler 模拟 CIR，避免数值上出现负利率。"""
    r0 = finite_scalar(positive(r0), 0.03)
    kappa = finite_scalar(positive(kappa), 0.5)
    theta = finite_scalar(positive(theta), 0.04)
    sigma = finite_scalar(positive(sigma), 0.05)
    t = finite_scalar(positive(t), 1.0)
    paths = sanitize_paths(paths)
    steps = sanitize_steps(t, steps)
    rng = np.random.default_rng(seed)
    dt = t / steps
    rates = np.empty((paths, steps + 1))
    rates[:, 0] = max(r0, 0.0)
    for i in range(steps):
        rt = np.maximum(rates[:, i], 0.0)
        z = rng.standard_normal(paths)
        nxt = rates[:, i] + kappa * (theta - rt) * dt + sigma * np.sqrt(rt) * np.sqrt(dt) * z
        rates[:, i + 1] = np.maximum(nxt, 0.0)
    return np.linspace(0, t, steps + 1), rates


def cir_zero_coupon_price(r0, kappa, theta, sigma, tau):
    r0 = finite_scalar(positive(r0), 0.03)
    kappa = finite_scalar(positive(kappa), 0.5)
    theta = finite_scalar(positive(theta), 0.04)
    sigma = finite_scalar(positive(sigma, 1e-6), 0.05)
    tau = positive(tau)
    gamma = np.sqrt(kappa**2 + 2 * sigma**2)
    exp_gt = safe_exp(gamma * tau)
    denominator = np.maximum((gamma + kappa) * (exp_gt - 1) + 2 * gamma, EPS)
    b = 2 * (exp_gt - 1) / denominator
    base = np.maximum((2 * gamma * safe_exp((kappa + gamma) * tau / 2)) / denominator, EPS)
    a = base ** (2 * kappa * theta / sigma**2)
    return safe_exp(np.log(np.maximum(a, EPS)) - b * r0)


def bond_risk_measures(prices, maturities):
    """由零息债价格曲线近似计算 duration、modified duration 和 convexity。"""
    prices = positive(prices)
    maturities = positive(maturities)
    y = -np.log(prices) / maturities
    dy = 1e-4
    target_t = float(maturities[len(maturities) // 2])
    target_y = float(y[len(y) // 2])
    p0 = np.exp(-target_y * target_t)
    p_up = np.exp(-(target_y + dy) * target_t)
    p_dn = np.exp(-(target_y - dy) * target_t)
    duration = target_t
    modified_duration = (p_dn - p_up) / (2 * p0 * dy)
    convexity = (p_up + p_dn - 2 * p0) / (p0 * dy**2)
    return target_t, duration, modified_duration, convexity


def detect_hump(x):
    y = np.asarray(x, dtype=float)
    if len(y) < 5:
        return False
    peak = int(np.argmax(y))
    return 0 < peak < len(y) - 1 and y[peak] > y[0] * 1.05 and y[peak] > y[-1] * 1.05


@st.cache_data(show_spinner=False, max_entries=96)
def simulate_brownian(t, steps, paths, seed):
    """模拟标准布朗运动，并返回时间网格和路径。"""
    t = finite_scalar(positive(t), 1.0)
    paths = sanitize_paths(paths)
    steps = sanitize_steps(t, steps)
    rng = np.random.default_rng(seed)
    dt = t / steps
    dw = rng.standard_normal((paths, steps)) * np.sqrt(dt)
    w = np.column_stack([np.zeros(paths), np.cumsum(dw, axis=1)])
    return np.linspace(0, t, steps + 1), w, dw


def ito_integral_left(w, dw):
    """Ito 积分使用左端点：sum W_t dW_t。"""
    return np.column_stack([np.zeros(w.shape[0]), np.cumsum(w[:, :-1] * dw, axis=1)])


@st.cache_data(show_spinner=False, max_entries=96)
def simulate_first_passage(v0, barrier, drift, sigma, t, paths, seed, steps=None):
    """模拟资产价值首次下穿违约边界的时间。未违约路径返回 NaN。"""
    timeline, values = simulate_gbm(v0, drift, sigma, t, paths, seed, steps)
    below = values <= barrier
    hit_any = below.any(axis=1)
    first_idx = np.argmax(below, axis=1)
    default_times = np.where(hit_any, timeline[first_idx], np.nan)
    return timeline, values, default_times


def hull_white_zero_coupon_price(r0, a, theta, sigma, tau):
    """教学用 Hull-White 近似：以 Vasicek affine 形式展示均值回复和时变 theta 的曲线影响。"""
    return vasicek_zero_coupon_price(r0, a, theta, sigma, tau)


def coupon_bond_cashflows(face, coupon_rate, maturity, frequency):
    periods = max(1, int(round(maturity * frequency)))
    times = np.arange(1, periods + 1) / frequency
    cashflows = np.full(periods, face * coupon_rate / frequency)
    cashflows[-1] += face
    return times, cashflows


def coupon_bond_price(face, coupon_rate, maturity, frequency, ytm):
    times, cashflows = coupon_bond_cashflows(face, coupon_rate, maturity, frequency)
    return float(np.sum(cashflows * np.exp(-ytm * times)))


def coupon_bond_risk(face, coupon_rate, maturity, frequency, ytm):
    times, cashflows = coupon_bond_cashflows(face, coupon_rate, maturity, frequency)
    pv = cashflows * np.exp(-ytm * times)
    price = float(np.sum(pv))
    macaulay = float(np.sum(times * pv) / price)
    modified = macaulay
    convexity = float(np.sum((times**2) * pv) / price)
    return price, macaulay, modified, convexity, times, cashflows


def vasicek_yield_curve(params, maturities):
    r0, kappa, theta, sigma = params
    prices = vasicek_zero_coupon_price(r0, kappa, theta, sigma, maturities)
    return -np.log(prices) / maturities


def merton_spread_curve(params, maturities, d, r):
    v0, sigma = params
    return np.array([merton_values(v0, d, r, sigma, t)["spread"] for t in maturities])


def squared_error_objective(model_values, observed_values):
    diff = np.asarray(model_values) - np.asarray(observed_values)
    return float(np.sum(diff**2))


@st.cache_data(show_spinner=False, max_entries=64)
def cached_merton_credit_surfaces(d, r, sigma, leverage_points=60, maturity_points=60):
    leverage_points = int(np.clip(leverage_points, 20, MAX_SURFACE_POINTS))
    maturity_points = int(np.clip(maturity_points, 20, MAX_SURFACE_POINTS))
    d = finite_scalar(positive(d), 100.0)
    sigma = finite_scalar(positive(sigma), 0.3)
    leverage_grid = np.linspace(0.55, 2.00, leverage_points)
    maturity_grid = np.linspace(0.1, 30.0, maturity_points)
    lev_mesh, mat_mesh = np.meshgrid(leverage_grid, maturity_grid)
    pd_surface = np.zeros_like(lev_mesh)
    spread_surface = np.zeros_like(lev_mesh)
    for row in range(mat_mesh.shape[0]):
        for col in range(mat_mesh.shape[1]):
            vals = merton_values(lev_mesh[row, col] * d, d, r, sigma, mat_mesh[row, col])
            pd_surface[row, col] = vals["pd"] * 100
            spread_surface[row, col] = vals["spread"] * 10000
    return lev_mesh, mat_mesh, pd_surface, spread_surface


@st.cache_data(show_spinner=False, max_entries=64)
def cached_spread_heatmap(v0, d, r, sigma_min=0.05, sigma_max=1.0, maturity_points=160, sigma_points=50):
    maturity_points = int(np.clip(maturity_points, 40, 220))
    sigma_points = int(np.clip(sigma_points, 20, MAX_SURFACE_POINTS))
    maturities = np.linspace(0.1, 30.0, maturity_points)
    sigma_grid = np.linspace(sigma_min, sigma_max, sigma_points)
    heat = np.array([[merton_values(v0, d, r, sig, tt)["spread"] * 10000 for tt in maturities] for sig in sigma_grid])
    return maturities, sigma_grid, heat


@st.cache_data(show_spinner=False, max_entries=64)
def cached_vasicek_surface(kappa, theta, sigma, r_min, r_max, t_max, r_points=55, t_points=60):
    r_points = int(np.clip(r_points, 20, MAX_SURFACE_POINTS))
    t_points = int(np.clip(t_points, 20, MAX_SURFACE_POINTS))
    r_grid = np.linspace(r_min, r_max, r_points)
    t_grid = np.linspace(0.1, t_max, t_points)
    rr, tt = np.meshgrid(r_grid, t_grid)
    surface = vasicek_zero_coupon_price(rr, kappa, theta, sigma, tt)
    return rr, tt, surface


@st.cache_data(show_spinner=False, max_entries=32)
def cached_vasicek_calibration():
    cal_maturities = np.array([0.5, 1, 2, 3, 5, 7, 10, 20, 30], dtype=float)
    true_params = np.array([0.028, 0.75, 0.052, 0.018])
    observed_y = vasicek_yield_curve(true_params, cal_maturities) + np.array([0.0004, -0.0002, 0.0001, 0.0003, -0.0001, 0.0002, -0.0002, 0.0001, -0.0001])
    history = []

    def objective(x):
        r0, kappa, theta, sigma = x
        if kappa <= EPS or sigma <= EPS:
            return 1e3
        value = squared_error_objective(vasicek_yield_curve(x, cal_maturities), observed_y)
        history.append((len(history), value, r0, kappa, theta, sigma))
        return value

    result = minimize(objective, np.array([0.02, 0.35, 0.035, 0.03]), method="Nelder-Mead", options={"maxiter": 120})
    return cal_maturities, true_params, observed_y, result.x, vasicek_yield_curve(result.x, cal_maturities), np.array(history, dtype=float)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_merton_calibration():
    cal_maturities = np.array([0.5, 1, 2, 3, 5, 7, 10], dtype=float)
    cal_d = 100.0
    cal_r = 0.03
    true_params = np.array([112.0, 0.32])
    observed_spreads = merton_spread_curve(true_params, cal_maturities, cal_d, cal_r) + np.array([0.0002, -0.0001, 0.0001, 0.0000, -0.0001, 0.0001, 0.0000])
    history = []

    def objective(x):
        v0, sigma = x
        if v0 <= EPS or sigma <= EPS:
            return 1e3
        value = squared_error_objective(merton_spread_curve(x, cal_maturities, cal_d, cal_r), observed_spreads)
        history.append((len(history), value, v0, sigma))
        return value

    result = minimize(objective, np.array([130.0, 0.20]), method="Nelder-Mead", options={"maxiter": 120})
    return cal_maturities, cal_d, cal_r, true_params, observed_spreads, result.x, merton_spread_curve(result.x, cal_maturities, cal_d, cal_r), np.array(history, dtype=float)


@st.cache_data(show_spinner=False, max_entries=16)
def run_model_validation():
    rows = []
    s, k, r, sigma, t = 100.0, 100.0, 0.03, 0.2, 1.0
    call = float(black_scholes_price(s, k, r, sigma, t, "call"))
    put = float(black_scholes_price(s, k, r, sigma, t, "put"))
    parity_error = abs(call - put - (s - k * safe_exp(-r * t)))
    rows.append({"Test": "Black-Scholes put-call parity", "Passed": parity_error < 1e-8, "Error": parity_error})

    m = merton_values(100.0, 80.0, 0.03, 0.3, 1.0)
    balance_error = abs(m["equity"] + m["debt"] - 100.0)
    rows.append({"Test": "Merton Equity + Debt = Firm Value", "Passed": balance_error < 1e-8, "Error": balance_error})

    maturities = np.linspace(0.1, 30.0, 80)
    vas_prices = vasicek_zero_coupon_price(0.03, 0.6, 0.05, 0.015, maturities)
    vas_error = max(0.0, float(np.nanmax(vas_prices)) - 1.0) + max(0.0, -float(np.nanmin(vas_prices)))
    rows.append({"Test": "Vasicek zero coupon price in (0,1]", "Passed": bool(np.all((vas_prices > 0) & (vas_prices <= 1.0))), "Error": vas_error})

    _, cir_rates = cir_paths(0.03, 0.7, 0.05, 0.1, 2.0, 500, 123, steps=120)
    cir_error = max(0.0, -float(np.min(cir_rates)))
    rows.append({"Test": "CIR simulated rates non-negative", "Passed": bool(np.all(cir_rates >= -1e-12)), "Error": cir_error})

    v0, rq, sigq, tq = 100.0, 0.03, 0.25, 1.0
    _, q_paths = simulate_gbm(v0, rq, sigq, tq, 12000, 777, steps=252)
    q_mean = float(np.mean(q_paths[:, -1]))
    q_theory = v0 * safe_exp(rq * tq)
    q_rel_error = abs(q_mean / q_theory - 1.0)
    rows.append({"Test": "Risk-neutral E[V_T] close to V0 exp(rT)", "Passed": q_rel_error < 0.02, "Error": q_rel_error})
    return rows


@st.cache_data(show_spinner=False, max_entries=64)
def cached_discounted_payoffs(example, params, paths, seed):
    paths = sanitize_paths(paths)
    rng = np.random.default_rng(seed)
    if example == "Black-Scholes":
        s0, k, r, sigma, t = params
        z = rng.standard_normal(paths)
        st_terminal = s0 * safe_exp((r - 0.5 * sigma**2) * t + sigma * np.sqrt(max(t, EPS)) * z)
        discounted_payoff = safe_exp(-r * t) * np.maximum(st_terminal - k, 0)
        closed_form = float(black_scholes_price(s0, k, r, sigma, t, "call"))
    elif example == "Bond Pricing":
        r0, kappa, theta, sigma_r, t = params
        time, rate_paths = vasicek_paths(r0, kappa, theta, sigma_r, t, paths, seed, steps=160)
        integral_r = np.trapz(rate_paths, time, axis=1)
        discounted_payoff = safe_exp(-integral_r)
        closed_form = float(vasicek_zero_coupon_price(r0, kappa, theta, sigma_r, t))
    else:
        v0, d, r, sigma, t = params
        z = rng.standard_normal(paths)
        vt = v0 * safe_exp((r - 0.5 * sigma**2) * t + sigma * np.sqrt(max(t, EPS)) * z)
        discounted_payoff = safe_exp(-r * t) * np.maximum(vt - d, 0)
        closed_form = merton_values(v0, d, r, sigma, t)["equity"]
    return discounted_payoff, closed_form


# =========================
# Research platform helpers
# =========================
@st.cache_data(show_spinner=False, max_entries=64)
def read_table_from_bytes(file_bytes, file_name):
    suffix = file_name.lower().split(".")[-1]
    if suffix in {"xlsx", "xls"}:
        return pd.read_excel(BytesIO(file_bytes))
    return pd.read_csv(BytesIO(file_bytes))


@st.cache_data(show_spinner=False, max_entries=16)
def read_csv_from_url(url):
    return pd.read_csv(url)


def sample_yield_curve():
    return pd.DataFrame(
        {
            "maturity": [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
            "yield": [5.35, 5.28, 5.05, 4.72, 4.48, 4.28, 4.22, 4.18, 4.42, 4.35],
        }
    )


def sample_credit_spreads():
    return pd.DataFrame(
        {
            "maturity": [0.5, 1, 2, 3, 5, 7, 10],
            "spread_bps": [42, 55, 78, 96, 128, 151, 168],
        }
    )


def sample_bond_portfolio():
    return pd.DataFrame(
        {
            "bond_id": ["UST-2027", "CORP-A-2029", "MUNI-2031", "CORP-B-2034", "UST-2044"],
            "face": [1_000_000, 750_000, 500_000, 650_000, 900_000],
            "coupon": [0.0425, 0.055, 0.038, 0.0625, 0.0475],
            "maturity": [2.2, 4.8, 6.5, 9.0, 19.0],
            "ytm": [0.041, 0.056, 0.039, 0.064, 0.048],
            "frequency": [2, 2, 2, 2, 2],
            "rating": ["Treasury", "A", "AA", "BBB", "Treasury"],
            "sector": ["Sovereign", "Industrial", "Municipal", "Financial", "Sovereign"],
        }
    )


def normalize_curve_df(df):
    if df is None or df.empty:
        raise ValueError("上传文件为空，请提供包含 maturity 和 yield 的 CSV/Excel。")
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    maturity_col = None
    yield_col = None
    for key in ["maturity", "tenor", "t", "years", "year"]:
        if key in lower_map:
            maturity_col = lower_map[key]
            break
    for key in ["yield", "rate", "y", "zero_rate", "par_yield"]:
        if key in lower_map:
            yield_col = lower_map[key]
            break
    if maturity_col is None or yield_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 2:
            maturity_col, yield_col = numeric_cols[0], numeric_cols[1]
        else:
            raise ValueError("需要 maturity/tenor 与 yield/rate 两列，或至少两列数值列。")
    out = df[[maturity_col, yield_col]].copy()
    out.columns = ["maturity", "yield"]
    out["maturity"] = pd.to_numeric(out["maturity"], errors="coerce")
    out["yield"] = pd.to_numeric(out["yield"], errors="coerce")
    out = out.dropna()
    out = out[out["maturity"] > 0].sort_values("maturity")
    if out.empty:
        raise ValueError("未识别到有效的 maturity/yield 数据，请检查列名和数值格式。")
    if out["yield"].median() > 1.0:
        out["yield"] = out["yield"] / 100.0
    return out.reset_index(drop=True)


def normalize_spread_df(df):
    if df is None or df.empty:
        raise ValueError("上传文件为空，请提供包含 maturity 和 spread_bps 的 CSV/Excel。")
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    maturity_col = lower_map.get("maturity") or lower_map.get("tenor") or lower_map.get("t")
    spread_col = lower_map.get("spread_bps") or lower_map.get("spread") or lower_map.get("credit_spread")
    if maturity_col is None or spread_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 2:
            maturity_col, spread_col = numeric_cols[0], numeric_cols[1]
        else:
            raise ValueError("需要 maturity 与 spread_bps/spread 两列。")
    out = df[[maturity_col, spread_col]].copy()
    out.columns = ["maturity", "spread_bps"]
    out["maturity"] = pd.to_numeric(out["maturity"], errors="coerce")
    out["spread_bps"] = pd.to_numeric(out["spread_bps"], errors="coerce")
    out = out.dropna()
    out = out[out["maturity"] > 0].sort_values("maturity")
    if out.empty:
        raise ValueError("未识别到有效的 maturity/spread 数据，请检查列名和数值格式。")
    if out["spread_bps"].median() < 5.0:
        out["spread_bps"] = out["spread_bps"] * 10000.0
    return out.reset_index(drop=True)


def ns_yield(t, beta0, beta1, beta2, tau1):
    t = positive(t)
    tau1 = finite_scalar(positive(tau1), 1.0)
    x = t / tau1
    loading1 = (1 - safe_exp(-x)) / np.maximum(x, EPS)
    loading2 = loading1 - safe_exp(-x)
    return beta0 + beta1 * loading1 + beta2 * loading2


def nss_yield(t, beta0, beta1, beta2, beta3, tau1, tau2):
    t = positive(t)
    tau2 = finite_scalar(positive(tau2), 2.0)
    x2 = t / tau2
    loading3 = (1 - safe_exp(-x2)) / np.maximum(x2, EPS) - safe_exp(-x2)
    return ns_yield(t, beta0, beta1, beta2, tau1) + beta3 * loading3


@st.cache_data(show_spinner=False, max_entries=64)
def calibrate_ns_curve(maturities, yields):
    maturities = np.asarray(maturities, dtype=float)
    yields = np.asarray(yields, dtype=float)

    def objective(params):
        beta0, beta1, beta2, tau1 = params
        if tau1 <= EPS:
            return 1e6
        return squared_error_objective(ns_yield(maturities, beta0, beta1, beta2, tau1), yields)

    x0 = np.array([yields[-1], yields[0] - yields[-1], 0.01, 2.0])
    result = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 800})
    fitted = ns_yield(maturities, *result.x)
    return result.x, fitted, float(result.fun), bool(result.success)


@st.cache_data(show_spinner=False, max_entries=64)
def calibrate_nss_curve(maturities, yields):
    maturities = np.asarray(maturities, dtype=float)
    yields = np.asarray(yields, dtype=float)

    def objective(params):
        beta0, beta1, beta2, beta3, tau1, tau2 = params
        if tau1 <= EPS or tau2 <= EPS:
            return 1e6
        return squared_error_objective(nss_yield(maturities, beta0, beta1, beta2, beta3, tau1, tau2), yields)

    x0 = np.array([yields[-1], yields[0] - yields[-1], 0.01, -0.01, 2.0, 8.0])
    result = minimize(objective, x0, method="Nelder-Mead", options={"maxiter": 1200})
    fitted = nss_yield(maturities, *result.x)
    return result.x, fitted, float(result.fun), bool(result.success)


def portfolio_analytics(df):
    if df is None or df.empty:
        raise ValueError("上传文件为空，请提供债券持仓数据。")
    required = ["face", "coupon", "maturity", "ytm"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Portfolio data missing columns: {missing}")
    data = df.copy()
    data["frequency"] = data.get("frequency", 2)
    rows = []
    for _, row in data.iterrows():
        price, duration, mod_duration, convexity, _, _ = coupon_bond_risk(
            float(row["face"]),
            float(row["coupon"]),
            float(row["maturity"]),
            int(row["frequency"]),
            float(row["ytm"]),
        )
        market_value = price
        rows.append(
            {
                **row.to_dict(),
                "price": price,
                "market_value": market_value,
                "duration": duration,
                "modified_duration": mod_duration,
                "convexity": convexity,
                "dv01": market_value * mod_duration * 1e-4,
            }
        )
    out = pd.DataFrame(rows)
    total_mv = max(out["market_value"].sum(), EPS)
    out["weight"] = out["market_value"] / total_mv
    out["duration_contribution"] = out["weight"] * out["modified_duration"]
    out["dv01_contribution"] = out["dv01"] / max(out["dv01"].sum(), EPS)
    return out


# =========================
# UI helper functions
# =========================
def plot_template():
    return "plotly_dark" if st.session_state.get("theme_mode") == "Dark Mode" else "plotly_white"


def colorway():
    if st.session_state.get("theme_mode") == "Dark Mode":
        return {"blue": "#60a5fa", "green": "#34d399", "red": "#f87171", "purple": "#c084fc", "orange": "#fb923c"}
    return {"blue": "#2563eb", "green": "#0f766e", "red": "#dc2626", "purple": "#7c3aed", "orange": "#ea580c"}


def apply_theme_css():
    if st.session_state.get("theme_mode") != "Dark Mode":
        return
    st.markdown(
        """
        <style>
        .stApp { background: #0b0f19; color: #e5e7eb; }
        [data-testid="stSidebar"] { background: #05070d; border-right: 1px solid #1f2937; }
        [data-testid="stMetric"] { background: #111827; border: 1px solid #263244; padding: 12px; border-radius: 6px; }
        div[data-testid="stDataFrame"] { border: 1px solid #263244; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def update_fig(fig, title=None, height=None):
    fig.update_layout(
        title=title,
        template=plot_template(),
        height=height,
        margin=dict(l=20, r=20, t=55, b=25),
        hovermode="x unified",
    )
    return fig


def show_chart(fig, name):
    """统一图表展示和导出入口。HTML 原生可导出；PNG/SVG 需要环境安装 kaleido。"""
    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displaylogo": False,
            "toImageButtonOptions": {"format": "png", "filename": name, "height": 900, "width": 1400, "scale": 2},
            "modeBarButtonsToAdd": ["drawline", "eraseshape"],
        },
    )
    with st.expander(f"导出 {name}", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.download_button(
            "HTML",
            data=fig.to_html(include_plotlyjs="cdn"),
            file_name=f"{name}.html",
            mime="text/html",
            width="stretch",
        )
        try:
            c2.download_button("PNG", data=fig.to_image(format="png"), file_name=f"{name}.png", mime="image/png", width="stretch")
            c3.download_button("SVG", data=fig.to_image(format="svg"), file_name=f"{name}.svg", mime="image/svg+xml", width="stretch")
        except Exception:
            c2.info("PNG 云端导出不可用")
            c3.info("SVG 云端导出不可用")


def plot_paths(timeline, paths, title, line_color, y_title="Value", max_lines=90):
    fig = go.Figure()
    for i in range(min(max_lines, paths.shape[0])):
        fig.add_trace(
            go.Scatter(x=timeline, y=paths[i], mode="lines", line=dict(color=line_color, width=1), opacity=0.25, showlegend=False)
        )
    fig.update_xaxes(title_text="Time")
    fig.update_yaxes(title_text=y_title)
    return update_fig(fig, title, 520)


def add_theory_notes(title, formulas, meaning, course_link):
    st.markdown("### Theory Notes")
    st.markdown(f"**{title}**")
    st.markdown("**数学公式**")
    for formula in formulas:
        st.latex(formula)
    st.markdown("**金融含义**")
    st.markdown(meaning)
    st.markdown("**与课件对应关系**")
    st.markdown(course_link)


def add_derivation_block(title, steps, interpretation):
    """为研究生教学模块展示从假设到定价对象的推导路径。"""
    is_graduate = st.session_state.get("learning_mode") == "Graduate Mode"
    with st.expander(f"Derivation: {title}", expanded=is_graduate):
        if is_graduate:
            st.markdown("**Step-by-step derivation**")
            for idx, step in enumerate(steps, start=1):
                st.markdown(f"**Step {idx}.** {step}")
            st.markdown("**Measure-theoretic / martingale interpretation**")
            st.markdown(interpretation)
        else:
            st.markdown("Beginner Mode summary:")
            st.markdown(interpretation)
            st.caption("Switch to Graduate Mode in the sidebar to show the full PDE and martingale derivation.")


def add_reading_references(items):
    """统一展示模块阅读材料，避免把参考文献散落在代码中。"""
    with st.expander("Reading References", expanded=False):
        for item in items:
            st.markdown(f"- {item}")


def observation(text):
    st.info(f"你应该观察什么：{text}")


def quick_start_guide():
    with st.expander("Quick Start Guide / 快速开始", expanded=True):
        st.markdown(
            """
            1. 先打开 `Pricing Theory Roadmap`，理解 Brownian Motion、Ito、风险中性测度、PDE、利率和信用模型之间的连接。
            2. 做研究时先打开 `Yield Curve Market Data` 上传 CSV/Excel，再进入 NS/NSS、信用利差和组合分析模块。
            3. 使用左侧 `Beginner Mode / Graduate Mode` 切换解释深度。
            4. 每个模块先看“你应该观察什么”，再调整参数。
            5. 部署或演示前打开 `Model Validation`，确认核心定价一致性测试通过。
            """
        )


def module_directory():
    with st.expander("模块目录 / Module Directory", expanded=False):
        modules = [
            "Risk Neutral World", "Black-Scholes Lab", "Merton Credit Model", "Credit Spread Curve",
            "Vasicek Interest Rate Model", "CIR Interest Rate Model", "Term Structure PDE",
            "Ito Formula Visualizer", "Bond Pricing PDE Visualizer", "Merton Credit Surface",
            "Default Time Simulator", "Multi-factor Yield Curve Models", "Duration Convexity Lab",
            "Pricing Theory Roadmap", "Feynman-Kac Visualizer", "Calibration Lab",
            "Yield Curve Market Data", "Nelson-Siegel NSS Calibration", "Credit Spread Calibration",
            "Bond Portfolio Analytics", "Research Notebook", "Reading Guide",
            "Model Validation",
        ]
        st.markdown(" · ".join([f"`{m}`" for m in modules]))
        st.caption("参数说明：T 表示年化期限；r 表示连续复利无风险利率；sigma 表示年化波动率；paths 表示蒙特卡洛路径数；seed 用于复现实验。")


def add_research_notes(title, original_paper, assumptions, strengths, weaknesses, applications, questions):
    with st.expander(f"Research Notes: {title}", expanded=False):
        st.markdown("**Original paper**")
        st.markdown(f"- {original_paper}")
        st.markdown("**Key assumptions**")
        for item in assumptions:
            st.markdown(f"- {item}")
        st.markdown("**Strengths**")
        for item in strengths:
            st.markdown(f"- {item}")
        st.markdown("**Weaknesses**")
        for item in weaknesses:
            st.markdown(f"- {item}")
        st.markdown("**Real-world applications**")
        for item in applications:
            st.markdown(f"- {item}")
        st.markdown("**Common interview questions**")
        for item in questions:
            st.markdown(f"- {item}")


def add_pricing_model_research_notes(model):
    notes = {
        "Black-Scholes": (
            "Black, F. and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities.",
            ["Continuous trading", "Frictionless markets", "Constant volatility", "Lognormal stock price", "No arbitrage"],
            ["Closed form solution", "Direct hedging interpretation", "Foundation for implied volatility"],
            ["Constant volatility is unrealistic", "No jumps or stochastic rates", "Perfect hedging assumption is fragile"],
            ["Equity options", "Volatility surfaces", "Delta hedging education", "Convertible bond building block"],
            ["Why does mu disappear from the option price?", "How does delta hedging create the PDE?", "What breaks when volatility is stochastic?"],
        ),
        "Merton Credit": (
            "Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates.",
            ["Firm asset value follows GBM", "Default only at maturity", "Debt face value is known", "Firm value is observable in theory"],
            ["Connects credit risk to option pricing", "Endogenous default probability", "Clear capital structure interpretation"],
            ["Terminal default is too simple", "Asset value and volatility are hard to observe", "Recovery assumptions are stylized"],
            ["Structural credit models", "Credit spread intuition", "Capital structure analysis", "Distance-to-default metrics"],
            ["Why is equity a call option?", "Why can spreads be hump-shaped?", "How do recovery and PD differ?"],
        ),
        "Vasicek / Bond PDE": (
            "Vasicek, O. (1977). An Equilibrium Characterization of the Term Structure.",
            ["Short rate is Gaussian", "Mean reversion is constant", "Market price of risk is specified or absorbed under Q"],
            ["Analytical zero-coupon bond prices", "Clean PDE derivation", "Useful benchmark for affine term structure"],
            ["Can generate negative rates", "One-factor dynamics are limited", "Calibration to full curve can be weak"],
            ["Term structure education", "Duration examples", "Bond option foundations", "Risk-neutral PDE demonstrations"],
            ["Where does the bond pricing PDE come from?", "Why is the solution exponential-affine?", "What is the role of market price of risk?"],
        ),
        "Ito / Feynman-Kac": (
            "Feynman, R. P. and Kac, M. foundational PDE-expectation representation; Ito, K. stochastic calculus papers.",
            ["Diffusion Markov state", "Sufficient smoothness", "Integrability of discounted payoff", "Risk-neutral measure exists"],
            ["Unifies PDE and Monte Carlo", "Explains why discounted expectations solve pricing PDEs", "Connects stochastic calculus to valuation"],
            ["Technical regularity conditions matter", "Numerical discretization can bias estimates", "Market incompleteness complicates measure choice"],
            ["Monte Carlo pricing", "PDE solvers", "Short-rate bond pricing", "Credit payoff valuation"],
            ["What is the martingale in Feynman-Kac?", "How does Ito's lemma produce the generator?", "Why is discounting inside the expectation?"],
        ),
        "Bond Duration Convexity": (
            "Classical fixed-income analytics; see Tuckman and Fabozzi for modern treatment.",
            ["Cash flows are known", "Yield curve movement is summarized by yield shift", "Discounting convention is fixed"],
            ["Derivative-based risk intuition", "Easy stress testing", "Connects Taylor expansion to market risk"],
            ["Parallel shift assumption is crude", "Ignores embedded optionality", "Curve risk needs key-rate durations"],
            ["Portfolio immunization", "Hedging DV01", "Risk reporting", "Curve stress testing"],
            ["Why does convexity improve duration approximation?", "What is DV01?", "When does duration fail?"],
        ),
    }
    add_research_notes(model, *notes[model])


def sidebar_lab():
    st.sidebar.title("FixedIncomeLab")
    st.sidebar.caption("Bloomberg Terminal × QuantLib Teaching Tool")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Author")
    st.sidebar.markdown("**王文湛**")
    st.sidebar.markdown("Fixed Income Quant Research Lab")
    st.sidebar.markdown("---")
    st.sidebar.radio("Theme", ["Dark Mode", "Light Mode"], key="theme_mode", horizontal=True)
    st.sidebar.radio("Learning Mode", ["Beginner Mode", "Graduate Mode"], key="learning_mode", horizontal=True)
    if st.session_state.get("learning_mode") == "Graduate Mode":
        st.sidebar.caption("Graduate Mode: full derivations, PDE links, martingale and measure-theoretic interpretation.")
    else:
        st.sidebar.caption("Beginner Mode: derivations are summarized; switch modes when ready for full mathematics.")
    model = st.sidebar.selectbox(
        "模型简介",
        [
            "Pricing Theory Roadmap",
            "Feynman-Kac Visualizer",
            "Calibration Lab",
            "Yield Curve Market Data",
            "Nelson-Siegel NSS Calibration",
            "Credit Spread Calibration",
            "Bond Portfolio Analytics",
            "Research Notebook",
            "Reading Guide",
            "Risk Neutral World",
            "Black-Scholes",
            "Merton Credit Model",
            "Credit Spread Curve",
            "Vasicek",
            "CIR",
            "Term Structure PDE",
            "Ito Formula Visualizer",
            "Bond Pricing PDE Visualizer",
            "Merton Credit Surface",
            "Default Time Simulator",
            "Multi-factor Yield Curve Models",
            "Duration Convexity Lab",
        ],
    )
    info = {
        "Pricing Theory Roadmap": ("展示从布朗运动到信用风险模型的统一定价理论链条。", r"Brownian\ Motion\rightarrow Ito\rightarrow Q\rightarrow PDE\rightarrow Pricing"),
        "Feynman-Kac Visualizer": ("把 PDE 解和风险中性贴现期望放在同一张图里比较。", r"u(t,x)=E^Q[e^{-\int_t^T r_sds}g(X_T)\mid X_t=x]"),
        "Calibration Lab": ("展示模型参数如何从市场曲线反推，而不是手工指定。", r"\min_\theta\sum_i(Model_i(\theta)-Market_i)^2"),
        "Yield Curve Market Data": ("上传、清洗并可视化收益率曲线市场数据。", r"y(T),\quad f(T_1,T_2)"),
        "Nelson-Siegel NSS Calibration": ("用 NS/NSS 对实际收益率曲线进行平滑和因子解释。", r"y(T)=\beta_0+\beta_1L_1(T)+\beta_2L_2(T)+\beta_3L_3(T)"),
        "Credit Spread Calibration": ("用实际信用利差点拟合 issuer / sector spread curve。", r"\min_\theta\sum_i(s_i-\hat{s}(T_i;\theta))^2"),
        "Bond Portfolio Analytics": ("上传持仓，计算市场价值、久期、凸性、DV01 和风险贡献。", r"DV01=P\times D_{mod}\times 10^{-4}"),
        "Research Notebook": ("在应用内记录研究假设、数据来源、校准结果和投资结论。", r"Research\ Log\rightarrow Export"),
        "Reading Guide": ("把每个学习模块映射到经典研究生教材章节。", r"Shreve,\ Bjork,\ Brigo\&Mercurio,\ Duffie\&Singleton,\ Veronesi"),
        "Risk Neutral World": ("P 世界用于风险管理，Q 世界用于无套利定价。", r"E_P[V_T]=V_0e^{\mu T},\quad E_Q[V_T]=V_0e^{rT}"),
        "Black-Scholes": ("欧式期权闭式定价模型，核心是复制组合和风险中性测度。", r"C=SN(d_1)-Ke^{-rT}N(d_2)"),
        "Merton Credit Model": ("把企业资产价值建模为 GBM，股权是资产上的看涨期权。", r"PD=N(-d_2),\quad E=\max(V_T-D,0)"),
        "Credit Spread Curve": ("用 Merton 债务价值反推期限结构上的信用利差。", r"s(T)=-\frac{1}{T}\ln\frac{B(T)}{D}-r"),
        "Vasicek": ("高斯均值回复短端利率模型，可出现负利率。", r"dr=\kappa(\theta-r)dt+\sigma dW"),
        "CIR": ("平方根扩散利率模型，波动率随利率水平变化。", r"dr=\kappa(\theta-r)dt+\sigma\sqrt r dW"),
        "Term Structure PDE": ("无套利定价得到的利率衍生品偏微分方程。", r"F_t+(\mu-\lambda\sigma)F_r+\frac12\sigma^2F_{rr}-rF=0"),
        "Ito Formula Visualizer": ("用路径级模拟解释二次变差和 Ito 修正项。", r"W_t^2=2\int_0^t W_s\,dW_s+t"),
        "Bond Pricing PDE Visualizer": ("在 Vasicek 短端利率假设下观察债券价格曲面。", r"P_t+\kappa(\theta-r)P_r+\frac12\sigma^2P_{rr}-rP=0"),
        "Merton Credit Surface": ("从杠杆率和期限两个维度观察违约概率与信用利差。", r"PD=N(-d_2),\quad s=-T^{-1}\ln(D_0/D)-r"),
        "Default Time Simulator": ("用首达时间刻画结构化模型中的违约事件。", r"\tau=\inf\{t:V_t\leq B\}"),
        "Multi-factor Yield Curve Models": ("比较 Vasicek、CIR、Hull-White 三类短端利率模型的收益率曲线。", r"y(0,T)=-\frac{\ln P(0,T)}{T}"),
        "Duration Convexity Lab": ("用现金流现值权重解释久期、修正久期和凸性。", r"D=\frac{\sum t_iPV(C_i)}{P},\quad C=\frac{\sum t_i^2PV(C_i)}{P}"),
    }
    st.sidebar.markdown("### 理论解释")
    st.sidebar.write(info[model][0])
    st.sidebar.markdown("### 数学公式")
    st.sidebar.latex(info[model][1])
    st.sidebar.markdown("### Navigation")
    for label, anchor in [
        ("Pricing Theory Roadmap", "pricing-theory-roadmap"),
        ("Feynman-Kac Visualizer", "feynman-kac-visualizer"),
        ("Calibration Lab", "calibration-lab"),
        ("Yield Curve Market Data", "yield-curve-market-data"),
        ("NS/NSS Calibration", "nelson-siegel-nss-calibration"),
        ("Credit Spread Calibration", "credit-spread-calibration"),
        ("Bond Portfolio Analytics", "bond-portfolio-analytics"),
        ("Research Notebook", "research-notebook"),
        ("Reading Guide", "reading-guide"),
        ("Ito Formula Visualizer", "ito-formula-visualizer"),
        ("Bond Pricing PDE Visualizer", "bond-pricing-pde-visualizer"),
        ("Merton Credit Surface", "merton-credit-surface"),
        ("Default Time Simulator", "default-time-simulator"),
        ("Multi-factor Yield Curve Models", "multi-factor-yield-curve-models"),
        ("Duration Convexity Lab", "duration-convexity-lab"),
    ]:
        st.sidebar.markdown(f"- [{label}](#{anchor})")
    st.sidebar.markdown("### 当前参数")
    keys = [
        k
        for k in st.session_state.keys()
        if any(k.startswith(prefix) for prefix in ["rn_", "bs_", "mc_", "cs_", "va_", "cir_", "pde_", "ito_", "bpd_", "mcs_", "dfs_", "mf_", "dc_", "yc_", "spread_", "portfolio_", "note_"])
    ]
    for key in sorted(keys)[:28]:
        value = st.session_state[key]
        if isinstance(value, float):
            st.sidebar.text(f"{key}: {value:.4f}")
        else:
            st.sidebar.text(f"{key}: {value}")


st.set_page_config(page_title="Fixed Income & Credit Risk Lab", layout="wide")
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Dark Mode"
sidebar_lab()
apply_theme_css()
COL = colorway()

st.title("Fixed Income & Credit Risk Lab")
st.caption("金融工程教学实验室：风险中性定价、期权、信用风险、利率模型和期限结构 PDE。")
quick_start_guide()
module_directory()

tabs = st.tabs(
    [
        "Risk Neutral World",
        "Black-Scholes Lab",
        "Merton Credit Model",
        "Credit Spread Curve",
        "Vasicek Interest Rate Model",
        "CIR Interest Rate Model",
        "Term Structure PDE",
        "Ito Formula Visualizer",
        "Bond Pricing PDE Visualizer",
        "Merton Credit Surface",
        "Default Time Simulator",
        "Multi-factor Yield Curve Models",
        "Duration Convexity Lab",
        "Pricing Theory Roadmap",
        "Feynman-Kac Visualizer",
        "Calibration Lab",
        "Yield Curve Market Data",
        "Nelson-Siegel NSS Calibration",
        "Credit Spread Calibration",
        "Bond Portfolio Analytics",
        "Research Notebook",
        "Reading Guide",
        "Model Validation",
    ]
)


with tabs[0]:
    st.markdown("<a id='risk-neutral-world'></a>", unsafe_allow_html=True)
    st.subheader("一、Risk Neutral World")
    st.write("真实世界 P 使用资产的实际期望收益率 mu；风险中性世界 Q 把漂移替换为无风险利率 r，用于定价。")
    observation("比较 P 与 Q 的终值均值差异，并观察 Q 下模拟均值是否接近 V0 exp(rT)。")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        rn_v0 = st.number_input("V0", value=100.0, min_value=0.01, step=5.0, key="rn_v0")
        rn_mu = st.slider("mu", -0.20, 0.40, 0.10, 0.01, key="rn_mu")
    with c2:
        rn_r = st.slider("r", -0.05, 0.20, 0.03, 0.005, key="rn_r")
        rn_sigma = st.slider("sigma", 0.01, 1.00, 0.25, 0.01, key="rn_sigma")
    with c3:
        rn_t = st.slider("T", 0.1, 10.0, 1.0, 0.1, key="rn_t")
        rn_paths = st.slider("paths", 50, 3000, 500, 50, key="rn_paths")
    with c4:
        rn_seed = st.number_input("seed", value=42, min_value=0, step=1, key="rn_seed")

    timeline_p, paths_p = simulate_gbm(rn_v0, rn_mu, rn_sigma, rn_t, rn_paths, rn_seed)
    timeline_q, paths_q = simulate_gbm(rn_v0, rn_r, rn_sigma, rn_t, rn_paths, rn_seed + 1)

    fig_rn = make_subplots(rows=1, cols=2, subplot_titles=("真实世界 P", "风险中性世界 Q"))
    for i in range(min(80, rn_paths)):
        fig_rn.add_trace(go.Scatter(x=timeline_p, y=paths_p[i], mode="lines", line=dict(color=COL["blue"], width=1), opacity=0.25, showlegend=False), row=1, col=1)
        fig_rn.add_trace(go.Scatter(x=timeline_q, y=paths_q[i], mode="lines", line=dict(color=COL["green"], width=1), opacity=0.25, showlegend=False), row=1, col=2)
    fig_rn.update_xaxes(title_text="Time")
    fig_rn.update_yaxes(title_text="Asset Value")
    show_chart(update_fig(fig_rn, "P vs Q 资产路径", 540), "risk_neutral_paths")

    ep_sim = float(np.mean(paths_p[:, -1]))
    eq_sim = float(np.mean(paths_q[:, -1]))
    ep_theory = rn_v0 * np.exp(rn_mu * rn_t)
    eq_theory = rn_v0 * np.exp(rn_r * rn_t)
    ep_err = (ep_sim / ep_theory - 1) if ep_theory else 0
    eq_err = (eq_sim / eq_theory - 1) if eq_theory else 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("E_P[V_T] 模拟", f"{ep_sim:,.4f}", f"{ep_err:.2%} vs 理论")
    m2.metric("V0 exp(mu T)", f"{ep_theory:,.4f}")
    m3.metric("E_Q[V_T] 模拟", f"{eq_sim:,.4f}", f"{eq_err:.2%} vs 理论")
    m4.metric("V0 exp(r T)", f"{eq_theory:,.4f}")

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=paths_p[:, -1], nbinsx=55, opacity=0.65, name="P: V_T", marker_color=COL["blue"]))
    fig_hist.add_trace(go.Histogram(x=paths_q[:, -1], nbinsx=55, opacity=0.65, name="Q: V_T", marker_color=COL["green"]))
    fig_hist.update_layout(barmode="overlay", xaxis_title="Terminal Asset Value", yaxis_title="Frequency")
    show_chart(update_fig(fig_hist, "终值分布：P vs Q", 500), "risk_neutral_terminal_distribution")

    frame_step = max(1, len(timeline_p) // 40)
    frames = []
    for idx in range(1, len(timeline_p), frame_step):
        traces = []
        for i in range(min(30, rn_paths)):
            traces.append(go.Scatter(x=timeline_p[:idx], y=paths_p[i, :idx], mode="lines", line=dict(color=COL["blue"], width=1), opacity=0.35))
            traces.append(go.Scatter(x=timeline_q[:idx], y=paths_q[i, :idx], mode="lines", line=dict(color=COL["green"], width=1), opacity=0.35))
        frames.append(go.Frame(data=traces, name=str(idx)))
    fig_anim = go.Figure(data=frames[-1].data if frames else [], frames=frames)
    fig_anim.update_layout(
        updatemenus=[{"type": "buttons", "buttons": [{"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 80}, "fromcurrent": True}]}]}],
        xaxis_title="Time",
        yaxis_title="Asset Value",
    )
    show_chart(update_fig(fig_anim, "资产路径生成动画", 520), "risk_neutral_animation")

    add_theory_notes(
        "风险中性世界",
        [r"dV=\mu Vdt+\sigma VdW^P", r"dV=rVdt+\sigma VdW^Q"],
        "P 测度用于描述真实资产增长和风险；Q 测度把风险溢价吸收到测度转换中，使贴现价格成为鞅。",
        "对应风险中性定价、鞅测度和蒙特卡洛模拟章节。",
    )


with tabs[1]:
    st.markdown("<a id='black-scholes-lab'></a>", unsafe_allow_html=True)
    st.subheader("二、Black-Scholes Lab")
    st.write("Black-Scholes 模型展示欧式期权闭式解、Greeks、价格曲面和隐含波动率反解。")
    observation("观察标的价格和波动率如何非线性影响期权价格与 Greeks。")
    st.latex(r"C=SN(d_1)-Ke^{-rT}N(d_2)")
    st.latex(r"P=Ke^{-rT}N(-d_2)-SN(-d_1)")
    add_derivation_block(
        "Black-Scholes PDE and Closed Form",
        [
            r"Assume stock dynamics under P: dS=\mu Sdt+\sigma SdW.",
            r"Apply Ito's lemma to option value V(S,t).",
            r"Construct hedged portfolio \Pi=V-\Delta S.",
            r"Choose \Delta=V_S to eliminate the stochastic dW term.",
            r"No arbitrage implies d\Pi=r\Pi dt, producing the Black-Scholes PDE.",
            r"Apply terminal boundary condition V(S,T)=\max(S-K,0) for a call.",
            r"Solve the PDE under Q to obtain C=SN(d_1)-Ke^{-rT}N(d_2).",
        ],
        "The key martingale argument is that once diffusion risk is hedged away, the remaining locally riskless portfolio must earn the money-market rate. This is why the physical drift mu drops out.",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        bs_s0 = st.number_input("S0", value=100.0, min_value=0.01, step=5.0, key="bs_s0")
    with c2:
        bs_k = st.number_input("K", value=100.0, min_value=0.01, step=5.0, key="bs_k")
    with c3:
        bs_r = st.slider("r", -0.05, 0.20, 0.03, 0.005, key="bs_r")
    with c4:
        bs_sigma = st.slider("sigma", 0.01, 1.00, 0.20, 0.01, key="bs_sigma")
    with c5:
        bs_t = st.slider("T", 0.05, 10.0, 1.0, 0.05, key="bs_t")

    bs_d1, bs_d2 = bs_d1_d2(bs_s0, bs_k, bs_r, bs_sigma, bs_t)
    call_price = float(black_scholes_price(bs_s0, bs_k, bs_r, bs_sigma, bs_t, "call"))
    put_price = float(black_scholes_price(bs_s0, bs_k, bs_r, bs_sigma, bs_t, "put"))
    greeks = black_scholes_greeks(bs_s0, bs_k, bs_r, bs_sigma, bs_t)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Call Price", f"{call_price:,.4f}")
    m2.metric("Put Price", f"{put_price:,.4f}")
    m3.metric("d1", f"{float(bs_d1):,.4f}")
    m4.metric("d2", f"{float(bs_d2):,.4f}")

    st.dataframe(
        [{"Option": option, **{k: round(float(v), 6) for k, v in values.items()}} for option, values in greeks.items()],
        width="stretch",
        hide_index=True,
    )

    iv1, iv2, iv3 = st.columns(3)
    with iv1:
        iv_type = st.selectbox("Option Type", ["call", "put"], key="bs_iv_type")
    with iv2:
        default_market = call_price if iv_type == "call" else put_price
        market_price = st.number_input("Market Price", value=float(default_market), min_value=0.0, step=0.1, key="bs_market_price")
    with iv3:
        iv = implied_volatility(market_price, bs_s0, bs_k, bs_r, bs_t, iv_type)
        st.metric("Implied Volatility", "无有效解" if iv is None else f"{iv:.4%}")

    s_grid = np.linspace(max(0.01, bs_s0 * 0.2), bs_s0 * 2.5, 140)
    call_curve = black_scholes_price(s_grid, bs_k, bs_r, bs_sigma, bs_t, "call")
    fig_call = go.Figure(go.Scatter(x=s_grid, y=call_curve, mode="lines", line=dict(color=COL["blue"], width=3)))
    fig_call.update_xaxes(title_text="S")
    fig_call.update_yaxes(title_text="Call Price")
    show_chart(update_fig(fig_call, "Call Price 对 S 的曲线", 500), "bs_call_curve")

    s_surface = np.linspace(max(0.01, bs_s0 * 0.3), bs_s0 * 2.2, 60)
    sigma_surface = np.linspace(0.02, 1.00, 60)
    ss, vv = np.meshgrid(s_surface, sigma_surface)
    price_surface = black_scholes_price(ss, bs_k, bs_r, vv, bs_t, "call")
    fig_surface = go.Figure(go.Surface(x=ss, y=vv, z=price_surface, colorscale="Viridis", colorbar=dict(title="Call")))
    fig_surface.update_layout(scene=dict(xaxis_title="S", yaxis_title="sigma", zaxis_title="Call Price"))
    show_chart(update_fig(fig_surface, "Call Price Surface", 650), "bs_call_surface")

    greek_name = st.selectbox("Greeks 热力图", ["Delta", "Gamma", "Vega", "Theta", "Rho"], key="bs_greek_surface")
    gs, gv, gz = bs_greek_surface(s_surface, sigma_surface, bs_k, bs_r, bs_t, greek_name)
    fig_greek = go.Figure(go.Heatmap(x=s_surface, y=sigma_surface, z=gz, colorscale="RdBu", colorbar=dict(title=greek_name)))
    fig_greek.update_xaxes(title_text="S")
    fig_greek.update_yaxes(title_text="sigma")
    show_chart(update_fig(fig_greek, f"{greek_name} Surface Heatmap", 540), f"bs_{greek_name.lower()}_heatmap")

    add_theory_notes(
        "Black-Scholes 期权定价",
        [r"d_1=\frac{\ln(S/K)+(r+\frac12\sigma^2)T}{\sigma\sqrt T}", r"d_2=d_1-\sigma\sqrt T"],
        "期权价格来自动态复制组合。Greeks 衡量价格对标的、波动率、时间和利率的局部敏感性。",
        "对应欧式期权定价、风险中性测度和 Greeks 风险管理章节。",
    )
    add_pricing_model_research_notes("Black-Scholes")


with tabs[2]:
    st.markdown("<a id='merton-credit-model'></a>", unsafe_allow_html=True)
    st.subheader("三、Merton Credit Model")
    st.write("Merton 模型把企业股权视为企业资产上的看涨期权，是结构化信用风险模型的核心。")
    observation("重点观察 V0 接近 D 时，违约概率和信用利差如何快速上升。")
    add_derivation_block(
        "Merton Structural Credit Pricing",
        [
            r"Assume firm asset value follows dV=rVdt+\sigma VdW^Q under the pricing measure.",
            r"Default at maturity occurs when V_T<D.",
            r"Equity payoff is E_T=\max(V_T-D,0), identical to a European call on firm assets.",
            r"Debt payoff is D_T=\min(V_T,D)=D-\max(D-V_T,0).",
            r"Price equity and debt by discounted Q expectations or Black-Scholes option formulas.",
            r"Risk-neutral PD is Q(V_T<D)=N(-d_2).",
            r"Credit spread is the yield premium that maps risky debt price back to face value.",
        ],
        "Under Q, default probability is a pricing probability, not a historical frequency. The martingale object is the discounted value of claims written on firm assets.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        mc_v0 = st.number_input("V0", value=100.0, min_value=0.01, step=5.0, key="mc_v0")
        mc_d = st.number_input("D", value=80.0, min_value=0.01, step=5.0, key="mc_d")
    with c2:
        mc_r = st.slider("r", -0.05, 0.20, 0.03, 0.005, key="mc_r")
        mc_sigma = st.slider("sigma", 0.01, 1.00, 0.30, 0.01, key="mc_sigma")
    with c3:
        mc_t = st.slider("T", 0.1, 10.0, 1.0, 0.1, key="mc_t")
        mc_paths = st.slider("paths", 100, 5000, 1000, 100, key="mc_paths")
    with c4:
        mc_seed = st.number_input("seed", value=7, min_value=0, step=1, key="mc_seed")

    mc_timeline, mc_paths_values = simulate_gbm(mc_v0, mc_r, mc_sigma, mc_t, mc_paths, mc_seed)
    mc_vt = mc_paths_values[:, -1]
    default_mask = mc_vt < mc_d
    mc = merton_values(mc_v0, mc_d, mc_r, mc_sigma, mc_t)
    sim_pd = float(np.mean(default_mask))

    fig_merton = go.Figure()
    for i in range(min(160, mc_paths)):
        fig_merton.add_trace(
            go.Scatter(
                x=mc_timeline,
                y=mc_paths_values[i],
                mode="lines",
                line=dict(color=COL["red"] if default_mask[i] else COL["blue"], width=1),
                opacity=0.28,
                showlegend=False,
            )
        )
    fig_merton.add_trace(go.Scatter(x=[mc_timeline[0], mc_timeline[-1]], y=[mc_d, mc_d], mode="lines", line=dict(color=COL["orange"], width=2, dash="dash"), name="D"))
    fig_merton.update_xaxes(title_text="Time")
    fig_merton.update_yaxes(title_text="Asset Value")
    show_chart(update_fig(fig_merton, "企业资产路径：红色为违约路径", 560), "merton_paths")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("PD=N(-d2)", f"{mc['pd']:.2%}", f"模拟 {sim_pd:.2%}")
    m2.metric("Equity", f"{mc['equity']:,.4f}")
    m3.metric("Debt", f"{mc['debt']:,.4f}")
    m4.metric("Credit Spread", f"{mc['spread'] * 10000:,.2f} bps")
    m5.metric("Recovery / LGD", f"{mc['recovery']:.2%} / {mc['lgd']:.2%}")
    d1c, d2c = st.columns(2)
    d1c.metric("d1", f"{mc['d1']:.4f}")
    d2c.metric("d2", f"{mc['d2']:.4f}")

    fig_vt = go.Figure()
    fig_vt.add_trace(go.Histogram(x=mc_vt, nbinsx=60, marker_color=COL["blue"], opacity=0.72, name="V_T"))
    fig_vt.add_vrect(x0=min(mc_vt.min(), 0), x1=mc_d, fillcolor=COL["red"], opacity=0.25, line_width=0, annotation_text="Default Region: V_T < D")
    fig_vt.update_xaxes(title_text="V_T")
    fig_vt.update_yaxes(title_text="Frequency")
    show_chart(update_fig(fig_vt, "企业资产终值分布与违约区域", 500), "merton_terminal_distribution")

    fig_cap = go.Figure()
    fig_cap.add_trace(go.Bar(x=["Assets V0"], y=[mc_v0], name="Assets", marker_color=COL["green"]))
    fig_cap.add_trace(go.Bar(x=["Capital Structure"], y=[mc["debt"]], name="Debt", marker_color=COL["purple"]))
    fig_cap.add_trace(go.Bar(x=["Capital Structure"], y=[mc["equity"]], name="Equity", marker_color=COL["blue"]))
    fig_cap.update_layout(barmode="stack", yaxis_title="Value")
    show_chart(update_fig(fig_cap, "企业资本结构：资产 = 债务 + 股权", 460), "merton_capital_structure")

    sigmas = np.linspace(0.05, 1.0, 100)
    v0s = np.linspace(max(1.0, mc_v0 * 0.45), mc_v0 * 1.65, 100)
    ds = np.linspace(max(1.0, mc_d * 0.45), mc_d * 1.65, 100)
    pd_sigma = [merton_values(mc_v0, mc_d, mc_r, x, mc_t)["pd"] * 100 for x in sigmas]
    pd_v0 = [merton_values(x, mc_d, mc_r, mc_sigma, mc_t)["pd"] * 100 for x in v0s]
    pd_d = [merton_values(mc_v0, x, mc_r, mc_sigma, mc_t)["pd"] * 100 for x in ds]
    sp_sigma = [merton_values(mc_v0, mc_d, mc_r, x, mc_t)["spread"] * 10000 for x in sigmas]
    sp_v0 = [merton_values(x, mc_d, mc_r, mc_sigma, mc_t)["spread"] * 10000 for x in v0s]
    fig_sens = make_subplots(rows=2, cols=3, subplot_titles=("PD vs Sigma", "PD vs V0", "PD vs D", "Credit Spread vs Sigma", "Credit Spread vs V0", ""))
    fig_sens.add_trace(go.Scatter(x=sigmas, y=pd_sigma, line=dict(color=COL["red"]), name="PD"), row=1, col=1)
    fig_sens.add_trace(go.Scatter(x=v0s, y=pd_v0, line=dict(color=COL["red"]), name="PD"), row=1, col=2)
    fig_sens.add_trace(go.Scatter(x=ds, y=pd_d, line=dict(color=COL["red"]), name="PD"), row=1, col=3)
    fig_sens.add_trace(go.Scatter(x=sigmas, y=sp_sigma, line=dict(color=COL["orange"]), name="Spread"), row=2, col=1)
    fig_sens.add_trace(go.Scatter(x=v0s, y=sp_v0, line=dict(color=COL["orange"]), name="Spread"), row=2, col=2)
    fig_sens.update_yaxes(title_text="PD (%)", row=1)
    fig_sens.update_yaxes(title_text="Spread (bps)", row=2)
    show_chart(update_fig(fig_sens, "Merton 参数敏感性分析", 720), "merton_sensitivity")

    add_theory_notes(
        "Merton 结构化信用模型",
        [r"E_0=V_0N(d_1)-De^{-rT}N(d_2)", r"D_0=V_0-E_0", r"PD=N(-d_2)"],
        "股权 = 企业资产上的看涨期权；债务 = 无风险债券 - 对企业资产的看跌期权；信用利差来自违约风险和回收不确定性。",
        "对应结构化信用风险、期权思想解释资本结构和信用利差分解章节。",
    )
    add_reading_references(
        [
            "Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates.",
            "Black, F. and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities.",
            "Bielecki, T. R. and Rutkowski, M. Credit Risk: Modeling, Valuation and Hedging. Structural models sections.",
            "Shreve, S. Stochastic Calculus for Finance II. Risk-neutral pricing chapters.",
        ]
    )
    add_pricing_model_research_notes("Merton Credit")


with tabs[3]:
    st.subheader("四、Credit Spread Curve")
    st.write("用 Merton 模型在不同期限上计算债务价值、违约概率和信用利差期限结构。")
    observation("调节 V0/D 和 sigma，观察信用利差期限结构是否出现驼峰形。")
    add_derivation_block(
        "From Defaultable Debt Value to Credit Spread",
        [
            r"在风险中性测度下设企业资产满足 dV_t=rV_tdt+\sigma V_tdW_t^Q。",
            r"到期债务回收为 min(V_T,D)，所以 D_0=e^{-rT}E^Q[min(V_T,D)]。",
            r"把债务写成无风险债券减去违约看跌期权：D_0=De^{-rT}-Put(V_0,D,r,\sigma,T)。",
            r"定义 risky yield y(T) 使 D_0=D e^{-y(T)T}，信用利差为 s(T)=y(T)-r。",
            r"曲线形状由杠杆 V_0/D、波动率 sigma 和到期时间 T 共同决定。",
        ],
        "信用利差不是外生常数，而是企业资产分布左尾、回收结构和贴现共同决定的内生价格。驼峰形曲线通常说明短中期违约边界附近的边际风险最强。",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cs_v0 = st.number_input("V0", value=100.0, min_value=0.01, step=5.0, key="cs_v0")
    with c2:
        cs_d = st.number_input("D", value=95.0, min_value=0.01, step=5.0, key="cs_d")
    with c3:
        cs_r = st.slider("r", -0.05, 0.20, 0.03, 0.005, key="cs_r")
    with c4:
        cs_sigma = st.slider("sigma", 0.01, 1.00, 0.30, 0.01, key="cs_sigma")

    maturities = np.linspace(0.1, 30.0, 240)
    cs_vals = [merton_values(cs_v0, cs_d, cs_r, cs_sigma, x) for x in maturities]
    spreads = np.array([x["spread"] * 10000 for x in cs_vals])
    debts = np.array([x["debt"] for x in cs_vals])
    pds = np.array([x["pd"] * 100 for x in cs_vals])

    if detect_hump(spreads):
        st.success("Hump-shaped Credit Curve Detected")
    else:
        st.info("当前参数下未检测到明显驼峰形信用利差曲线。尝试让 V0 更接近 D 或提高 sigma。")

    fig_spread = go.Figure(go.Scatter(x=maturities, y=spreads, mode="lines", line=dict(color=COL["green"], width=3), name="Credit Spread"))
    fig_spread.update_xaxes(title_text="Maturity T")
    fig_spread.update_yaxes(title_text="Credit Spread (bps)")
    show_chart(update_fig(fig_spread, "Merton 信用利差期限结构", 540), "credit_spread_curve")

    fig_pd = go.Figure(go.Scatter(x=maturities, y=pds, mode="lines", line=dict(color=COL["red"], width=3), name="PD(T)"))
    fig_pd.update_xaxes(title_text="Maturity T")
    fig_pd.update_yaxes(title_text="PD(T) (%)")
    show_chart(update_fig(fig_pd, "PD Term Structure", 500), "pd_term_structure")

    fig_debt = go.Figure(go.Scatter(x=maturities, y=debts, mode="lines", line=dict(color=COL["purple"], width=3), name="Debt Value"))
    fig_debt.update_xaxes(title_text="Maturity T")
    fig_debt.update_yaxes(title_text="Debt Value")
    show_chart(update_fig(fig_debt, "Debt Value Term Structure", 500), "debt_value_term_structure")

    heat_maturities, sigma_grid, heat = cached_spread_heatmap(cs_v0, cs_d, cs_r)
    fig_heat = go.Figure(go.Heatmap(x=heat_maturities, y=sigma_grid, z=heat, colorscale="Turbo", colorbar=dict(title="bps")))
    fig_heat.update_xaxes(title_text="T")
    fig_heat.update_yaxes(title_text="Sigma")
    show_chart(update_fig(fig_heat, "Spread Heatmap: T × Sigma", 560), "spread_heatmap")

    add_theory_notes(
        "信用利差期限结构",
        [r"s(T)=-\frac{1}{T}\ln\left(\frac{D_0(T)}{D}\right)-r", r"PD(T)=N(-d_2(T))"],
        "当公司接近违约边界时，中短期限违约风险可能最突出，形成驼峰形利差曲线。",
        "对应信用利差期限结构、违约概率期限结构和结构化模型校准章节。",
    )
    add_reading_references(
        [
            "Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates.",
            "Duffie, D. and Singleton, K. J. Credit Risk: Pricing, Measurement, and Management. Chapters on structural credit models.",
            "Lando, D. Credit Risk Modeling. Sections on structural models and defaultable bond pricing.",
            "Hull, J. Options, Futures, and Other Derivatives. Credit risk chapters for practitioner intuition.",
        ]
    )


with tabs[4]:
    st.subheader("五、Vasicek Interest Rate Model")
    st.write("Vasicek 是高斯均值回复短端利率模型，解析债券价格简单，但短端利率可能为负。")
    observation("观察均值回复速度 kappa 和长期均值 theta 如何改变收益率曲线形状。")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        va_r0 = st.slider("r0", -0.05, 0.15, 0.03, 0.005, key="va_r0")
        va_kappa = st.slider("kappa", 0.05, 3.00, 0.60, 0.05, key="va_kappa")
    with c2:
        va_theta = st.slider("theta", -0.02, 0.15, 0.05, 0.005, key="va_theta")
        va_sigma_r = st.slider("sigma_r", 0.001, 0.100, 0.015, 0.001, key="va_sigma_r")
    with c3:
        va_t = st.slider("T", 0.5, 30.0, 10.0, 0.5, key="va_t")
        va_paths = st.slider("paths", 50, 3000, 500, 50, key="va_paths")
    with c4:
        va_seed = st.number_input("seed", value=123, min_value=0, step=1, key="va_seed")
        dist_t = st.slider("分布时点", 0.1, float(va_t), min(5.0, float(va_t)), 0.1, key="va_dist_t")

    va_timeline, rates = vasicek_paths(va_r0, va_kappa, va_theta, va_sigma_r, va_t, va_paths, va_seed)
    show_chart(plot_paths(va_timeline, rates * 100, "Vasicek 短端利率路径", COL["blue"], "Short Rate (%)", 100), "vasicek_rate_paths")

    curve_maturities = np.linspace(0.1, 30.0, 240)
    zero_prices = vasicek_zero_coupon_price(va_r0, va_kappa, va_theta, va_sigma_r, curve_maturities)
    yields = -np.log(zero_prices) / curve_maturities
    target_t, duration, mod_duration, convexity = bond_risk_measures(zero_prices, curve_maturities)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Duration @ {target_t:.1f}Y", f"{duration:.4f}")
    m2.metric("Modified Duration", f"{mod_duration:.4f}")
    m3.metric("Convexity", f"{convexity:.4f}")

    idx = int(np.argmin(np.abs(va_timeline - dist_t)))
    fig_dist = go.Figure(go.Histogram(x=rates[:, idx] * 100, nbinsx=55, marker_color=COL["blue"], opacity=0.75))
    fig_dist.update_xaxes(title_text=f"r({va_timeline[idx]:.2f}) (%)")
    fig_dist.update_yaxes(title_text="Frequency")
    show_chart(update_fig(fig_dist, "任意时点利率分布", 480), "vasicek_rate_distribution")

    fig_yield = go.Figure(go.Scatter(x=curve_maturities, y=yields * 100, mode="lines", line=dict(color=COL["green"], width=3)))
    fig_yield.update_xaxes(title_text="Maturity T")
    fig_yield.update_yaxes(title_text="Yield (%)")
    show_chart(update_fig(fig_yield, "当前收益率曲线 y(0,T)", 500), "vasicek_yield_curve")

    fig_zero = go.Figure(go.Scatter(x=curve_maturities, y=zero_prices, mode="lines", line=dict(color=COL["purple"], width=3)))
    fig_zero.update_xaxes(title_text="Maturity T")
    fig_zero.update_yaxes(title_text="Zero-coupon Bond Price")
    show_chart(update_fig(fig_zero, "Vasicek 零息债价格曲线", 500), "vasicek_zero_prices")

    theta_frames = np.linspace(max(-0.02, va_theta - 0.04), min(0.15, va_theta + 0.04), 25)
    frames = []
    for th in theta_frames:
        p = vasicek_zero_coupon_price(va_r0, va_kappa, th, va_sigma_r, curve_maturities)
        frames.append(go.Frame(data=[go.Scatter(x=curve_maturities, y=-np.log(p) / curve_maturities * 100)], name=f"{th:.3f}"))
    fig_theta = go.Figure(data=frames[len(frames) // 2].data, frames=frames)
    fig_theta.update_layout(updatemenus=[{"type": "buttons", "buttons": [{"label": "Play theta", "method": "animate", "args": [None, {"frame": {"duration": 120}, "fromcurrent": True}]}]}])
    fig_theta.update_xaxes(title_text="Maturity T")
    fig_theta.update_yaxes(title_text="Yield (%)")
    show_chart(update_fig(fig_theta, "theta 变化下的收益率曲线动画", 520), "vasicek_theta_animation")

    add_theory_notes(
        "Vasicek 利率模型",
        [r"dr=\kappa(\theta-r)dt+\sigma_r dW", r"P(0,T)=\exp(A(T)-B(T)r_0)"],
        "Vasicek 的优势是解析性强，适合教学和基准曲线实验；缺点是高斯分布允许负利率。",
        "对应短端利率模型、均值回复、零息债定价和期限结构章节。",
    )


with tabs[5]:
    st.subheader("六、CIR Interest Rate Model")
    st.write("CIR 模型使用平方根扩散项，利率越低波动越小，理论上更适合避免负利率。")
    observation("比较 CIR 与 Vasicek 的路径，重点看 CIR 的非负利率约束。")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cir_r0 = st.slider("r0", 0.001, 0.15, 0.03, 0.005, key="cir_r0")
        cir_kappa = st.slider("kappa", 0.05, 3.00, 0.70, 0.05, key="cir_kappa")
    with c2:
        cir_theta = st.slider("theta", 0.001, 0.15, 0.05, 0.005, key="cir_theta")
        cir_sigma = st.slider("sigma", 0.001, 0.50, 0.10, 0.005, key="cir_sigma")
    with c3:
        cir_t = st.slider("T", 0.5, 30.0, 10.0, 0.5, key="cir_t")
        cir_paths_n = st.slider("paths", 50, 3000, 500, 50, key="cir_paths")
    with c4:
        cir_seed = st.number_input("seed", value=321, min_value=0, step=1, key="cir_seed")

    cir_timeline, cir_rates = cir_paths(cir_r0, cir_kappa, cir_theta, cir_sigma, cir_t, cir_paths_n, cir_seed)
    vas_timeline, vas_rates = vasicek_paths(cir_r0, cir_kappa, cir_theta, cir_sigma, cir_t, cir_paths_n, cir_seed)
    show_chart(plot_paths(cir_timeline, cir_rates * 100, "CIR 短端利率路径", COL["green"], "Short Rate (%)", 100), "cir_rate_paths")

    cir_maturities = np.linspace(0.1, 30.0, 240)
    cir_prices = cir_zero_coupon_price(cir_r0, cir_kappa, cir_theta, cir_sigma, cir_maturities)
    cir_yields = -np.log(cir_prices) / cir_maturities
    vas_prices_cmp = vasicek_zero_coupon_price(cir_r0, cir_kappa, cir_theta, cir_sigma, cir_maturities)
    vas_yields_cmp = -np.log(vas_prices_cmp) / cir_maturities

    fig_cir_y = go.Figure()
    fig_cir_y.add_trace(go.Scatter(x=cir_maturities, y=cir_yields * 100, mode="lines", line=dict(color=COL["green"], width=3), name="CIR"))
    fig_cir_y.add_trace(go.Scatter(x=cir_maturities, y=vas_yields_cmp * 100, mode="lines", line=dict(color=COL["blue"], width=3), name="Vasicek"))
    fig_cir_y.update_xaxes(title_text="Maturity T")
    fig_cir_y.update_yaxes(title_text="Yield (%)")
    show_chart(update_fig(fig_cir_y, "CIR 与 Vasicek 收益率曲线对比", 520), "cir_vasicek_yield_compare")

    fig_cir_p = go.Figure(go.Scatter(x=cir_maturities, y=cir_prices, mode="lines", line=dict(color=COL["purple"], width=3)))
    fig_cir_p.update_xaxes(title_text="Maturity T")
    fig_cir_p.update_yaxes(title_text="Zero-coupon Bond Price")
    show_chart(update_fig(fig_cir_p, "CIR 零息债价格", 500), "cir_zero_prices")

    neg_vas = float(np.mean(vas_rates < 0))
    neg_cir = float(np.mean(cir_rates < 0))
    st.warning(f"Vasicek 可能出现负利率：当前模拟负利率比例 {neg_vas:.2%}。CIR 经 full truncation 后负利率比例 {neg_cir:.2%}。")

    add_theory_notes(
        "CIR 利率模型",
        [r"dr=\kappa(\theta-r)dt+\sigma\sqrt r dW", r"2\kappa\theta\geq \sigma^2\quad \text{Feller condition}"],
        "CIR 的波动率与利率水平相关，低利率时波动收敛；相比 Vasicek，更自然地表达非负利率环境。",
        "对应平方根扩散、Feller 条件、短端利率模型比较章节。",
    )


with tabs[6]:
    st.markdown("<a id='term-structure-pde'></a>", unsafe_allow_html=True)
    st.subheader("七、Term Structure PDE")
    st.write("期限结构 PDE 来自无套利定价。这里用债券价格曲面 P(r,T) 展示利率水平和期限对债券价格的共同影响。")
    observation("观察利率 r 上升时债券价格曲面如何下降，以及期限 T 如何放大敏感性。")
    st.latex(r"F_t+(\mu-\lambda\sigma)F_r+\frac{1}{2}\sigma^2F_{rr}-rF=0")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        pde_kappa = st.slider("kappa", 0.05, 3.0, 0.60, 0.05, key="pde_kappa")
        pde_theta = st.slider("theta", -0.02, 0.15, 0.05, 0.005, key="pde_theta")
    with c2:
        pde_sigma = st.slider("sigma", 0.001, 0.12, 0.02, 0.001, key="pde_sigma")
        pde_lambda = st.slider("lambda", -2.0, 2.0, 0.0, 0.1, key="pde_lambda")
    with c3:
        r_min = st.slider("r min", -0.05, 0.05, -0.02, 0.005, key="pde_r_min")
        r_max = st.slider("r max", 0.05, 0.30, 0.15, 0.005, key="pde_r_max")
    with c4:
        pde_t_max = st.slider("T max", 1.0, 30.0, 15.0, 1.0, key="pde_t_max")

    effective_theta = pde_theta - pde_lambda * pde_sigma / max(pde_kappa, 1e-8)
    rr, tt, surface = cached_vasicek_surface(pde_kappa, effective_theta, pde_sigma, r_min, r_max, pde_t_max)
    fig_pde = go.Figure(go.Surface(x=rr, y=tt, z=surface, colorscale="Viridis", colorbar=dict(title="P(r,T)")))
    fig_pde.update_layout(scene=dict(xaxis_title="r", yaxis_title="T", zaxis_title="Bond Price"))
    theta_frame_values = np.linspace(max(-0.03, effective_theta - 0.04), min(0.16, effective_theta + 0.04), 20)
    fig_pde.frames = [
        go.Frame(data=[go.Surface(x=rr, y=tt, z=vasicek_zero_coupon_price(rr, pde_kappa, th, pde_sigma, tt), colorscale="Viridis")], name=f"{th:.3f}")
        for th in theta_frame_values
    ]
    fig_pde.update_layout(updatemenus=[{"type": "buttons", "buttons": [{"label": "Play surface", "method": "animate", "args": [None, {"frame": {"duration": 120}, "fromcurrent": True}]}]}])
    show_chart(update_fig(fig_pde, "债券价格曲面 P(r,T) 动画", 700), "term_structure_pde_surface")

    add_theory_notes(
        "Term Structure PDE",
        [r"F_t+(\mu-\lambda\sigma)F_r+\frac12\sigma^2F_{rr}-rF=0", r"P(r,T)=\exp(A(T)-B(T)r)"],
        "PDE 中的漂移项经过市场价格风险 lambda 调整；无套利要求所有利率衍生品在风险中性测度下以短端利率贴现。",
        "对应无套利定价、Feynman-Kac、短端利率期限结构 PDE 章节。",
    )
    add_pricing_model_research_notes("Vasicek / Bond PDE")


with tabs[7]:
    st.markdown("<a id='ito-formula-visualizer'></a>", unsafe_allow_html=True)
    st.subheader("八、Ito Formula Visualizer")
    st.write("本模块用路径级仿真展示 Ito 公式中最容易被忽略的二次变差项。对研究生金融工程课程而言，这是从随机微积分进入衍生品定价的核心桥梁。")
    observation("观察 W_t² 与 2∫W dW + t 的路径级贴合，以及离散误差随步数变化。")
    st.latex(r"d(W_t^2)=2W_t\,dW_t+dt")
    st.latex(r"W_t^2=2\int_0^t W_s\,dW_s+t")
    add_derivation_block(
        "Why Ito Has an Extra dt Term",
        [
            r"从离散增量开始：\Delta(W^2)=2W_t\Delta W+(\Delta W)^2。",
            r"布朗运动增量满足 \Delta W=O(\sqrt{\Delta t})，所以 (\Delta W)^2=O(\Delta t)。",
            r"当网格加密时，\sum(\Delta W)^2 \rightarrow t，这就是 quadratic variation。",
            r"因此普通链式法则失效，Ito 链式法则必须保留二阶项。",
            r"对 f(W)=W^2，得到 df=2W\,dW+\frac{1}{2}\cdot 2\,dt。",
        ],
        "衍生品定价中的 PDE、delta hedging 和风险中性漂移调整都依赖同一个思想：随机过程的一阶随机项和二阶变差项在连续极限中同时重要。",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ito_t = st.slider("T", 0.25, 5.0, 1.0, 0.25, key="ito_t")
    with c2:
        ito_steps = st.slider("steps", 50, 2000, 400, 50, key="ito_steps")
    with c3:
        ito_paths = st.slider("paths", 1, 200, 40, 1, key="ito_paths")
    with c4:
        ito_seed = st.number_input("seed", value=2024, min_value=0, step=1, key="ito_seed")

    ito_time, ito_w, ito_dw = simulate_brownian(ito_t, ito_steps, ito_paths, ito_seed)
    ito_int = ito_integral_left(ito_w, ito_dw)
    lhs = ito_w**2
    rhs = 2 * ito_int + ito_time
    error = lhs - rhs

    m1, m2, m3 = st.columns(3)
    m1.metric("Mean |Ito Error| at T", f"{np.mean(np.abs(error[:, -1])):.6f}")
    m2.metric("E[W_T^2]", f"{np.mean(lhs[:, -1]):.6f}", f"Theory T={ito_t:.2f}")
    m3.metric("E[2∫W dW]", f"{np.mean((2 * ito_int)[:, -1]):.6f}", "Theory 0")

    fig_ito = make_subplots(rows=1, cols=3, subplot_titles=("Brownian Motion W_t", "W_t^2", "2∫W dW + t"))
    for i in range(min(30, ito_paths)):
        fig_ito.add_trace(go.Scatter(x=ito_time, y=ito_w[i], mode="lines", line=dict(color=COL["blue"], width=1), opacity=0.35, showlegend=False), row=1, col=1)
        fig_ito.add_trace(go.Scatter(x=ito_time, y=lhs[i], mode="lines", line=dict(color=COL["green"], width=1), opacity=0.35, showlegend=False), row=1, col=2)
        fig_ito.add_trace(go.Scatter(x=ito_time, y=rhs[i], mode="lines", line=dict(color=COL["orange"], width=1), opacity=0.35, showlegend=False), row=1, col=3)
    fig_ito.update_xaxes(title_text="t")
    show_chart(update_fig(fig_ito, "Ito Formula Pathwise Verification", 540), "ito_formula_paths")

    fig_err = go.Figure()
    fig_err.add_trace(go.Scatter(x=ito_time, y=np.mean(np.abs(error), axis=0), mode="lines", line=dict(color=COL["red"], width=3), name="Mean Absolute Error"))
    fig_err.update_xaxes(title_text="t")
    fig_err.update_yaxes(title_text="Mean |W_t² - (2∫W dW + t)|")
    show_chart(update_fig(fig_err, "Ito 公式离散误差", 460), "ito_error")

    frame_step = max(1, len(ito_time) // 45)
    frames = []
    for idx in range(2, len(ito_time), frame_step):
        frames.append(
            go.Frame(
                data=[
                    go.Scatter(x=ito_time[:idx], y=lhs[0, :idx], mode="lines", line=dict(color=COL["green"], width=3), name="W_t²"),
                    go.Scatter(x=ito_time[:idx], y=rhs[0, :idx], mode="lines", line=dict(color=COL["orange"], width=3), name="2∫W dW + t"),
                ],
                name=str(idx),
            )
        )
    fig_ito_anim = go.Figure(data=frames[-1].data if frames else [], frames=frames)
    fig_ito_anim.update_layout(updatemenus=[{"type": "buttons", "buttons": [{"label": "Play", "method": "animate", "args": [None, {"frame": {"duration": 80}, "fromcurrent": True}]}]}])
    fig_ito_anim.update_xaxes(title_text="t")
    fig_ito_anim.update_yaxes(title_text="Value")
    show_chart(update_fig(fig_ito_anim, "Ito Formula Dynamic Verification", 500), "ito_dynamic_verification")

    st.markdown("**Graduate note.** In ordinary calculus, the quadratic variation term vanishes. For Brownian motion, quadratic variation converges to time, so the extra `dt` term is not a numerical artifact but the mathematical source of Ito correction.")
    add_reading_references(
        [
            "Shreve, S. Stochastic Calculus for Finance II. Chapters 3-4 on Brownian motion and Ito's formula.",
            "Oksendal, B. Stochastic Differential Equations. Ito formula and quadratic variation sections.",
            "Karatzas, I. and Shreve, S. Brownian Motion and Stochastic Calculus. Chapters on stochastic integration.",
            "Bjork, T. Arbitrage Theory in Continuous Time. Early chapters linking Ito calculus to pricing.",
        ]
    )


with tabs[8]:
    st.markdown("<a id='bond-pricing-pde-visualizer'></a>", unsafe_allow_html=True)
    st.subheader("九、Bond Pricing PDE Visualizer")
    st.write("本模块聚焦 Vasicek 债券定价 PDE。参数改变会实时改变 affine bond price surface，从而连接 PDE、风险中性测度和期限结构。")
    observation("观察 PDE 解出的 P(r,T) 曲面如何随 kappa、theta 和 sigma 改变。")
    st.latex(r"P_t+\kappa(\theta-r)P_r+\frac{1}{2}\sigma^2P_{rr}-rP=0,\quad P(r,0)=1")
    st.latex(r"P(r,T)=\exp(A(T)-B(T)r)")
    add_derivation_block(
        "From Short Rate Dynamics to Bond Price PDE",
        [
            r"设短端利率为状态变量：dr=\kappa(\theta-r)dt+\sigma dW^Q。",
            r"零息债价格写成函数 P=P(r,\tau)，其中 \tau 是剩余期限。",
            r"对 P(r,\tau) 应用 Ito 公式，得到含 P_r 和 P_{rr} 的随机微分。",
            r"无套利要求贴现债券价格在 Q 测度下为鞅，漂移项必须等于 rP。",
            r"整理漂移项得到 Vasicek bond pricing PDE，并用 exponential-affine guess P=\exp(A-B r) 解出 A 和 B。",
        ],
        "这一步把随机微积分、无套利和期限结构连接起来：PDE 是局部限制，affine 解是模型结构给出的全局价格曲面。",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        bpd_kappa = st.slider("kappa", 0.05, 3.0, 0.65, 0.05, key="bpd_kappa")
        bpd_theta = st.slider("theta", -0.02, 0.16, 0.045, 0.005, key="bpd_theta")
    with c2:
        bpd_sigma = st.slider("sigma", 0.001, 0.12, 0.018, 0.001, key="bpd_sigma")
        bpd_r0 = st.slider("r0", -0.05, 0.18, 0.03, 0.005, key="bpd_r0")
    with c3:
        bpd_r_min = st.slider("r grid min", -0.08, 0.05, -0.02, 0.005, key="bpd_r_min")
        bpd_r_max = st.slider("r grid max", 0.06, 0.30, 0.16, 0.005, key="bpd_r_max")
    with c4:
        bpd_t_max = st.slider("T max", 2.0, 40.0, 20.0, 1.0, key="bpd_t_max")

    bpd_rr, bpd_tt, bpd_surface = cached_vasicek_surface(bpd_kappa, bpd_theta, bpd_sigma, bpd_r_min, bpd_r_max, bpd_t_max)
    fig_bpd = go.Figure(go.Surface(x=bpd_rr, y=bpd_tt, z=bpd_surface, colorscale="Viridis", colorbar=dict(title="P")))
    fig_bpd.update_layout(scene=dict(xaxis_title="short rate r", yaxis_title="maturity T", zaxis_title="P(r,T)"))
    show_chart(update_fig(fig_bpd, "Vasicek Bond Price Surface P(r,T)", 680), "bond_pricing_pde_surface")

    bpd_curve_t = np.linspace(0.1, bpd_t_max, 200)
    bpd_prices = vasicek_zero_coupon_price(bpd_r0, bpd_kappa, bpd_theta, bpd_sigma, bpd_curve_t)
    fig_bpd_curve = go.Figure()
    fig_bpd_curve.add_trace(go.Scatter(x=bpd_curve_t, y=bpd_prices, line=dict(color=COL["purple"], width=3), name="P(0,T)"))
    fig_bpd_curve.add_trace(go.Scatter(x=bpd_curve_t, y=-np.log(bpd_prices) / bpd_curve_t * 100, line=dict(color=COL["green"], width=3), name="Yield (%)", yaxis="y2"))
    fig_bpd_curve.update_layout(yaxis=dict(title="Bond Price"), yaxis2=dict(title="Yield (%)", overlaying="y", side="right"))
    fig_bpd_curve.update_xaxes(title_text="Maturity T")
    show_chart(update_fig(fig_bpd_curve, "PDE Implied Price and Yield Curves", 500), "bond_pricing_pde_curves")

    st.markdown("**Graduate note.** The PDE is the local no-arbitrage restriction. The affine solution is useful because the infinite-dimensional yield curve is summarized by a small state vector: the short rate and model parameters.")
    add_reading_references(
        [
            "Vasicek, O. (1977). An Equilibrium Characterization of the Term Structure.",
            "Duffie, D. Dynamic Asset Pricing Theory. Term structure and affine models chapters.",
            "Brigo, D. and Mercurio, F. Interest Rate Models: Theory and Practice. Short-rate model chapters.",
            "Bjork, T. Arbitrage Theory in Continuous Time. Interest-rate PDE derivations.",
        ]
    )


with tabs[9]:
    st.markdown("<a id='merton-credit-surface'></a>", unsafe_allow_html=True)
    st.subheader("十、Merton Credit Surface")
    st.write("本模块把 Merton 模型从单点计算推广为二维风险地图：横轴是资产覆盖倍数 V0/D，纵轴是期限 T，高度分别为违约概率和信用利差。")
    observation("关注 V0/D 接近 1 的区域，这是信用风险最非线性的边界层。")
    st.latex(r"d_2=\frac{\ln(V_0/D)+(r-\frac12\sigma^2)T}{\sigma\sqrt T},\quad PD=N(-d_2)")
    st.latex(r"s(T)=-\frac{1}{T}\ln\left(\frac{D_0(T)}{D}\right)-r")
    add_derivation_block(
        "From Leverage Ratio to PD and Credit Spread Surfaces",
        [
            r"在 Q 测度下，\ln(V_T/D) 正态分布，均值包含 (r-\frac12\sigma^2)T。",
            r"违约事件 V_T<D 等价于 \ln(V_T/D)<0，因此 PD=N(-d_2)。",
            r"资产覆盖倍数 V_0/D 是结构化模型中的核心状态变量，决定企业离违约边界的距离。",
            r"股权是 call option，债务是 V_0-equity，也可写成无风险债券减 put option。",
            r"信用利差曲面把债务价格转换为 implied risky yield，再减去无风险利率。",
        ],
        "PD surface 展示物理边界附近的左尾概率；spread surface 展示市场价格如何把左尾概率、贴现和回收嵌入一个收益率补偿。",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        mcs_d = st.number_input("Debt Face Value D", value=100.0, min_value=1.0, step=5.0, key="mcs_d")
    with c2:
        mcs_r = st.slider("r", -0.02, 0.15, 0.03, 0.005, key="mcs_r")
    with c3:
        mcs_sigma = st.slider("sigma", 0.05, 1.20, 0.35, 0.01, key="mcs_sigma")

    lev_mesh, mat_mesh, pd_surface, spread_surface = cached_merton_credit_surfaces(mcs_d, mcs_r, mcs_sigma)

    st.markdown("#### Merton PD Surface")
    st.markdown("PD surface isolates the probability statement: how much probability mass lies below the debt boundary at maturity.")
    fig_pd_surface = go.Figure(go.Surface(x=lev_mesh, y=mat_mesh, z=pd_surface, colorscale="Reds", colorbar=dict(title="PD %")))
    fig_pd_surface.update_layout(scene=dict(xaxis_title="V0 / D", yaxis_title="T", zaxis_title="PD (%)"))
    show_chart(update_fig(fig_pd_surface, "3D PD(V0/D, T)", 650), "merton_pd_surface")

    st.markdown("#### Credit Spread Surface")
    st.markdown("Credit spread surface converts the same structural balance-sheet risk into a market-implied yield compensation.")
    fig_sp_surface = go.Figure(go.Surface(x=lev_mesh, y=mat_mesh, z=spread_surface, colorscale="Turbo", colorbar=dict(title="bps")))
    fig_sp_surface.update_layout(scene=dict(xaxis_title="V0 / D", yaxis_title="T", zaxis_title="Credit Spread (bps)"))
    show_chart(update_fig(fig_sp_surface, "3D CreditSpread(V0/D, T)", 650), "merton_credit_spread_surface")

    st.markdown("**Graduate note.** The region near `V0/D = 1` is the economically interesting boundary layer: small changes in volatility, leverage, or maturity can produce nonlinear changes in credit spreads.")
    add_reading_references(
        [
            "Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates.",
            "Black, F. and Cox, J. C. (1976). Valuing Corporate Securities: Some Effects of Bond Indenture Provisions.",
            "Lando, D. Credit Risk Modeling. Chapters on structural approaches.",
            "Duffie, D. and Singleton, K. J. Credit Risk: Pricing, Measurement, and Management. Structural credit model sections.",
        ]
    )


with tabs[10]:
    st.markdown("<a id='default-time-simulator'></a>", unsafe_allow_html=True)
    st.subheader("十一、Default Time Simulator")
    st.write("这里把违约定义为资产价值首次下穿障碍。首达时间比到期点违约更接近结构化信用风险、CVA 和 barrier option 的建模逻辑。")
    observation("观察路径首次穿越 barrier 的时间分布，而不只是终点是否违约。")
    st.latex(r"\tau=\inf\{t\geq 0:V_t\leq B\}")
    st.latex(r"dV_t=\mu V_tdt+\sigma V_tdW_t")
    add_derivation_block(
        "Terminal Default vs First-passage Default",
        [
            r"Merton 到期违约只检查 V_T<D，是 terminal event。",
            r"首达模型定义 \tau=\inf\{t:V_t\leq B\}，是 path-dependent stopping time。",
            r"离散模拟中，对每条路径记录第一次穿越 barrier 的网格时间。",
            r"违约时间分布给出 default intensity 的直觉：风险不是只在 T 点出现，而是在整个路径上累积。",
            r"障碍 B 可解释为 covenant、监管资本阈值、流动性边界或提前违约触发线。",
        ],
        "首达时间把结构化信用风险和 barrier option 连接起来。它让学生看到，信用风险的核心对象不仅是损失大小，还有违约发生的随机时间。",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dfs_v0 = st.number_input("V0", value=100.0, min_value=1.0, step=5.0, key="dfs_v0")
        dfs_barrier = st.number_input("Barrier B", value=70.0, min_value=1.0, step=5.0, key="dfs_barrier")
    with c2:
        dfs_mu = st.slider("mu", -0.20, 0.25, 0.03, 0.005, key="dfs_mu")
        dfs_sigma = st.slider("sigma", 0.05, 1.00, 0.30, 0.01, key="dfs_sigma")
    with c3:
        dfs_t = st.slider("T", 0.5, 20.0, 5.0, 0.5, key="dfs_t")
        dfs_paths = st.slider("paths", 100, 3000, 800, 100, key="dfs_paths")
    with c4:
        dfs_seed = st.number_input("seed", value=77, min_value=0, step=1, key="dfs_seed")

    dfs_time, dfs_values, default_times = simulate_first_passage(dfs_v0, dfs_barrier, dfs_mu, dfs_sigma, dfs_t, dfs_paths, dfs_seed)
    finite_defaults = default_times[np.isfinite(default_times)]
    st.metric("First-passage Default Probability", f"{len(finite_defaults) / dfs_paths:.2%}", f"{len(finite_defaults)} / {dfs_paths} paths")

    fig_dfs_paths = go.Figure()
    for i in range(min(140, dfs_paths)):
        defaulted = np.isfinite(default_times[i])
        fig_dfs_paths.add_trace(go.Scatter(x=dfs_time, y=dfs_values[i], mode="lines", line=dict(color=COL["red"] if defaulted else COL["blue"], width=1), opacity=0.28, showlegend=False))
    fig_dfs_paths.add_trace(go.Scatter(x=[dfs_time[0], dfs_time[-1]], y=[dfs_barrier, dfs_barrier], mode="lines", line=dict(color=COL["orange"], width=3, dash="dash"), name="Barrier"))
    fig_dfs_paths.update_xaxes(title_text="Time")
    fig_dfs_paths.update_yaxes(title_text="Asset Value")
    show_chart(update_fig(fig_dfs_paths, "First Passage Paths and Default Barrier", 540), "default_time_paths")

    fig_dfs_hist = go.Figure()
    if len(finite_defaults) > 0:
        fig_dfs_hist.add_trace(go.Histogram(x=finite_defaults, nbinsx=40, marker_color=COL["red"], opacity=0.75))
    fig_dfs_hist.update_xaxes(title_text="Default Time τ")
    fig_dfs_hist.update_yaxes(title_text="Frequency")
    show_chart(update_fig(fig_dfs_hist, "Histogram of Default Times", 460), "default_time_histogram")

    frame_step = max(1, len(dfs_time) // 45)
    anim_indices = range(1, len(dfs_time), frame_step)
    frames = []
    for idx in anim_indices:
        frame_data = []
        for j in range(min(45, dfs_paths)):
            crossed = np.any(dfs_values[j, :idx] <= dfs_barrier)
            frame_data.append(go.Scatter(x=dfs_time[:idx], y=dfs_values[j, :idx], mode="lines", line=dict(color=COL["red"] if crossed else COL["blue"], width=1), opacity=0.35))
        frame_data.append(go.Scatter(x=[dfs_time[0], dfs_time[idx - 1]], y=[dfs_barrier, dfs_barrier], mode="lines", line=dict(color=COL["orange"], width=3, dash="dash")))
        frames.append(go.Frame(data=frame_data, name=str(idx)))
    fig_dfs_anim = go.Figure(data=frames[-1].data if frames else [], frames=frames)
    fig_dfs_anim.update_layout(updatemenus=[{"type": "buttons", "buttons": [{"label": "Play crossing", "method": "animate", "args": [None, {"frame": {"duration": 90}, "fromcurrent": True}]}]}])
    fig_dfs_anim.update_xaxes(title_text="Time")
    fig_dfs_anim.update_yaxes(title_text="Asset Value")
    show_chart(update_fig(fig_dfs_anim, "Barrier Crossing Animation", 520), "default_time_barrier_animation")

    st.markdown("**Graduate note.** First-passage default is path dependent. It distinguishes firms that temporarily breach a solvency covenant from firms that are merely below debt face value at a fixed terminal date.")
    add_reading_references(
        [
            "Black, F. and Cox, J. C. (1976). Valuing Corporate Securities: Some Effects of Bond Indenture Provisions.",
            "Bielecki, T. R. and Rutkowski, M. Credit Risk: Modeling, Valuation and Hedging. Stopping times and default modeling.",
            "Jeanblanc, M., Yor, M., and Chesney, M. Mathematical Methods for Financial Markets. Default times and filtrations.",
            "Musiela, M. and Rutkowski, M. Martingale Methods in Financial Modelling. Barrier and stopping-time intuition.",
        ]
    )


with tabs[11]:
    st.markdown("<a id='multi-factor-yield-curve-models'></a>", unsafe_allow_html=True)
    st.subheader("十二、Multi-factor Yield Curve Models")
    st.write("本模块比较 Vasicek、CIR 和 Hull-White 风格模型的收益率曲线。这里的 Hull-White 使用教学型 affine 近似，以突出均值回复速度和长期均值对曲线形状的影响。")
    observation("观察不同短端利率假设如何改变同一组期限上的收益率曲线。")
    st.latex(r"Vasicek:\; dr=\kappa(\theta-r)dt+\sigma dW")
    st.latex(r"CIR:\; dr=\kappa(\theta-r)dt+\sigma\sqrt{r}dW")
    st.latex(r"Hull\text{-}White:\; dr=(\theta(t)-a r)dt+\sigma dW")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        mf_r0 = st.slider("r0", 0.001, 0.15, 0.03, 0.005, key="mf_r0")
        mf_kappa = st.slider("mean reversion", 0.05, 3.0, 0.70, 0.05, key="mf_kappa")
    with c2:
        mf_theta = st.slider("long-run theta", 0.001, 0.15, 0.045, 0.005, key="mf_theta")
        mf_sigma = st.slider("sigma", 0.001, 0.30, 0.04, 0.005, key="mf_sigma")
    with c3:
        mf_hw_shift = st.slider("Hull-White theta shift", -0.03, 0.03, 0.005, 0.001, key="mf_hw_shift")
    with c4:
        mf_tmax = st.slider("T max", 5.0, 40.0, 30.0, 1.0, key="mf_tmax")

    mf_t = np.linspace(0.1, mf_tmax, 260)
    vas_p = vasicek_zero_coupon_price(mf_r0, mf_kappa, mf_theta, mf_sigma, mf_t)
    cir_p = cir_zero_coupon_price(mf_r0, mf_kappa, mf_theta, max(mf_sigma, 0.001), mf_t)
    hw_p = hull_white_zero_coupon_price(mf_r0, mf_kappa, mf_theta + mf_hw_shift, mf_sigma, mf_t)
    fig_mf = go.Figure()
    fig_mf.add_trace(go.Scatter(x=mf_t, y=-np.log(vas_p) / mf_t * 100, line=dict(color=COL["blue"], width=3), name="Vasicek"))
    fig_mf.add_trace(go.Scatter(x=mf_t, y=-np.log(cir_p) / mf_t * 100, line=dict(color=COL["green"], width=3), name="CIR"))
    fig_mf.add_trace(go.Scatter(x=mf_t, y=-np.log(hw_p) / mf_t * 100, line=dict(color=COL["orange"], width=3), name="Hull-White"))
    fig_mf.update_xaxes(title_text="Maturity T")
    fig_mf.update_yaxes(title_text="Yield (%)")
    show_chart(update_fig(fig_mf, "Interactive Yield Curve Comparison", 560), "multi_factor_yield_curve_comparison")

    fig_mf_p = go.Figure()
    fig_mf_p.add_trace(go.Scatter(x=mf_t, y=vas_p, line=dict(color=COL["blue"], width=3), name="Vasicek P"))
    fig_mf_p.add_trace(go.Scatter(x=mf_t, y=cir_p, line=dict(color=COL["green"], width=3), name="CIR P"))
    fig_mf_p.add_trace(go.Scatter(x=mf_t, y=hw_p, line=dict(color=COL["orange"], width=3), name="Hull-White P"))
    fig_mf_p.update_xaxes(title_text="Maturity T")
    fig_mf_p.update_yaxes(title_text="Zero-coupon Bond Price")
    show_chart(update_fig(fig_mf_p, "Zero-coupon Price Comparison", 500), "multi_factor_zero_price_comparison")

    st.markdown("**Graduate note.** One-factor short-rate models compress curve dynamics into a single state variable. In production curve models, multi-factor extensions are used to capture level, slope, and curvature shocks separately.")


with tabs[12]:
    st.markdown("<a id='duration-convexity-lab'></a>", unsafe_allow_html=True)
    st.subheader("十三、Duration Convexity Lab / Bond Pricing Lab")
    st.write("本模块用现金流现值权重解释债券价格、久期、修正久期和凸性，并展示收益率冲击下的一阶与二阶价格敏感性。")
    observation("比较精确价格、久期线性近似和久期+凸性近似在大幅利率冲击下的差异。")
    st.latex(r"P(y)=\sum_i C_i e^{-yt_i}")
    st.latex(r"D=\frac{\sum_i t_i C_i e^{-yt_i}}{P},\quad Cvx=\frac{\sum_i t_i^2 C_i e^{-yt_i}}{P}")
    st.latex(r"\frac{\Delta P}{P}\approx -D_{mod}\Delta y+\frac{1}{2}Cvx(\Delta y)^2")
    add_derivation_block(
        "Bond Price as a Function of Yield",
        [
            r"把债券看作确定性现金流组合：P(y)=\sum_i C_i e^{-yt_i}。",
            r"对收益率求一阶导：\frac{\partial P}{\partial y}=-\sum_i t_iC_ie^{-yt_i}。",
            r"用价格归一化得到 Macaulay duration；在连续复利下 modified duration 与 Macaulay duration 一致。",
            r"对收益率求二阶导：\frac{\partial^2P}{\partial y^2}=\sum_i t_i^2C_ie^{-yt_i}，归一化后得到 convexity。",
            r"用 Taylor expansion 近似价格变化：\Delta P/P\approx-D\Delta y+\frac12 Cvx(\Delta y)^2。",
        ],
        "这说明 duration 和 convexity 不是单纯的报表指标，而是价格函数对收益率曲线平行移动的局部导数。凸性越高，收益率大幅波动时线性久期近似越不可靠。",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dc_face = st.number_input("Face Value", value=100.0, min_value=1.0, step=10.0, key="dc_face")
        dc_coupon = st.slider("Coupon Rate", 0.0, 0.15, 0.05, 0.005, key="dc_coupon")
    with c2:
        dc_maturity = st.slider("Maturity", 0.5, 40.0, 10.0, 0.5, key="dc_maturity")
        dc_frequency = st.selectbox("Coupon Frequency", [1, 2, 4], index=1, key="dc_frequency")
    with c3:
        dc_ytm = st.slider("Yield to Maturity", -0.02, 0.18, 0.045, 0.005, key="dc_ytm")
    with c4:
        dc_shock = st.slider("Shock Range (bps)", 25, 500, 200, 25, key="dc_shock")

    dc_price, dc_duration, dc_mod_duration, dc_convexity, cf_times, cashflows = coupon_bond_risk(dc_face, dc_coupon, dc_maturity, dc_frequency, dc_ytm)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bond Price", f"{dc_price:,.4f}")
    m2.metric("Duration", f"{dc_duration:.4f}")
    m3.metric("Modified Duration", f"{dc_mod_duration:.4f}")
    m4.metric("Convexity", f"{dc_convexity:.4f}")

    shock_grid = np.linspace(-dc_shock / 10000, dc_shock / 10000, 161)
    exact_prices = np.array([coupon_bond_price(dc_face, dc_coupon, dc_maturity, dc_frequency, dc_ytm + dy) for dy in shock_grid])
    linear_prices = dc_price * (1 - dc_mod_duration * shock_grid)
    convex_prices = dc_price * (1 - dc_mod_duration * shock_grid + 0.5 * dc_convexity * shock_grid**2)
    fig_dc = go.Figure()
    fig_dc.add_trace(go.Scatter(x=shock_grid * 10000, y=exact_prices, line=dict(color=COL["blue"], width=3), name="Exact Price"))
    fig_dc.add_trace(go.Scatter(x=shock_grid * 10000, y=linear_prices, line=dict(color=COL["red"], width=2, dash="dash"), name="Duration Approx"))
    fig_dc.add_trace(go.Scatter(x=shock_grid * 10000, y=convex_prices, line=dict(color=COL["green"], width=2, dash="dot"), name="Duration + Convexity"))
    fig_dc.update_xaxes(title_text="Yield Shock (bps)")
    fig_dc.update_yaxes(title_text="Bond Price")
    show_chart(update_fig(fig_dc, "Price Sensitivity: Duration and Convexity", 560), "duration_convexity_sensitivity")

    pv_cashflows = cashflows * np.exp(-dc_ytm * cf_times)
    fig_cf = go.Figure()
    fig_cf.add_trace(go.Bar(x=cf_times, y=cashflows, marker_color=COL["purple"], name="Cash Flow"))
    fig_cf.add_trace(go.Scatter(x=cf_times, y=pv_cashflows, mode="lines+markers", line=dict(color=COL["orange"], width=3), name="PV Cash Flow", yaxis="y2"))
    fig_cf.update_layout(yaxis=dict(title="Cash Flow"), yaxis2=dict(title="Present Value", overlaying="y", side="right"))
    fig_cf.update_xaxes(title_text="Payment Time")
    show_chart(update_fig(fig_cf, "Cash Flow and Present Value Weights", 500), "duration_convexity_cashflows")

    st.markdown("**Graduate note.** Duration is a local first derivative. Convexity is the second derivative that corrects the tangent-line approximation when yield moves become economically large.")
    add_reading_references(
        [
            "Tuckman, B. and Serrat, A. Fixed Income Securities. Duration, convexity, and curve risk chapters.",
            "Fabozzi, F. Fixed Income Analysis. Bond pricing and interest-rate risk chapters.",
            "Veronesi, P. Fixed Income Securities. Cash-flow pricing and term structure sections.",
            "Cochrane, J. Asset Pricing. Present value and discounting foundations.",
        ]
    )
    add_pricing_model_research_notes("Bond Duration Convexity")


with tabs[13]:
    st.markdown("<a id='pricing-theory-roadmap'></a>", unsafe_allow_html=True)
    st.subheader("Pricing Theory Roadmap")
    st.write("This page connects the models as one pricing theory stack rather than separate calculators. The arrows show how stochastic calculus becomes pricing PDEs, and how PDEs connect equity, rates, and credit.")
    observation("沿着网络图从 Brownian Motion 走到 Credit Risk Models，理解每个模型共享的定价骨架。")

    roadmap_nodes = [
        ("Brownian Motion", 0, 8, "#60a5fa", "#ito-formula-visualizer"),
        ("Ito Integral", 0, 7, "#60a5fa", "#ito-formula-visualizer"),
        ("Ito Formula", 0, 6, "#34d399", "#ito-formula-visualizer"),
        ("Risk Neutral Measure", 0, 5, "#fbbf24", "#risk-neutral-world"),
        ("Feynman-Kac", 0, 4, "#fb923c", "#feynman-kac-visualizer"),
        ("Black-Scholes PDE", -1.8, 3, "#c084fc", "#black-scholes-lab"),
        ("Bond Pricing PDE", 1.8, 3, "#c084fc", "#bond-pricing-pde-visualizer"),
        ("Term Structure Models", 1.8, 2, "#34d399", "#term-structure-pde"),
        ("Credit Risk Models", -1.8, 2, "#f87171", "#merton-credit-model"),
    ]
    roadmap_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (6, 7), (5, 8), (6, 8)]
    edge_x, edge_y = [], []
    for a, b in roadmap_edges:
        edge_x += [roadmap_nodes[a][1], roadmap_nodes[b][1], None]
        edge_y += [roadmap_nodes[a][2], roadmap_nodes[b][2], None]
    fig_roadmap = go.Figure()
    fig_roadmap.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="#64748b", width=2), hoverinfo="none"))
    fig_roadmap.add_trace(
        go.Scatter(
            x=[n[1] for n in roadmap_nodes],
            y=[n[2] for n in roadmap_nodes],
            mode="markers+text",
            marker=dict(size=34, color=[n[3] for n in roadmap_nodes], line=dict(color="#e5e7eb", width=1)),
            text=[f"<a href='{n[4]}'>{n[0]}</a>" for n in roadmap_nodes],
            textposition="middle right",
            customdata=[n[4] for n in roadmap_nodes],
            hovertemplate="<b>%{text}</b><br>Click label or use links below to open the module.<extra></extra>",
        )
    )
    fig_roadmap.update_xaxes(visible=False)
    fig_roadmap.update_yaxes(visible=False)
    fig_roadmap.update_layout(showlegend=False)
    show_chart(update_fig(fig_roadmap, "Interactive Pricing Theory Network", 640), "pricing_theory_roadmap")

    st.markdown("**Clickable module links**")
    cols = st.columns(3)
    for idx, (label, _, _, _, anchor) in enumerate(roadmap_nodes):
        cols[idx % 3].markdown(f"[{label}]({anchor})")

    add_derivation_block(
        "Unified Pricing Logic",
        [
            "Brownian motion supplies continuous-time uncertainty.",
            "Ito integration defines stochastic gains from trading strategies.",
            "Ito formula gives the differential of functions of stochastic states.",
            "Risk-neutral measure changes the drift so discounted tradable prices become martingales.",
            "Feynman-Kac states that discounted expectations solve the corresponding pricing PDE.",
            "Black-Scholes, bond pricing PDEs, term structure models, and structural credit models are all applications of this same pipeline.",
        ],
        "The measure-theoretic object tying the system together is the equivalent martingale measure. Once it exists, pricing becomes conditional expectation under Q; PDEs are the local differential representation of that expectation.",
    )


with tabs[14]:
    st.markdown("<a id='feynman-kac-visualizer'></a>", unsafe_allow_html=True)
    st.subheader("Feynman-Kac Visualizer")
    st.write("Feynman-Kac is the bridge between local PDE restrictions and global expected discounted payoff formulas.")
    observation("比较 PDE/闭式解与 Monte Carlo 贴现期望，理解两种定价视角为何一致。")
    st.latex(r"\mathcal{L}u-ru+u_t=0")
    st.latex(r"u(t,x)=E^Q\left[e^{-\int_t^T r_sds}g(X_T)\mid X_t=x\right]")

    fk_example = st.selectbox("Example", ["Black-Scholes", "Bond Pricing", "Merton Model"], key="fk_example")
    fk_paths = st.slider("Monte Carlo paths（蒙特卡洛路径数，部署建议不超过 20000）", 1000, 20000, 8000, 1000, key="fk_paths")
    fk_seed = st.number_input("seed", value=909, min_value=0, step=1, key="fk_seed")

    if fk_example == "Black-Scholes":
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            fk_s0 = st.number_input("S0", value=100.0, min_value=1.0, step=5.0, key="fk_s0")
        with c2:
            fk_k = st.number_input("K", value=100.0, min_value=1.0, step=5.0, key="fk_k")
        with c3:
            fk_r = st.slider("r", -0.02, 0.15, 0.03, 0.005, key="fk_r")
        with c4:
            fk_sigma = st.slider("sigma", 0.05, 1.0, 0.20, 0.01, key="fk_sigma")
        with c5:
            fk_t = st.slider("T", 0.1, 5.0, 1.0, 0.1, key="fk_t")
        discounted_payoff, closed_form = cached_discounted_payoffs("Black-Scholes", (fk_s0, fk_k, fk_r, fk_sigma, fk_t), fk_paths, fk_seed)
        st.latex(r"V_t+rxV_x+\frac12\sigma^2x^2V_{xx}-rV=0")
    elif fk_example == "Bond Pricing":
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            fk_r0 = st.slider("r0", -0.03, 0.12, 0.03, 0.005, key="fk_r0")
        with c2:
            fk_kappa = st.slider("kappa", 0.05, 2.0, 0.60, 0.05, key="fk_kappa")
        with c3:
            fk_theta = st.slider("theta", -0.01, 0.12, 0.045, 0.005, key="fk_theta")
        with c4:
            fk_sigma_r = st.slider("sigma_r", 0.001, 0.08, 0.015, 0.001, key="fk_sigma_r")
        with c5:
            fk_t = st.slider("T", 0.5, 15.0, 5.0, 0.5, key="fk_bond_t")
        discounted_payoff, closed_form = cached_discounted_payoffs("Bond Pricing", (fk_r0, fk_kappa, fk_theta, fk_sigma_r, fk_t), fk_paths, fk_seed)
        st.latex(r"P_t+\kappa(\theta-r)P_r+\frac12\sigma_r^2P_{rr}-rP=0,\quad P(r,0)=1")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            fk_v0 = st.number_input("V0", value=100.0, min_value=1.0, step=5.0, key="fk_v0")
        with c2:
            fk_d = st.number_input("D", value=80.0, min_value=1.0, step=5.0, key="fk_d")
        with c3:
            fk_r = st.slider("r", -0.02, 0.15, 0.03, 0.005, key="fk_merton_r")
        with c4:
            fk_sigma = st.slider("asset sigma", 0.05, 1.0, 0.30, 0.01, key="fk_merton_sigma")
        with c5:
            fk_t = st.slider("T", 0.1, 10.0, 1.0, 0.1, key="fk_merton_t")
        discounted_payoff, closed_form = cached_discounted_payoffs("Merton Model", (fk_v0, fk_d, fk_r, fk_sigma, fk_t), fk_paths, fk_seed)
        st.latex(r"E_0=e^{-rT}E^Q[(V_T-D)^+]")

    mc_estimate = float(np.mean(discounted_payoff))
    mc_error = mc_estimate - closed_form
    m1, m2, m3 = st.columns(3)
    m1.metric("PDE / Closed-form Solution", f"{closed_form:,.6f}")
    m2.metric("Monte Carlo Discounted Expectation", f"{mc_estimate:,.6f}")
    m3.metric("Difference", f"{mc_error:,.6f}")
    fig_fk = go.Figure(go.Histogram(x=discounted_payoff, nbinsx=70, marker_color=COL["blue"], opacity=0.75))
    fig_fk.add_vline(x=closed_form, line=dict(color=COL["red"], width=3, dash="dash"), annotation_text="PDE solution")
    fig_fk.update_xaxes(title_text="Discounted Payoff")
    fig_fk.update_yaxes(title_text="Frequency")
    show_chart(update_fig(fig_fk, f"Feynman-Kac: {fk_example}", 520), "feynman_kac_visualizer")
    add_pricing_model_research_notes("Ito / Feynman-Kac")


with tabs[15]:
    st.markdown("<a id='calibration-lab'></a>", unsafe_allow_html=True)
    st.subheader("Calibration Lab")
    st.write("Calibration turns theory into a market model: parameters are chosen to minimize pricing errors against observed instruments.")
    observation("观察 objective function 如何下降，以及参数路径是否稳定收敛。")
    st.latex(r"\hat{\theta}=\arg\min_\theta\sum_i\left(Model_i(\theta)-Market_i\right)^2")

    cal_case = st.selectbox("Calibration example", ["Vasicek to observed yield curve", "Merton to observed credit spread"], key="cal_case")

    if cal_case == "Vasicek to observed yield curve":
        cal_maturities, true_params, observed_y, estimate, fitted, history_array = cached_vasicek_calibration()
        labels = ["r0", "kappa", "theta", "sigma"]
        st.dataframe([{"Parameter": labels[i], "Estimate": estimate[i], "True synthetic": true_params[i]} for i in range(4)], width="stretch", hide_index=True)
        fig_fit = go.Figure()
        fig_fit.add_trace(go.Scatter(x=cal_maturities, y=observed_y * 100, mode="markers+lines", name="Observed", line=dict(color=COL["orange"], width=3)))
        fig_fit.add_trace(go.Scatter(x=cal_maturities, y=fitted * 100, mode="markers+lines", name="Fitted Vasicek", line=dict(color=COL["blue"], width=3)))
        fig_fit.update_xaxes(title_text="Maturity")
        fig_fit.update_yaxes(title_text="Yield (%)")
        show_chart(update_fig(fig_fit, "Vasicek Calibration Fit", 500), "vasicek_calibration_fit")
    else:
        cal_maturities, cal_d, cal_r, true_params, observed_spreads, estimate, fitted, history_array = cached_merton_calibration()
        st.dataframe(
            [
                {"Parameter": "V0", "Estimate": estimate[0], "True synthetic": true_params[0]},
                {"Parameter": "sigma", "Estimate": estimate[1], "True synthetic": true_params[1]},
            ],
            width="stretch",
            hide_index=True,
        )
        fig_fit = go.Figure()
        fig_fit.add_trace(go.Scatter(x=cal_maturities, y=observed_spreads * 10000, mode="markers+lines", name="Observed", line=dict(color=COL["orange"], width=3)))
        fig_fit.add_trace(go.Scatter(x=cal_maturities, y=fitted * 10000, mode="markers+lines", name="Fitted Merton", line=dict(color=COL["red"], width=3)))
        fig_fit.update_xaxes(title_text="Maturity")
        fig_fit.update_yaxes(title_text="Credit Spread (bps)")
        show_chart(update_fig(fig_fit, "Merton Credit Spread Calibration Fit", 500), "merton_calibration_fit")

    fig_obj = go.Figure()
    fig_obj.add_trace(go.Scatter(x=history_array[:, 0], y=history_array[:, 1], mode="lines+markers", line=dict(color=COL["green"], width=3)))
    fig_obj.update_xaxes(title_text="Optimization iteration")
    fig_obj.update_yaxes(title_text="Objective function")
    show_chart(update_fig(fig_obj, "Objective Function Convergence", 460), "calibration_objective_convergence")

    fig_params = go.Figure()
    for col in range(2, history_array.shape[1]):
        fig_params.add_trace(go.Scatter(x=history_array[:, 0], y=history_array[:, col], mode="lines", name=f"param {col - 1}"))
    fig_params.update_xaxes(title_text="Optimization iteration")
    fig_params.update_yaxes(title_text="Parameter value")
    show_chart(update_fig(fig_params, "Parameter Convergence", 480), "calibration_parameter_convergence")


with tabs[16]:
    st.markdown("<a id='yield-curve-market-data'></a>", unsafe_allow_html=True)
    st.subheader("Yield Curve Market Data Module")
    st.write("上传或读取收益率曲线市场数据，用于后续曲线校准、估值和组合分析。支持 CSV、Excel，也支持公开 CSV URL。")
    observation("检查 maturity 和 yield 是否被正确识别；收益率如果以百分数输入，会自动转换成小数。")

    c1, c2 = st.columns([1, 1])
    with c1:
        curve_file = st.file_uploader("上传收益率曲线 CSV/Excel（列名建议 maturity, yield）", type=["csv", "xlsx", "xls"], key="yc_upload")
    with c2:
        curve_url = st.text_input("可选：公开 CSV URL（例如交易所、财政部或内部数据服务导出的 CSV）", key="yc_url")

    try:
        if curve_file is not None:
            raw_curve = read_table_from_bytes(curve_file.getvalue(), curve_file.name)
        elif curve_url:
            raw_curve = read_csv_from_url(curve_url)
        else:
            raw_curve = sample_yield_curve()
            st.caption("当前使用内置示例曲线。上传 CSV/Excel 或输入公开 CSV URL 可切换到真实市场数据。")
        curve_df = normalize_curve_df(raw_curve)
        st.session_state["research_yield_curve"] = curve_df
        st.dataframe(curve_df, width="stretch", hide_index=True)

        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(x=curve_df["maturity"], y=curve_df["yield"] * 100, mode="lines+markers", line=dict(color=COL["green"], width=3), name="Yield Curve"))
        fig_curve.update_xaxes(title_text="Maturity")
        fig_curve.update_yaxes(title_text="Yield (%)")
        show_chart(update_fig(fig_curve, "Market Yield Curve", 500), "market_yield_curve")

        maturities = curve_df["maturity"].to_numpy()
        yields = curve_df["yield"].to_numpy()
        if len(maturities) >= 2:
            fwd = ((1 + yields[1:]) ** maturities[1:] / np.maximum((1 + yields[:-1]) ** maturities[:-1], EPS)) ** (1 / np.maximum(maturities[1:] - maturities[:-1], EPS)) - 1
            fig_fwd = go.Figure(go.Bar(x=[f"{maturities[i]:.2f}-{maturities[i+1]:.2f}" for i in range(len(fwd))], y=fwd * 100, marker_color=COL["blue"]))
            fig_fwd.update_xaxes(title_text="Forward Segment")
            fig_fwd.update_yaxes(title_text="Implied Forward Rate (%)")
            show_chart(update_fig(fig_fwd, "Discrete Forward Rates", 460), "market_forward_rates")
    except Exception as exc:
        st.error(f"数据读取失败：{exc}")


with tabs[17]:
    st.markdown("<a id='nelson-siegel-nss-calibration'></a>", unsafe_allow_html=True)
    st.subheader("Nelson-Siegel and NSS Calibration")
    st.write("对市场收益率曲线进行 Nelson-Siegel / Nelson-Siegel-Svensson 校准，得到可解释的 level、slope、curvature 因子。")
    observation("比较 NS 与 NSS 的拟合误差；NSS 更灵活，但也更容易过拟合。")

    curve_df = st.session_state.get("research_yield_curve", sample_yield_curve())
    curve_df = normalize_curve_df(curve_df)
    maturities = curve_df["maturity"].to_numpy()
    yields = curve_df["yield"].to_numpy()
    ns_params, ns_fit, ns_obj, ns_ok = calibrate_ns_curve(maturities, yields)
    nss_params, nss_fit, nss_obj, nss_ok = calibrate_nss_curve(maturities, yields)
    grid = np.linspace(max(0.05, maturities.min()), maturities.max(), 240)
    fig_ns = go.Figure()
    fig_ns.add_trace(go.Scatter(x=maturities, y=yields * 100, mode="markers", marker=dict(color=COL["orange"], size=9), name="Market"))
    fig_ns.add_trace(go.Scatter(x=grid, y=ns_yield(grid, *ns_params) * 100, mode="lines", line=dict(color=COL["blue"], width=3), name="Nelson-Siegel"))
    fig_ns.add_trace(go.Scatter(x=grid, y=nss_yield(grid, *nss_params) * 100, mode="lines", line=dict(color=COL["green"], width=3), name="NSS"))
    fig_ns.update_xaxes(title_text="Maturity")
    fig_ns.update_yaxes(title_text="Yield (%)")
    show_chart(update_fig(fig_ns, "NS / NSS Yield Curve Calibration", 540), "ns_nss_calibration")

    st.dataframe(
        [
            {"Model": "Nelson-Siegel", "Success": ns_ok, "SSE": ns_obj, "Parameters": np.round(ns_params, 6).tolist()},
            {"Model": "NSS", "Success": nss_ok, "SSE": nss_obj, "Parameters": np.round(nss_params, 6).tolist()},
        ],
        width="stretch",
        hide_index=True,
    )
    st.session_state["research_ns_params"] = ns_params
    st.session_state["research_nss_params"] = nss_params


with tabs[18]:
    st.markdown("<a id='credit-spread-calibration'></a>", unsafe_allow_html=True)
    st.subheader("Credit Spread Calibration")
    st.write("上传 issuer、sector 或 index credit spread 数据，拟合平滑信用利差曲线，用于相对价值、情景分析和组合风险。")
    observation("观察短端和长端 residual，判断曲线是否存在局部错价或期限结构异常。")

    spread_file = st.file_uploader("上传信用利差 CSV/Excel（列名建议 maturity, spread_bps）", type=["csv", "xlsx", "xls"], key="spread_upload")
    try:
        if spread_file is not None:
            raw_spreads = read_table_from_bytes(spread_file.getvalue(), spread_file.name)
        else:
            raw_spreads = sample_credit_spreads()
            st.caption("当前使用内置示例信用利差。上传真实 issuer/index spread 数据可切换到研究模式。")
        spread_df = normalize_spread_df(raw_spreads)
        st.dataframe(spread_df, width="stretch", hide_index=True)
        t = spread_df["maturity"].to_numpy()
        s = spread_df["spread_bps"].to_numpy() / 10000.0
        ns_params, ns_fit, ns_obj, ns_ok = calibrate_ns_curve(t, s)
        grid = np.linspace(max(0.05, t.min()), t.max(), 200)
        fitted_grid = ns_yield(grid, *ns_params) * 10000
        fig_spread_cal = go.Figure()
        fig_spread_cal.add_trace(go.Scatter(x=t, y=s * 10000, mode="markers", marker=dict(color=COL["orange"], size=9), name="Market Spread"))
        fig_spread_cal.add_trace(go.Scatter(x=grid, y=fitted_grid, mode="lines", line=dict(color=COL["red"], width=3), name="Fitted Spread Curve"))
        fig_spread_cal.update_xaxes(title_text="Maturity")
        fig_spread_cal.update_yaxes(title_text="Spread (bps)")
        show_chart(update_fig(fig_spread_cal, "Credit Spread Curve Calibration", 520), "credit_spread_calibration")
        residuals = s * 10000 - ns_yield(t, *ns_params) * 10000
        fig_resid = go.Figure(go.Bar(x=t, y=residuals, marker_color=np.where(residuals >= 0, COL["red"], COL["green"])))
        fig_resid.update_xaxes(title_text="Maturity")
        fig_resid.update_yaxes(title_text="Residual (bps)")
        show_chart(update_fig(fig_resid, "Credit Spread Calibration Residuals", 420), "credit_spread_residuals")
        st.metric("Calibration SSE", f"{ns_obj:.6e}", "Nelson-Siegel spread curve")
    except Exception as exc:
        st.error(f"信用利差数据处理失败：{exc}")


with tabs[19]:
    st.markdown("<a id='bond-portfolio-analytics'></a>", unsafe_allow_html=True)
    st.subheader("Bond Portfolio Analytics")
    st.write("上传债券持仓，计算组合市值、久期、凸性、DV01、风险贡献和现金流分布。")
    observation("关注 DV01 和 duration contribution，它们比名义本金更能反映利率风险集中度。")

    pf_file = st.file_uploader("上传持仓 CSV/Excel（需要 face, coupon, maturity, ytm，可选 bond_id, sector, rating, frequency）", type=["csv", "xlsx", "xls"], key="portfolio_upload")
    try:
        if pf_file is not None:
            raw_pf = read_table_from_bytes(pf_file.getvalue(), pf_file.name)
        else:
            raw_pf = sample_bond_portfolio()
            st.caption("当前使用内置示例组合。上传真实持仓可切换到组合研究模式。")
        analytics = portfolio_analytics(raw_pf)
        total_mv = analytics["market_value"].sum()
        port_duration = float(np.sum(analytics["duration_contribution"]))
        port_convexity = float(np.sum(analytics["weight"] * analytics["convexity"]))
        total_dv01 = float(analytics["dv01"].sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Market Value", f"{total_mv:,.2f}")
        m2.metric("Portfolio Mod Duration", f"{port_duration:.4f}")
        m3.metric("Portfolio Convexity", f"{port_convexity:.4f}")
        m4.metric("Total DV01", f"{total_dv01:,.2f}")
        st.dataframe(analytics, width="stretch", hide_index=True)
        fig_dv01 = go.Figure(go.Bar(x=analytics.get("bond_id", analytics.index), y=analytics["dv01"], marker_color=COL["blue"]))
        fig_dv01.update_xaxes(title_text="Bond")
        fig_dv01.update_yaxes(title_text="DV01")
        show_chart(update_fig(fig_dv01, "Bond-level DV01", 460), "portfolio_dv01")
        group_col = "sector" if "sector" in analytics.columns else ("rating" if "rating" in analytics.columns else None)
        if group_col:
            grouped = analytics.groupby(group_col, as_index=False)["market_value"].sum()
            fig_alloc = go.Figure(go.Pie(labels=grouped[group_col], values=grouped["market_value"], hole=0.35))
            show_chart(update_fig(fig_alloc, f"Portfolio Allocation by {group_col}", 460), "portfolio_allocation")
    except Exception as exc:
        st.error(f"组合数据处理失败：{exc}")


with tabs[20]:
    st.markdown("<a id='research-notebook'></a>", unsafe_allow_html=True)
    st.subheader("Research Notebook System")
    st.write("记录研究假设、数据来源、校准参数、组合观察和投资结论，并导出 Markdown。")
    observation("把每次校准的数据日期、曲线来源和结论写清楚，便于复现研究。")

    if "research_notes" not in st.session_state:
        st.session_state["research_notes"] = ""
    note_title = st.text_input("Research title", value="Fixed Income Research Note", key="note_title")
    data_source = st.text_input("Data source / market snapshot", value="Uploaded CSV/Excel or sample market curve", key="note_source")
    hypothesis = st.text_area("Research hypothesis", value="Curve shape and spread residuals indicate relative-value opportunities.", key="note_hypothesis", height=100)
    findings = st.text_area("Findings and portfolio actions", value=st.session_state["research_notes"], key="note_findings", height=180)
    st.session_state["research_notes"] = findings
    md = f"""# {note_title}

## Data Source
{data_source}

## Hypothesis
{hypothesis}

## Findings
{findings}

## Reproducibility Checklist
- Record valuation date.
- Save uploaded market data.
- Export calibration parameters.
- Archive portfolio analytics output.
"""
    st.download_button("Export Markdown Research Note", data=md, file_name="fixed_income_research_note.md", mime="text/markdown", width="stretch")
    st.markdown("### Preview")
    st.markdown(md)


with tabs[21]:
    st.markdown("<a id='reading-guide'></a>", unsafe_allow_html=True)
    st.subheader("Reading Guide")
    st.write("A graduate-level map from each module to standard references. Use it as a reading path rather than a bibliography dump.")
    observation("按模块选择教材章节，把应用中的实验和理论阅读对应起来。")
    reading_rows = [
        {"Module": "Brownian / Ito", "Shreve Vol II": "Ch. 3-4", "Bjork": "Ch. 4-5", "Brigo & Mercurio": "Appendix stochastic calculus", "Duffie & Singleton": "Background", "Veronesi": "Mathematical appendix"},
        {"Module": "Risk Neutral Measure", "Shreve Vol II": "Ch. 5", "Bjork": "Ch. 10-11", "Brigo & Mercurio": "Ch. 1", "Duffie & Singleton": "Ch. 1", "Veronesi": "Ch. 2"},
        {"Module": "Feynman-Kac / PDE", "Shreve Vol II": "Ch. 7", "Bjork": "Ch. 6-7", "Brigo & Mercurio": "Ch. 3", "Duffie & Singleton": "Dynamic pricing sections", "Veronesi": "Ch. 4"},
        {"Module": "Black-Scholes", "Shreve Vol II": "Ch. 5", "Bjork": "Ch. 3, 5", "Brigo & Mercurio": "Option background", "Duffie & Singleton": "No-arbitrage review", "Veronesi": "Derivative pricing sections"},
        {"Module": "Bond Pricing PDE", "Shreve Vol II": "Ch. 10", "Bjork": "Ch. 20-22", "Brigo & Mercurio": "Ch. 3-4", "Duffie & Singleton": "Term-structure intro", "Veronesi": "Ch. 5-7"},
        {"Module": "Term Structure Models", "Shreve Vol II": "Ch. 10", "Bjork": "Ch. 22-24", "Brigo & Mercurio": "Ch. 3-5", "Duffie & Singleton": "Affine term structure", "Veronesi": "Ch. 7-8"},
        {"Module": "Merton Credit", "Shreve Vol II": "Option pricing review", "Bjork": "Credit risk sections", "Brigo & Mercurio": "Credit appendix", "Duffie & Singleton": "Ch. 3", "Veronesi": "Credit risk chapter"},
        {"Module": "Default Time Simulation", "Shreve Vol II": "Stopping times", "Bjork": "Barrier claims", "Brigo & Mercurio": "Credit models", "Duffie & Singleton": "Default timing chapters", "Veronesi": "Credit applications"},
        {"Module": "Duration / Convexity", "Shreve Vol II": "Discounting background", "Bjork": "Interest rate risk", "Brigo & Mercurio": "Ch. 1-2", "Duffie & Singleton": "Fixed income preliminaries", "Veronesi": "Ch. 1-3"},
    ]
    st.dataframe(reading_rows, width="stretch", hide_index=True)
    add_reading_references(
        [
            "Shreve, S. Stochastic Calculus for Finance II: Continuous-Time Models.",
            "Bjork, T. Arbitrage Theory in Continuous Time.",
            "Brigo, D. and Mercurio, F. Interest Rate Models: Theory and Practice.",
            "Duffie, D. and Singleton, K. J. Credit Risk: Pricing, Measurement, and Management.",
            "Veronesi, P. Fixed Income Securities: Valuation, Risk, and Risk Management.",
        ]
    )


with tabs[22]:
    st.markdown("<a id='model-validation'></a>", unsafe_allow_html=True)
    st.subheader("Model Validation")
    st.write("部署前自动检查核心模型的一致性、边界条件和数值稳定性。")
    observation("如果某个测试失败，优先查看误差列；误差通常来自参数边界、模拟路径不足或数值离散误差。")

    validation_rows = run_model_validation()
    display_rows = []
    for row in validation_rows:
        display_rows.append(
            {
                "测试项目": row["Test"],
                "是否通过": "PASS" if row["Passed"] else "FAIL",
                "误差": f"{row['Error']:.6e}",
            }
        )
    st.dataframe(display_rows, width="stretch", hide_index=True)
    passed_count = sum(bool(row["Passed"]) for row in validation_rows)
    total_count = len(validation_rows)
    if passed_count == total_count:
        st.success(f"全部 {total_count} 项模型验证通过。")
    else:
        st.error(f"{passed_count}/{total_count} 项通过，请检查失败项误差。")

    fig_validation = go.Figure(
        go.Bar(
            x=[row["Test"] for row in validation_rows],
            y=[max(row["Error"], EPS) for row in validation_rows],
            marker_color=[COL["green"] if row["Passed"] else COL["red"] for row in validation_rows],
        )
    )
    fig_validation.update_xaxes(title_text="Validation Test")
    fig_validation.update_yaxes(title_text="Absolute / Relative Error", type="log")
    show_chart(update_fig(fig_validation, "Model Validation Error Summary", 500), "model_validation_errors")
