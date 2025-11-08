"""
app.py
Streamlit dashboard for Monte Carlo Option Pricing with Black-Scholes comparison.
To run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from pricing import (
    bs_prices, bs_greeks,
    simulate_gbm_paths, monte_carlo_option_price,
    monte_carlo_convergence
)

# --- Page config ---
st.set_page_config(page_title="Monte Carlo Option Pricing", layout="wide", initial_sidebar_state="expanded")

st.title("💹 Monte Carlo Option Pricing Dashboard")
st.markdown("Interactive dashboard: Monte Carlo pricing of European options and comparison with Black–Scholes.")

# --- Sidebar: parameters ---
st.sidebar.header("Option & Model Parameters")
S0 = st.sidebar.number_input("Current Stock Price (S₀)", min_value=0.01, value=100.0, step=1.0, format="%.2f")
K = st.sidebar.number_input("Strike Price (K)", min_value=0.01, value=105.0, step=1.0, format="%.2f")
r = st.sidebar.number_input("Risk-Free Rate (r, annual)", min_value=0.0, value=0.05, step=0.005, format="%.4f")
sigma = st.sidebar.number_input("Volatility (σ, annual)", min_value=0.0001, value=0.20, step=0.01, format="%.4f")
T = st.sidebar.number_input("Time to Maturity (years)", min_value=0.0001, value=1.0, step=0.01, format="%.4f")

st.sidebar.markdown("---")
st.sidebar.header("Monte Carlo Settings")
N = st.sidebar.slider("Number of Simulations (N)", min_value=1000, max_value=500000, value=100000, step=1000)
antithetic = st.sidebar.checkbox("Use Antithetic Variates", value=True)
control_variate = st.sidebar.checkbox("Use Control Variate (ST)", value=True)
seed = st.sidebar.number_input("Random Seed (0 for random)", value=0, step=1)
if seed == 0:
    seed_val = None
else:
    seed_val = int(seed)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("Run Simulation 🚀")

# --- Main UI ---
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Inputs")
    st.write(f"Stock S₀ = {S0:.2f}, Strike K = {K:.2f}")
    st.write(f"r = {r:.4f}, σ = {sigma:.4f}, T = {T:.4f} years")
    st.write(f"MC Settings: N = {N}, Antithetic = {antithetic}, Control Variate = {control_variate}")

with col2:
    st.subheader("Black–Scholes (Analytic)")
    bs_call, bs_put = bs_prices(S0, K, T, r, sigma)
    st.metric("BS Call Price", f"₹{bs_call:.4f}")
    st.metric("BS Put Price", f"₹{bs_put:.4f}")

if run_btn:
    st.subheader("Monte Carlo Results")
    # Run MC
    mc_out = monte_carlo_option_price(S0, K, T, r, sigma, N=N, antithetic=antithetic,
                                      control_variate=control_variate, seed=seed_val)
    mc_call = mc_out["call_price"]
    mc_put = mc_out["put_price"]
    se_call = mc_out["std_err_call"]
    se_put = mc_out["std_err_put"]

    left, right = st.columns(2)
    with left:
        st.metric("Monte Carlo Call Price", f"₹{mc_call:.4f}", delta=f"±{se_call:.4f}")
        st.metric("Monte Carlo Put Price", f"₹{mc_put:.4f}", delta=f"±{se_put:.4f}")
    with right:
        st.metric("Black–Scholes Call", f"₹{bs_call:.4f}", help="Analytical value")
        st.metric("Black–Scholes Put", f"₹{bs_put:.4f}", help="Analytical value")

    # Show price difference
    diff_call = mc_call - bs_call
    diff_put = mc_put - bs_put
    st.write(f"Call difference (MC - BS): {diff_call:.6f}")
    st.write(f"Put difference (MC - BS): {diff_put:.6f}")

    # Sample distribution histogram
    ST_samples = mc_out["ST_samples"]
    if ST_samples is None:
        # regenerate a manageable sample for plotting
        # simulate a smaller sample for display
        display_N = min(20000, max(2000, N // 10))
        small_mc = monte_carlo_option_price(S0, K, T, r, sigma, N=display_N,
                                           antithetic=antithetic, control_variate=False, seed=seed_val)
        # We don't keep ST in that function call; instead simulate ST quickly:
        # simulate final ST
        if seed_val is not None:
            np.random.seed(seed_val + 1)
        Z = np.random.standard_normal(display_N)
        ST_samples = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    # Histogram & payoff plot
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(ST_samples, bins=50, alpha=0.7)
    ax[0].axvline(K, color='red', linestyle='--', label='Strike K')
    ax[0].set_title("Distribution of Simulated Final Prices (ST)")
    ax[0].legend()
    # Payoff histogram (call payoffs)
    call_payoffs = np.maximum(ST_samples - K, 0.0)
    ax[1].hist(call_payoffs, bins=50, alpha=0.7)
    ax[1].set_title("Distribution of Call Payoffs")
    plt.tight_layout()
    st.pyplot(fig)

    # Sample paths (small number)
    st.subheader("Sample Stock Price Paths (GBM)")
    sample_paths = simulate_gbm_paths(S0, r, sigma, T, steps=252, n_paths=8, seed=seed_val)
    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 4))
    time_grid = np.linspace(0, T, sample_paths.shape[1])
    for i in range(sample_paths.shape[0]):
        ax2.plot(time_grid, sample_paths[i], lw=1.2, alpha=0.9)
    ax2.set_title("Sample Simulated Paths")
    ax2.set_xlabel("Time (years)")
    ax2.set_ylabel("Price")
    st.pyplot(fig2)

    # Greeks
    st.subheader("Black–Scholes Greeks (analytic)")
    greeks = bs_greeks(S0, K, T, r, sigma)
    gcols = st.columns(4)
    gcols[0].metric("Call Delta", f"{greeks['call_delta']:.4f}")
    gcols[1].metric("Gamma", f"{greeks['gamma']:.6f}")
    gcols[2].metric("Vega", f"{greeks['vega']:.4f}")
    gcols[3].metric("Call Theta", f"{greeks['call_theta']:.4f}")

    # Convergence study
    st.subheader("Convergence vs Number of Simulations")
    N_list = [1000, 5000, 10000, 20000, 50000, 100000]
    conv = monte_carlo_convergence(S0, K, T, r, sigma, N_list, antithetic=antithetic,
                                   control_variate=control_variate, seed=seed_val)
    fig3, ax3 = plt.subplots(1, 1, figsize=(8, 4))
    ax3.plot(conv["N_list"], conv["call_estimates"], marker='o', label="MC Call Price")
    ax3.hlines(bs_call, conv["N_list"].min(), conv["N_list"].max(), colors='r', linestyles='--', label="BS Call")
    ax3.set_xscale('log')
    ax3.set_xlabel("Number of Simulations (log scale)")
    ax3.set_ylabel("Call Price")
    ax3.set_title("Convergence of Monte Carlo Estimate")
    ax3.legend()
    st.pyplot(fig3)

    st.success("Simulation completed. Save screenshots for your report!")

st.markdown("---")
st.caption("Project: Monte Carlo Option Pricing — modular code. Enhance with more variance reduction, path-dependent options, Greeks via finite differences, or Streamlit UI polish.")
