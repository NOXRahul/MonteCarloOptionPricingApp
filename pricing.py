"""
pricing.py
Contains Black-Scholes formulas, Greeks, Monte Carlo pricers with variance-reduction,
path simulation utilities, and convergence helper functions.

Author: Rahul's Monte Carlo Project (example)
"""

import numpy as np
from scipy.stats import norm


# ---------------------------
# Black-Scholes: price & greeks
# ---------------------------
def bs_prices(S, K, T, r, sigma):
    """
    Return (call_price, put_price) using Black-Scholes closed form.
    Inputs can be scalars or numpy arrays.
    """
    if T <= 0:
        # at expiry, option is intrinsic value
        call = np.maximum(S - K, 0.0)
        put = np.maximum(K - S, 0.0)
        return call, put

    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call, put


def bs_greeks(S, K, T, r, sigma):
    """
    Return a dict of Black-Scholes Greeks for European option:
    Delta, Gamma, Vega, Theta (per year), Rho for Call and Put where applicable.
    """
    if T <= 0:
        # Greedy: at expiry Greeks are not defined properly; return zeros or indicators
        return {
            "call_delta": np.where(S > K, 1.0, 0.0),
            "put_delta": np.where(S > K, 0.0, -1.0),
            "gamma": 0.0,
            "vega": 0.0,
            "call_theta": 0.0,
            "put_theta": 0.0,
            "call_rho": 0.0,
            "put_rho": 0.0
        }

    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    pdf_d1 = norm.pdf(d1)
    call_delta = norm.cdf(d1)
    put_delta = call_delta - 1.0
    gamma = pdf_d1 / (S * sigma * sqrtT)
    vega = S * pdf_d1 * sqrtT  # per 1.0 vol (i.e., multiply by 0.01 for %)
    # Theta: time decay per year
    call_theta = (-S * pdf_d1 * sigma / (2 * sqrtT)
                  - r * K * np.exp(-r * T) * norm.cdf(d2))
    put_theta = (-S * pdf_d1 * sigma / (2 * sqrtT)
                 + r * K * np.exp(-r * T) * norm.cdf(-d2))
    # Rho
    call_rho = K * T * np.exp(-r * T) * norm.cdf(d2)
    put_rho = -K * T * np.exp(-r * T) * norm.cdf(-d2)

    return {
        "call_delta": call_delta,
        "put_delta": put_delta,
        "gamma": gamma,
        "vega": vega,
        "call_theta": call_theta,
        "put_theta": put_theta,
        "call_rho": call_rho,
        "put_rho": put_rho
    }


# ---------------------------
# Simulation / Monte Carlo
# ---------------------------
def simulate_gbm_paths(S0, r, sigma, T, steps, n_paths, seed=None):
    """
    Simulate GBM sample paths using vectorized operations.
    Returns array shape (n_paths, steps+1) containing prices at time grid [0..steps].
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / steps
    drift = (r - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    # generate normal increments: shape (n_paths, steps)
    increments = np.random.standard_normal((n_paths, steps))
    log_returns = drift + diffusion * increments
    log_paths = np.cumsum(log_returns, axis=1)
    # prepend zeros for S0
    log_paths = np.hstack((np.zeros((n_paths, 1)), log_paths))
    paths = S0 * np.exp(log_paths)
    return paths


def monte_carlo_option_price(S0, K, T, r, sigma, N=100_000, antithetic=True,
                             control_variate=True, seed=None):
    """
    Monte Carlo estimate of European call & put option price at t=0.

    Parameters:
    - S0, K, T, r, sigma: model params (scalars)
    - N: number of simulated final prices (before antithetic)
    - antithetic: use antithetic variates to reduce variance
    - control_variate: use control variate using analytic expectation (control = stock price)
    - seed: random seed

    Returns:
    dict containing:
    - call_price, put_price
    - std_err_call, std_err_put (standard error)
    - samples: ST array used (if small N), else None (to avoid huge memory)
    """
    if seed is not None:
        np.random.seed(seed)

    # If antithetic, we will generate N/2 normals and use +/- for pairs
    if antithetic:
        if N % 2 == 1:
            N += 1  # make even
        half = N // 2
        Z1 = np.random.standard_normal(half)
        Z = np.concatenate([Z1, -Z1])
    else:
        Z = np.random.standard_normal(N)

    # simulate final prices ST
    ST = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)

    # payoffs
    call_payoffs = np.maximum(ST - K, 0.0)
    put_payoffs = np.maximum(K - ST, 0.0)

    # control variate: use expected value of ST (which is S0 * exp(rT))
    if control_variate:
        # control variable = ST (we know E[ST] = S0 * exp(rT))
        # compute covariance with payoff and apply control
        control_mean = S0 * np.exp(r * T)
        # estimate optimal b for call
        cov_call = np.cov(call_payoffs, ST, bias=True)[0, 1]
        var_ST = np.var(ST, ddof=0)
        b_call = cov_call / var_ST if var_ST > 0 else 0.0
        # apply control
        adj_call = call_payoffs - b_call * (ST - control_mean)

        cov_put = np.cov(put_payoffs, ST, bias=True)[0, 1]
        b_put = cov_put / var_ST if var_ST > 0 else 0.0
        adj_put = put_payoffs - b_put * (ST - control_mean)

        call_est = np.exp(-r * T) * np.mean(adj_call)
        put_est = np.exp(-r * T) * np.mean(adj_put)
        # standard error estimated on adjusted sample
        std_err_call = np.exp(-r * T) * np.std(adj_call, ddof=1) / np.sqrt(N)
        std_err_put = np.exp(-r * T) * np.std(adj_put, ddof=1) / np.sqrt(N)
    else:
        call_est = np.exp(-r * T) * np.mean(call_payoffs)
        put_est = np.exp(-r * T) * np.mean(put_payoffs)
        std_err_call = np.exp(-r * T) * np.std(call_payoffs, ddof=1) / np.sqrt(N)
        std_err_put = np.exp(-r * T) * np.std(put_payoffs, ddof=1) / np.sqrt(N)

    return {
        "call_price": float(call_est),
        "put_price": float(put_est),
        "std_err_call": float(std_err_call),
        "std_err_put": float(std_err_put),
        "N_used": int(N),
        "ST_samples": ST if N <= 200000 else None  # avoid returning huge arrays
    }


# ---------------------------
# Convergence study helper
# ---------------------------
def monte_carlo_convergence(S0, K, T, r, sigma, N_list, **mc_kwargs):
    """
    Run MC for a list of N values and return arrays of estimated prices.
    Useful to plot convergence vs N.
    Returns dict: {N_list, call_estimates, put_estimates}
    """
    call_estimates = []
    put_estimates = []
    for N in N_list:
        out = monte_carlo_option_price(S0, K, T, r, sigma, N=N, **mc_kwargs)
        call_estimates.append(out["call_price"])
        put_estimates.append(out["put_price"])
    return {
        "N_list": np.array(N_list, dtype=int),
        "call_estimates": np.array(call_estimates),
        "put_estimates": np.array(put_estimates)
    }
