# Fixed Income & Credit Risk Lab

Graduate-level Streamlit research platform for fixed income, option pricing, stochastic calculus, term-structure models, structural credit risk, market data calibration, and bond portfolio analytics.

The app is designed as a Pricing Theory Learning System: it connects Brownian motion, Ito calculus, risk-neutral valuation, Feynman-Kac, PDE pricing, bond pricing, and credit risk in one interactive teaching environment.

## Local Run

```bash
cd FixedIncomeLab
pip install -r requirements.txt
python -m streamlit run app.py
```

## Streamlit Cloud Deployment

### GitHub Upload Steps

1. Create a GitHub repository, for example `FixedIncomeLab`.
2. Upload the full `FixedIncomeLab/` folder, including:

```text
app.py
requirements.txt
README.md
examples/
```

3. Commit and push:

```bash
git add FixedIncomeLab
git commit -m "Deploy Fixed Income Quant Lab"
git push
```

### Streamlit Cloud Steps

1. Open Streamlit Cloud and create a new app.
2. Select the GitHub repository and branch.
3. Set the main file path to:

```text
FixedIncomeLab/app.py
```

4. Streamlit Cloud will install dependencies from:

```text
FixedIncomeLab/requirements.txt
```

5. Click Deploy.

## Dependencies

- Streamlit
- Plotly
- NumPy
- SciPy
- Pandas
- OpenPyXL
- Kaleido, optional but recommended for PNG/SVG export

## Modules

- Risk Neutral World: compare real-world and risk-neutral GBM simulations.
- Black-Scholes Lab: option prices, Greeks, surfaces, implied volatility, derivation notes.
- Merton Credit Model: structural credit model, PD, equity, debt, recovery, LGD, spread.
- Credit Spread Curve: Merton credit spread term structure, PD curve, debt value curve, spread heatmap.
- Vasicek Interest Rate Model: short-rate paths, zero-coupon prices, yield curves, duration and convexity.
- CIR Interest Rate Model: non-negative short-rate simulation, zero-coupon pricing, Vasicek comparison.
- Term Structure PDE: bond pricing PDE and interactive price surface.
- Ito Formula Visualizer: Brownian motion, Ito integral, quadratic variation, Ito formula verification.
- Bond Pricing PDE Visualizer: Vasicek PDE and bond price surface.
- Merton Credit Surface: PD and credit spread surfaces over leverage and maturity.
- Default Time Simulator: first-passage default time visualization and barrier crossing animation.
- Multi-factor Yield Curve Models: Vasicek, CIR, and Hull-White style yield curve comparison.
- Duration Convexity Lab / Bond Pricing Lab: bond price, duration, modified duration, convexity, price sensitivity.
- Pricing Theory Roadmap: network graph linking stochastic calculus to pricing models.
- Feynman-Kac Visualizer: compare PDE or closed-form prices with discounted Monte Carlo expectations.
- Calibration Lab: calibrate Vasicek to a yield curve and Merton to credit spreads.
- Yield Curve Market Data: upload CSV/Excel or read public CSV URLs, normalize maturity/yield data, visualize yield curves and forward rates.
- Nelson-Siegel NSS Calibration: fit Nelson-Siegel and Nelson-Siegel-Svensson curves to market yield data.
- Credit Spread Calibration: upload issuer, sector, or index credit spread data and fit a smooth spread curve.
- Bond Portfolio Analytics: upload bond holdings and calculate market value, duration, convexity, DV01, allocation, and risk contribution.
- Research Notebook: capture data sources, research hypotheses, findings, and export a Markdown research note.
- Reading Guide: map modules to Shreve Vol II, Bjork, Brigo & Mercurio, Duffie & Singleton, and Veronesi.
- Model Validation: automatic sanity checks for core model identities and numerical constraints.

## Market Data Upload Formats

Yield curve CSV/Excel files should include:

```text
maturity,yield
0.5,5.25
1,5.05
2,4.75
```

Credit spread files should include:

```text
maturity,spread_bps
1,55
3,95
5,130
```

Bond portfolio files should include:

```text
bond_id,face,coupon,maturity,ytm,frequency,sector,rating
CORP-A-2029,750000,0.055,4.8,0.056,2,Industrial,A
```

The app can also read public CSV URLs when the source server allows direct CSV access. For production research, save the downloaded market snapshot with a valuation date for reproducibility.

## Example Data

The `examples/` folder contains minimal upload-ready CSV files:

- `examples/yield_curve_sample.csv`: sample maturity/yield curve.
- `examples/credit_spread_sample.csv`: sample maturity/spread data in bps.
- `examples/bond_portfolio_sample.csv`: sample bond portfolio with coupon, maturity, yield, sector, and rating.

Use these files to verify upload workflows on Streamlit Cloud before connecting real market data.

## Learning Modes

The sidebar provides two modes:

- Beginner Mode: concise interpretation and reduced derivation detail.
- Graduate Mode: full derivation roadmap, PDE links, martingale and measure-theoretic interpretation.

## Validation

Open the `Model Validation` tab before deployment or demos. It checks:

- Black-Scholes put-call parity
- Merton equity plus debt equals firm value
- Vasicek zero-coupon prices are in a stable range
- CIR simulated rates are non-negative
- Risk-neutral GBM simulation mean is close to the theoretical expectation

## Notes

All charts are built with Plotly. HTML chart export works without extra system dependencies. PNG/SVG export uses Kaleido.

## Author

Created by **王文湛**.

Project focus: fixed income research, credit risk modeling, yield curve calibration, and quantitative portfolio analytics.

## Troubleshooting

- `ModuleNotFoundError`: confirm Streamlit Cloud is reading `FixedIncomeLab/requirements.txt`.
- Excel upload fails: ensure `openpyxl` is installed and the file extension is `.xlsx` or `.xls`.
- CSV upload fails: confirm the file has headers and includes the required columns shown above.
- Yield curve looks 100x too high or low: use either decimal yields such as `0.0525` or percentage yields such as `5.25`; the app auto-converts percentage-like inputs.
- PNG/SVG export unavailable on Streamlit Cloud: this is usually caused by Kaleido requiring Chrome in the cloud runtime. The app keeps HTML export available and shows a non-fatal message for PNG/SVG.
- App is slow after many parameter changes: use the app menu to rerun or clear cache; heavy Monte Carlo and surface computations are cached with `st.cache_data`.
- Public CSV URL fails: some data vendors block direct requests. Download the CSV locally and upload it instead.
