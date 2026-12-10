<p align="center">
  <img src="images/hero.gif" width="100%" alt="Animated drafting-sheet banner: 150 earnings releases, earnings days move 2 to 6 times more than normal days, beside a rotating 3D scatter of every release by EPS surprise, prior run-up and two-day abnormal return.">
</p>

# Payments Earnings Event Study: Visa, Mastercard and Peers

| Sample | Result | What didn't work | Method |
|---|---|---|---|
| **150 releases**, 6 payments stocks, 2019-2026 | Earnings days move **2-6×** more than normal days (p ≤ 0.002, every stock) | EPS surprise and prior run-up did **not** predict direction | Market-model event study, hypotheses written down before the tests |

**Question.** How much do earnings releases move payments stocks, and can the size or direction of the reaction be predicted?

**Main finding.** Across **150 earnings releases from six companies** (V, MA, AXP, PYPL, FIS, GPN; 25 each), earnings days move
these stocks roughly 2 to 6 times more than normal days (p <= 0.002 for each stock). The study did not establish that EPS
surprises or the prior 60-day run-up predicted the direction of the reaction.

![Sheet 02: paired 3D blocks per stock, earnings reaction day against all other days, with ratios from 2.3x (MA) to 5.9x (PYPL).](images/earnings_vs_other.png)
*Mean absolute abnormal return (market model vs SPY), earnings reaction day against all other days, per stock. Values are from
the table in section 2. The "other days" figures are produced by `run_analysis.py`.*

**Full write-up:** the sections below cover the [risk profile](#1-risk-profile-2025-10-03-to-2026-10-02-run_analysispy),
the [event study and hypothesis tests](#2-earnings-event-study-event_studypy), and [limitations](#limitations).
Run it yourself with `python run_analysis.py` (see [how to run](#project-structure-and-how-to-run)).

**Status:** Complete. Findings are sample-specific (one year of data for the risk figures, 25 earnings releases per stock). Methods and limitations are documented below.

Python analysis of Visa (V) and Mastercard (MA) against the S&P 500 (SPY): a risk profile over a fixed one-year window, and an event study of earnings reactions across V, MA and four payments peers (AXP, PYPL, FIS, GPN).

## Findings
- Earnings days move these stocks roughly 2 to 6 times more than normal days, in all six stocks (p <= 0.002 each).
- Neither the EPS surprise nor the prior 60-day run-up predicts the direction of the earnings reaction in this sample (hypotheses written down before running, results reported as found).
- V's 8.8-point lead over MA over the year is ordinary for the pair: about 0.6 to 0.7 standard deviations of their annualised tracking error (11.7%), depending on the exact one-year window.
- V and MA earnings windows explain only +1.9 points of the +7.5-point one-year gap; the rest accrued on other days.

**Why the gap is quoted as both 8.8 and 7.5 points.** They are two different measures of the V-minus-MA gap:

| Figure | What it is | Window | Where it comes from |
|---|---|---|---|
| 8.8 points | Compounded total return, V +5.09% minus MA -3.75% | 2025-10-03 to 2026-10-02 (the risk window) | `outputs/risk_summary.csv` |
| 8.67 points | Sum of daily V-minus-MA return gaps | same risk window | `run_analysis.py`, risk section |
| 7.51 points | Sum of daily V-minus-MA return gaps over the last 252 trading days of the event-study price sample | last 252 trading days ending 2026-10-02 | `gap_decomposition` in `event_study.py` |

The first date of the 252-day window behind the 7.51 figure is not recorded in this README, so treat 8.8 and 7.5 as two different measures of the V-minus-MA gap, not a reconciled pair.

## 1. Risk profile (2025-10-03 to 2026-10-02, `run_analysis.py`)
| | Total return | vs SPY | Ann. vol | Downside dev | Max drawdown | Beta vs SPY | Sharpe | Sortino |
|---|---|---|---|---|---|---|---|---|
| V | 5.09% | -11.16% | 22.03% | 14.21% | -17.18% | 0.29 | 0.17 | 0.26 |
| MA | -3.75% | -19.99% | 22.41% | 15.80% | -18.48% | 0.29 | -0.22 | -0.32 |
| SPY | 16.25% | n/a | 13.01% | 8.84% | -8.88% | 1.00 | 0.94 | 1.39 |

Sharpe = (average daily return x 252 - risk-free rate) / annualised volatility, with the risk-free rate set to the average 3-month T-bill yield (^IRX) over the sample (printed by the script). Downside deviation counts only days below 0. Drawdown counts the starting $1 as the first peak.

V and MA move together (daily return correlation 0.86). Their link to the market has weakened steadily: beta vs SPY was about 1.1 for V and 1.3 for MA in 2019-2021, 0.6-0.9 for both in 2023-2025, and about 0.25 in 2026 to date (weekly-return beta over the last three years: V 0.72, MA 0.78; last 60 trading days, daily: V 0.03, MA 0.07). The one-year beta of 0.29 is therefore real but recent, and "return vs SPY" (a beta-of-1 comparison) overstates how much they underperformed what their market exposure implies. I have not tested why the link weakened.

![Risk chart](outputs/risk_chart.png)

## 2. Earnings event study (`event_study.py`)
Market-model abnormal returns: beta and alpha vs SPY estimated on the 250 trading days ending 30 days before each reaction day. Primary window is [0, +1] from the announcement date. 25 releases per stock, 150 events.

| Stock | Beat rate | Mean abs. reaction [0,+1] | Abs. abnormal return, earnings day vs other days |
|---|---|---|---|
| V | 96% | 2.6% | 2.56% vs 0.78% |
| MA | 96% | 2.4% | 2.00% vs 0.87% |
| AXP | 80% | 3.9% | 3.81% vs 0.98% |
| PYPL | 80% | 8.3% | 7.90% vs 1.35% |
| FIS | 84% | 6.0% | 5.25% vs 1.11% |
| GPN | 84% | 5.6% | 5.56% vs 1.18% |

- **H1 (earnings days are bigger than normal days): supported** for every stock (Welch t-test on absolute values, p <= 0.002; approximate with n = 25). This test is run separately per stock -- each stock's reaction days against its own other days, never pooled across tickers -- so the same-day correlation across V/MA/AXP/PYPL/FIS/GPN that affects H2 and H3 below has nothing to bias here: checked, and the numbers are unchanged from before that fix.
- **H2 (reaction rises with EPS surprise): not supported.** Standard errors below are clustered on `reaction_date` where a group actually has shared dates ("all" and "peers only": 13 of the 150 reaction dates in this sample are shared by two or three of these six stocks, e.g. FIS and GPN both reacted on 2020-10-29); groups where every event has its own unique date ("core only" and every single-ticker group) use HC3 instead, since clustering on all-unique dates is mathematically identical to HC1, which understates the true SE at small n (see "How the correction worked" below). Peers only: slope +0.0007 per percentage point of surprise (R2 = 0.01, p = 0.17, clustered; Spearman rho = 0.05, p = 0.65). V and MA only: slope +0.0012 (R2 = 0.03, p = 0.10, HC3) -- V and MA never share a reaction date in this sample, so this is a heteroskedasticity correction, not a clustering one.
- **H3 (reaction falls with the prior 60-day market-adjusted run-up): not supported.** Peers only: slope +0.023 (R2 = 0.001, p = 0.73, clustered), the opposite sign. V and MA only: slope +0.067 (R2 = 0.02, p = 0.42, HC3).
- 36 p-values are reported across the H2 and H3 regressions (9 groups x 2 hypotheses x 2 methods: the OLS p using cluster or HC3 as above, and the Spearman p). Two fall below 0.05: V, Spearman, H3 (p = 0.03, wrong sign, unaffected by any of this) and GPN, H2 (p = 0.049, HC3, wrong sign: GPN's slope is negative, surprise predicted positive) -- barely below the line, not comfortably below it; an earlier version of this fix used HC1 for single-ticker groups and got p = 0.01 for the same regression, which is exactly the anti-conservative behavior HC3 exists to correct for. Two of 36 is close to the 5% rate chance alone produces, so neither is treated as a finding.

![Sheet 03: 3D scatter of all 150 releases by EPS surprise, prior 60-day run-up and CAR[0,+1], with the regression results beside it; the cloud shows no tilt.](images/surprise_cloud.png)

<details>
<summary><b>How the standard-error correction worked</b> (checked 2026-11-11)</summary>

**How the correction worked (checked 2026-11-11, previously used plain OLS via `scipy.stats.linregress`, which assumes independent errors):** switching to robust standard errors did not change any slope or R2 -- those are OLS point estimates, unaffected by how the covariance is estimated. It also did not uniformly loosen the H2/H3 p-values: all three pooled H2 p-values got *tighter* (all: 0.22 -> 0.12; peers-only: 0.33 -> 0.17; core-only: 0.23 -> 0.10), while all three pooled H3 p-values got looser (all: 0.47 -> 0.54; peers-only: 0.71 -> 0.73; core-only: 0.35 -> 0.42). This is a real property of robust standard errors, not a bug: with few actual shared dates (13 of 136 unique reaction dates for "all" H2/H3; 4 of 96 for peers-only; 0 of 50 for core-only), the dominant effect for most groups is the move from a homoskedasticity assumption to a heteroskedasticity-robust one, which can tighten or loosen a given regression depending on how the regressor's variance relates to the residual's -- it is not guaranteed to move p-values in one direction. Verified the peers-only H2 number against plain HC1 (heteroskedasticity-robust, no clustering): HC1 gives p = 0.168, clustered gives p = 0.168 -- identical to three decimal places, confirming the actual date-clustering there (as opposed to heteroskedasticity) does almost nothing extra. For groups with zero shared dates (core-only, every single-ticker group), clustering is not actually possible -- every cluster has one observation, which collapses to HC1 -- so those groups use HC3 instead: it adds a leverage-based small-sample correction HC1 lacks, which is why core-only's H2 p moved from 0.07 (HC1-equivalent, in an earlier pass) to the 0.10 reported above, and why GPN's H2 p moved from 0.01 to 0.049. No pooled H2 or H3 result crosses p < 0.05 either way, so the "not supported" conclusions are unchanged.

</details>

## 3. Why did V and MA diverge?

![Sheet 04: 3D stacked block splitting the +7.51-point V-minus-MA gap into +1.93 points from earnings windows and +5.59 from other days, beside the V, MA and SPY risk table.](images/v_vs_ma.png)

The one-year gap (summed daily returns 8.67%; tracking error 11.68%; ratio 0.74, or 0.64 over the last 252 trading days) is ordinary for the pair. The largest single-day gap was Visa's reaction on 2026-04-29 (+8.26% vs MA +3.47%) after it reported fiscal Q2 after the close on 2026-04-28: adjusted EPS $3.31 vs. $3.10 consensus, revenue +17%, raised full-year guidance, and a $20B buyback. But earnings windows did not drive the full-year gap: V and MA earnings windows contributed +1.93 points of +7.51, and other days +5.59, because V's April gain was partly offset by MA outperforming V by about 2.8 and 3.2 points on its own earnings days in January and July. MA beat Q1 consensus (adjusted EPS $4.60 vs. $4.41) but fell on 2026-04-30, apparently because April-to-date data showed slowing cross-border growth. The explanations for the two April moves come from news coverage and have not been checked against primary filings. The largest gap days come from an exploratory listing in `run_analysis.py`; picking the top five after the fact is not a test.

## Pre-registered hypotheses (written before running the tests)
H3: the earnings reaction (CAR[0,+1]) is negatively related to the stock's market-adjusted return over the 60 trading days before the announcement. Primary test: pooled regression across both stocks, predicted slope < 0. The per-stock regressions are secondary.

V and MA were analysed first. I then added four peers (AXP, PYPL, FIS, GPN) as a replication on new data. Primary tests: H2 (reaction rises with EPS surprise, slope > 0) and H3 (slope < 0), on the peers-only sample. EPS surprise is winsorised at +/-50 percentage points and Spearman rank correlation is the robustness check. I will not change windows or the model after seeing results. Events in the same quarter share market conditions, so p-values on pooled samples are optimistic; the H2/H3 regressions cluster standard errors by exact reaction date (fixed 2026-11-11, see below), which corrects for the case where two of these six stocks react on the literally same calendar day, but not for the weaker, same-quarter-but-different-day correlation this sentence originally flagged -- that broader risk is still unaddressed.

## Data checks (Phase 0 diagnostics)
- Prices: 1,845 trading days (2019-06-03 to 2026-10-02), no duplicate dates, longest gap 4 days (Labor Day weekend). The largest daily moves fall on known events (March 2020; SPY +10.5% on 2025-04-09).
- Earnings timing: Visa reports after the close. Yahoo stamps 16:00 for 47 of 49 Visa events, and day +1 has the larger market-adjusted move in 40 of 49. Two events are stamped 06:00, probably wrongly. Visa's 2026 release dates (Jan 29, Apr 28, Jul 28) were confirmed against its filings and press releases. Mastercard releases before the open (its July 30 call was at 9:00 a.m. ET), but Yahoo's timestamps (mostly 08:00) are approximate, and day 0 had the larger move in only 19 of 49 events. The primary [0, +1] window is robust to this; the event-time profile below shows MA peaking on day 0, as expected for a before-open release, so the day-count is a noisy measure.

## Event-time profile: timing and spillovers
Mean absolute abnormal return in %, by trading day relative to the announcement date (day 0). Day 0 is the announcement date itself, so the profile does not depend on the before-open / after-close assumption (`run_analysis.py`).

| Day | V | MA | AXP | PYPL | FIS | GPN |
|---|---|---|---|---|---|---|
| -3 | 0.76 | 0.74 | 1.09 | 1.15 | 1.29 | 1.37 |
| -2 | 0.58 | 0.71 | 0.68 | 0.87 | 1.01 | 1.13 |
| -1 | 0.59 | 1.56 | 0.99 | 1.37 | 1.27 | 1.10 |
| 0 | 0.76 | 2.03 | 3.80 | 3.89 | 5.10 | 5.53 |
| 1 | 2.54 | 1.07 | 1.36 | 5.61 | 2.06 | 1.83 |
| 2 | 1.31 | 0.99 | 1.04 | 1.83 | 1.44 | 1.34 |
| 3 | 0.83 | 1.07 | 0.85 | 2.02 | 1.32 | 1.59 |
| 4 | 0.65 | 0.80 | 0.89 | 1.30 | 1.03 | 1.25 |
| 5 | 1.04 | 0.92 | 1.04 | 1.55 | 1.13 | 1.61 |

![Sheet 01: 3D terrain of mean absolute abnormal return by stock and trading day from -3 to +5; Visa and PayPal peak on day +1, the others on day 0.](images/event_terrain.png)

- Peak day: V on day +1 (reports after the close); MA, AXP, FIS and GPN on day 0 (before the open). PYPL peaks on day +1 but also has a large day 0, so its Yahoo timestamps look mixed. This supports the timing used in the event study.
- Possible spillover (a hypothesis, not tested): MA's day -1 (1.56 vs about 0.7 on days -3 and -2) and V's day +2 (1.31 vs 0.58-0.83 on other non-reaction days) are elevated. In April and July 2026 Visa reported on a Tuesday after the close and Mastercard on the Thursday before the open, so MA's day -1 was Visa's reaction day and V's day +2 was Mastercard's announcement day. For example MA rose 3.47% on 2026-04-29 and V fell 1.50% on 2026-04-30. This looks like earnings news transferring between the two companies. If true, V and MA events are not independent -- but this is a next-day lag (V's day +2 is MA's own announcement day), not a same-day overlap, so clustering by exact reaction date (see H2/H3 above) does not correct for it. It remains an open risk that the pooled p-values are optimistic.

## Beta over time
Rolling 126-day beta of V and MA vs SPY, 2019-2026 (`outputs/rolling_beta.png`).

![Rolling beta](outputs/rolling_beta.png)

## Limitations
- One year of data for the risk figures; 25 events per stock for the event study.
- Yahoo Finance data is not institutional quality. Consensus EPS is a rough proxy, and AXP's mean surprise of 36% reflects outliers (surprise is winsorised for the regressions). No revenue or guidance data, which likely drive reactions; that is untested.
- Beta and correlation with SPY are unusually low for V and MA this year and should not be read as long-run properties.
- Annualised volatility assumes returns are roughly independent and normal; real returns have fatter tails.
- H2/H3 standard errors are clustered by exact reaction date (fixed 2026-11-11), which corrects for two of these six stocks reacting on the literally same day (13 of 150 reaction dates are shared). It does not correct for the weaker risk that events in the same quarter, or the next-day spillover described above, share market conditions on different days -- pooled p-values could still be somewhat optimistic for that reason.
- Peers were chosen by me, not by a screen. GPN and FIS had large corporate events in the sample.
- Historical risk does not predict future risk.

## Project structure and how to run
- `config.py`: the pair, peers, benchmark, dates, and the event-study design choices
- `data.py`: downloads and caches data (Yahoo Finance) in `data/raw/`
- `risk.py`: returns, volatility, drawdown, beta, Sharpe, Sortino (no downloads)
- `event_study.py`: market-model abnormal returns, tests, regressions (no downloads)
- `run_analysis.py`: runs everything and writes tables and charts to `outputs/`
- `test_core.py`: tests for the core calculations
- `make_figures.py`: builds the drawing set in `images/` from `outputs/events.csv` and the tables above

```
pip install -r requirements.txt
python -m pytest -q
python run_analysis.py
python make_figures.py      # optional: rebuild images/
```

Change `TICKER_A`, `TICKER_B` and `PEERS` in `config.py` to run another pair. V and MA release timing is set in `RELEASE_TIMING`; other stocks use Yahoo's timestamp, which is approximate. Delete `data/raw/` to download fresh data.

