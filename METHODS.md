# Measuring the effect of timing

## How much did each cash period matter?

The quantity to explain is the strategy's ending equity minus the ending equity of buy & hold. Adding up missed percentage returns would ignore compounding. Instead, measure how many shares each account could buy at each point in time.

An account holding $q$ shares and cash $C$ at a price $P$ is worth $q + C/P$ shares. Over a price move from $A$ to $B$ without trading, the share count stays fixed. At the final close $F$, the change in purchasing power is worth

$$
C F \left(\frac{1}{B} - \frac{1}{A}\right).
$$

Apply this once from each open to its close and again from that close to the next open. Use cash **after** the opening trade. This assigns the gap into a purchase to the preceding period in cash. The final day ends at the close.

At a fill, a fee or slippage loss of $L$ at the quoted opening price $P$ reduces purchasing power by $L/P$ shares. Its contribution is $-LF/P$. Credit the benchmark's entry costs on the same basis because the comparison subtracts the benchmark.

Both accounts begin with the same purchasing power. Summing the changes therefore gives the full ending gap, up to floating-point rounding. The four columns of `attribution.csv` divide it into

- `cash_intraday` for open-to-close moves while fully in cash
- `cash_overnight` for close-to-next-open moves while fully in cash, including weekends
- `unallocated` for both kinds of moves on the cash left over while holding shares
- `relative_costs` for the difference in trading costs valued at the final close

These contributions describe the realized path. Removing one trade and rerunning the strategy could also change the size of later trades. The daily contributions use the final close, so they are only available after the run.

## A five-row check

Run [the example](examples/overnight.csv) with 1,000 starting cash and zero costs. Monday's signal buys ten shares on Tuesday at 100. The strategy sells at Wednesday's open of 100, buys back at Thursday's open of 80, then sells at Friday's open of 80. It ends with 1,000. Buy & hold still owns ten shares worth 400.

| Time in cash | Asset price | Change in purchasing power | Effect at Friday's close of 40 |
| --- | --- | --- | ---: |
| Wednesday open to close | 100 → 50 | +10 shares | +400 |
| Wednesday close to Thursday open | 50 → 80 | −7.5 shares | −300 |
| Friday open to close | 80 → 40 | +12.5 shares | +500 |
| **Total** | | **+15 shares** | **+600** |

Ignoring the overnight rebound would overstate the benefit by 300.

## Did the dates matter?

Record whether the strategy held shares immediately after each open. Move this entire sequence forward by one session, wrapping the final observation to the beginning. Repeat for every distinct offset, excluding the original sequence.

Keep shifts whose first **and** last positions match the original. A circular shift preserves time invested and the number of transitions around the circle. Matching the endpoints preserves the transition removed at the sample boundary and the initial purchase decision. That fixes the counts of buys and sells, including whether an open trade remains at the end.

Each alternative starts with the same cash. For a long interval with allocation $a$, multiply wealth by

$$
(1-a) + a\frac{\text{net exit value per share}}{\text{entry cost per share}}.
$$

The entry cost includes slippage and commission. A sale deducts both. An interval still open at the end uses the final close without an exit fee. Cash intervals leave wealth unchanged. This gives the same terminal value as replaying the shifted signals through the daily engine, without storing a balance series for every shift.

The reported count includes only strictly worse alternatives. Returns within a tolerance of $10^{-12}$ times the larger of one and the strategy's gross growth factor count as ties. A constant schedule has no distinct shifts. Matching endpoints can also leave very few alternatives. The shifts share one price history, can split a holding period at the sample boundary, and use decisions made later in the sample. The fraction beaten has no interpretation as a p-value or forecast.

## Performance conventions

- Returns run from the previous closing equity to the current closing equity. The first return uses initial cash. Drawdown is the percentage below the highest balance so far, including initial cash.
- Annualized growth uses 252 sessions per year and is shown after 252 observations. Volatility uses the sample standard deviation of daily returns multiplied by $\sqrt{252}$.
- Sharpe divides average daily excess return by daily volatility and scales the result by $\sqrt{252}$. An annual risk-free rate $r$ becomes $(1+r)^{1/252}-1$ per session. For example, `--risk-free-rate 0.04` specifies 4% annually and only affects Sharpe.
- Total P&L includes open positions. Mean trade return and win rate use completed round trips after costs. Undefined statistics appear as `n/a` or empty CSV cells. Calendar-year returns include partial years.
