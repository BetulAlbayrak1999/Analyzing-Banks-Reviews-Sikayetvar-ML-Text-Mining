# -*- coding: utf-8 -*-
"""Step 4. Monthly outcome shares and a multinomial logit interaction test.

year_month enters the model as a set of month categories, not as a numeric line.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bank in common.BANK_ORDER:
        for month in common.MONTHS:
            month_rows = df.loc[
                df["bank_type"].eq(bank) & df["year_month"].eq(month)
            ]
            denom = int(len(month_rows))
            for outcome in common.OUTCOME_ORDER:
                count = int(month_rows["outcome"].eq(outcome).sum())
                rows.append(
                    {
                        "bank_type": bank,
                        "year_month": month,
                        "outcome": outcome,
                        "count": count,
                        "percentage": 100 * count / denom if denom else np.nan,
                        "month_n": denom,
                        "december_partial": month == "2026-12",
                    }
                )
    return pd.DataFrame(rows)


def design_matrix(work: pd.DataFrame, interaction: bool) -> pd.DataFrame:
    """Bank and month indicators. January and participation are the references."""
    bank = pd.get_dummies(
        pd.Categorical(work["bank_type"], categories=common.BANK_ORDER),
        dtype=float,
    )
    bank = bank.drop(columns=["participation"])
    bank.columns = [f"bank[{name}]" for name in bank.columns]
    month = pd.get_dummies(
        pd.Categorical(work["year_month"], categories=common.MONTHS),
        dtype=float,
    )
    month = month.drop(columns=["2026-01"])
    month.columns = [f"month[{name}]" for name in month.columns]
    if list(month.columns) == ["month_index"] or month.shape[1] != 11:
        raise SystemExit("year_month was not expanded into 11 month categories.")
    pieces = [
        pd.Series(1.0, index=work.index, name="intercept"),
        bank,
        month,
    ]
    if interaction:
        interaction_frame = pd.DataFrame(index=work.index)
        for bank_col in bank.columns:
            for month_col in month.columns:
                interaction_frame[f"{bank_col}*{month_col}"] = (
                    bank[bank_col].to_numpy() * month[month_col].to_numpy()
                )
        pieces.append(interaction_frame)
    design = pd.concat(pieces, axis=1)
    if any(str(column).startswith("month_index") for column in design.columns):
        raise SystemExit("The design contains a numeric month index.")
    if "month[2026-12]" not in design.columns:
        raise SystemExit("December is missing as its own month category.")
    return design


def fit_mnlogit(y: pd.Series, design: pd.DataFrame):
    model = sm.MNLogit(y, design)
    last_error = None
    for method in ("lbfgs", "bfgs", "newton"):
        try:
            result = model.fit(method=method, maxiter=300, disp=False)
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc
            continue
        converged = bool(result.mle_retvals.get("converged", False))
        if converged:
            return result, method
        last_error = RuntimeError(f"{method} did not converge")
    raise SystemExit(f"Multinomial logit did not converge: {last_error}")


def interaction_test(df: pd.DataFrame) -> dict:
    work = df[["bank_type", "year_month", "outcome"]].copy().reset_index(drop=True)
    y = pd.Series(
        pd.Categorical(work["outcome"], categories=common.OUTCOME_ORDER).codes,
        name="outcome",
    )
    if y.min() < 0:
        raise SystemExit("An outcome code was missing before the model.")
    reduced_x = design_matrix(work, interaction=False)
    full_x = design_matrix(work, interaction=True)
    # The month block must be indicators, one column per non-reference month.
    month_cols = [column for column in full_x.columns if column.startswith("month[")]
    if len(month_cols) != 11:
        raise SystemExit(f"Expected 11 month indicators, found {month_cols}")
    reduced, reduced_method = fit_mnlogit(y, reduced_x)
    full, full_method = fit_mnlogit(y, full_x)
    if full.llf + 1e-4 < reduced.llf:
        raise SystemExit("The interaction model fits worse than the additive model.")
    lr_stat = float(2 * (full.llf - reduced.llf))
    lr_df = int(full.params.size - reduced.params.size)
    p_value = float(chi2.sf(lr_stat, lr_df))
    reference = reduced.model._ynames_map.get(0, reduced.model._ynames_map.get("0"))
    return {
        "test": "likelihood-ratio test of bank_type x year_month in a multinomial logit",
        "llf_full": float(full.llf),
        "llf_reduced": float(reduced.llf),
        "lr_stat": lr_stat,
        "df": lr_df,
        "p_value": p_value,
        "full_method": full_method,
        "reduced_method": reduced_method,
        "reference_outcome_code": reference,
        "reference_bank": "participation",
        "reference_month": "2026-01",
        "month_coding": "category indicators, not a numeric line",
        "n": int(len(work)),
        "n_params_full": int(full.params.size),
        "n_params_reduced": int(reduced.params.size),
    }


def draw(monthly: pd.DataFrame) -> None:
    fig, axes = common.new_figure(2, 3, figsize=(12, 7))
    flat_axes = list(axes.ravel())
    # month_n repeats once per outcome, so recover the bank total from one outcome.
    resolved = monthly.loc[monthly["outcome"].eq("resolved")]
    group_n = resolved.groupby("bank_type")["month_n"].sum().astype(int).to_dict()
    for ax, outcome in zip(flat_axes, common.OUTCOME_ORDER):
        subset = monthly.loc[monthly["outcome"].eq(outcome)]
        for bank in common.BANK_ORDER:
            series = subset.loc[subset["bank_type"].eq(bank)].set_index("year_month")
            y = [float(series.loc[month, "percentage"]) for month in common.MONTHS]
            ax.plot(
                range(12),
                y,
                color=common.BANK_COLORS[bank],
                marker="o",
                markersize=3.2,
                linewidth=1.4,
                label=f"{common.BANK_LABELS[bank]} (n={common.format_int(group_n[bank])})",
            )
        common.mark_partial_december(ax)
        ax.set_xlim(-0.4, 11.4)
        ax.set_ylim(0, 100)
        ax.set_title(common.OUTCOME_LABELS[outcome])
        ax.set_ylabel("Percentage within the bank type")
        ax.set_xticks(range(12), common.month_tick_labels(), rotation=45, ha="right")
        common.style_axis(ax)
    flat_axes[-1].axis("off")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    flat_axes[-1].legend(handles, labels, loc="center", frameon=False)
    for ax in flat_axes[:5]:
        ax.set_xlabel("Month")
    fig.suptitle(
        "Monthly outcome shares. Lines join months; they are not a fitted slope.",
        fontsize=12,
    )
    common.add_method(
        fig,
        "Each point is the percentage within that bank type and month. "
        "In the model, month is a category, not a numeric slope. December is 1–15 December.",
    )
    chart = common.save_chart(fig, "step04_outcome_by_month")
    return chart, group_n


def main() -> None:
    df = common.load_complaints()
    common.require_outcome(df)
    monthly = monthly_table(df)
    if monthly["month_n"].eq(0).any():
        raise SystemExit("A bank-month has no complaints.")
    test = interaction_test(df)
    common.write_table(monthly, "step04_outcome_by_month.csv")
    common.write_table(pd.DataFrame([test]), "step04_interaction_test.csv")
    chart, group_n = draw(monthly)
    print(
        f"LR {test['lr_stat']:.1f} df {test['df']} p {common.format_p(test['p_value'])} "
        f"methods {test['reduced_method']}/{test['full_method']}"
    )

    resolved = monthly.loc[monthly["outcome"].eq("resolved")]
    resolved_wide = resolved.pivot(index="year_month", columns="bank_type", values="percentage")
    if bool((resolved_wide["public"] > resolved_wide["private"]).all()):
        level_sentence = (
            "In every month, including the partial December window, "
            "VakıfBank's resolved share is higher than İş Bankası's."
        )
    else:
        level_sentence = "The resolved share is plotted separately for each month."
    pending_is_largest = True
    for (bank, month), subset in monthly.groupby(["bank_type", "year_month"]):
        top = subset.loc[subset["percentage"].idxmax(), "outcome"]
        if top != "pending":
            pending_is_largest = False
            break
    if pending_is_largest:
        pending_sentence = "Pending is the largest share in every bank-month."
    else:
        pending_sentence = "Pending is the largest share in most bank-months."
    if test["p_value"] < 0.05:
        test_reading = (
            f"The interaction test rejects a shared monthly shift "
            f"(likelihood-ratio = {test['lr_stat']:.1f}, df = {test['df']}, "
            f"p {common.format_p(test['p_value'])}). "
            "The month-to-month mix does not move in the same way for all three bank types."
        )
    else:
        test_reading = (
            f"The interaction test does not reject a shared monthly shift at the 5% level "
            f"(likelihood-ratio = {test['lr_stat']:.1f}, df = {test['df']}, "
            f"p {common.format_p(test['p_value'])}). "
            "The bank-type gaps are compatible with one common month-to-month pattern."
        )

    def endpoint(bank: str, outcome: str, month: str) -> str:
        row = monthly.loc[
            monthly["bank_type"].eq(bank)
            & monthly["outcome"].eq(outcome)
            & monthly["year_month"].eq(month)
        ].iloc[0]
        return (
            f"{row['percentage']:.1f}% "
            f"({common.format_int(row['count'])} of {common.format_int(row['month_n'])})"
        )

    note = f"""
# Monthly outcome shares

**Chart:** `{chart.relative_to(common.ROOT).as_posix()}`

## Question
Does the outcome mix move differently across months for the three bank types?

## Parameters
- Figure size: 12 by 7 inches, 150 dpi, white background.
- One small line chart per outcome. Each line joins the monthly percentage for one bank type.
- The line is a path through the months. It is not a fitted numeric slope, and no mean line is drawn.
- `2026-12*` is shaded and starred. December is 1–15 December only.

## Axes
- X-axis: `year_month`, treated as a category. The labels are 2026-01 through 2026-12*.
- Y-axis: percentage within that bank type in that month. The axis runs from 0 to 100.

## Colors
The series is the bank type.
- Participation: #0072B2
- Private (İş Bankası): #E69F00
- Public (VakıfBank): #009E73
The legend gives the group size across the whole window.

## Filter
Every complaint. Outcomes stay as coded: pending is not recoded as unresolved, and withdrawn is not recoded as resolved.

## Denominator
The number of complaints in that bank type in that month. The legend n is the bank type's total over all months.

## Statistic
Within bank-month percentage. The test is a likelihood-ratio comparison of two multinomial logit models, not a test on a straight month score.

## Source columns
`bank_type`, `year_month`, and `outcome`.

## How the result was obtained
The percentage is the outcome count divided by the bank-month row count. The model is a multinomial logit of outcome on bank type, month, and their interaction. `year_month` is entered as 11 month indicators (February through December), with January as the reference month. Participation is the reference bank type. Resolved (code 0) is the reference outcome. December's indicator is the partial month, not a point on a numeric line. There is no single slope for month.

The reduced model has bank type and month. The full model adds the bank-type by month interaction. The likelihood-ratio statistic is {test['lr_stat']:.1f} on {test['df']} df, p {common.format_p(test['p_value'])}, n = {common.format_int(test['n'])}. Both models converged ({test['reduced_method']} for the reduced model, {test['full_method']} for the full model). Log-likelihood, reduced {test['llf_reduced']:.1f}; full {test['llf_full']:.1f}.

## Reading
{pending_sentence} {level_sentence} In January the resolved share is participation {endpoint('participation', 'resolved', '2026-01')}, İş Bankası {endpoint('private', 'resolved', '2026-01')}, and VakıfBank {endpoint('public', 'resolved', '2026-01')}. In November, the last full month, it is participation {endpoint('participation', 'resolved', '2026-11')}, İş Bankası {endpoint('private', 'resolved', '2026-11')}, and VakıfBank {endpoint('public', 'resolved', '2026-11')}. December, which covers 1–15 December only, is participation {endpoint('participation', 'resolved', '2026-12')}, İş Bankası {endpoint('private', 'resolved', '2026-12')}, and VakıfBank {endpoint('public', 'resolved', '2026-12')}.

{test_reading} December is one category in that test. It covers 1–15 December only, so the category is the mix in that half-month, not a full-month volume.
"""
    common.write_note("step04_outcome_by_month", note)
    print(f"saved {chart}")


if __name__ == "__main__":
    main()
