"""Feature preparation shared by the API and Streamlit."""
import pandas as pd

from api.schemas import BorrowerInput


def borrower_features(borrower: BorrowerInput, columns: list[str]) -> pd.DataFrame:
    data = borrower.model_dump()

    # Derive computed features
    data["credit_to_income_ratio"] = data["amt_credit"] / data["amt_income_total"]
    data["annuity_to_income_ratio"] = (
        (data["amt_annuity"] / data["amt_income_total"]) if data.get("amt_annuity") is not None else None
    )
    data["goods_to_credit_ratio"] = (
        (data["amt_goods_price"] / data["amt_credit"]) if data.get("amt_goods_price") is not None else None
    )
    data["ext_source_sum"] = sum(
        v for v in [data.get("ext_source_1"), data.get("ext_source_2"), data.get("ext_source_3")]
        if v is not None
    )
    data["is_thin_file"] = 1 if not data.get("total_bureau_credits") else 0
    data["owns_car"] = int(data.get("owns_car", False))
    data["owns_realty"] = int(data.get("owns_realty", False))

    data["age_group"] = pd.cut(
        [data["age_years"]], [0, 25, 35, 45, 55, 101],
        labels=["18-24", "25-34", "35-44", "45-54", "55+"], right=False,
    )[0]
    categories = ["gender", "name_contract_type", "occupation_type", "age_group", "organization_type"]
    for name in categories:
        data.setdefault(name, None)
    frame = pd.get_dummies(pd.DataFrame([data]), columns=categories, dtype=int)
    if columns:
        frame = frame.reindex(columns=columns)
        # Only absent category indicators mean zero. Missing measurements stay NaN.
        prefixes = tuple(name + "_" for name in categories)
        indicators = [name for name in columns if name.startswith(prefixes)]
        frame[indicators] = frame[indicators].fillna(0)
    return frame.astype(float)
