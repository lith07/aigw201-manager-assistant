"""ML tool about products: which products are bought together (market basket analysis)."""

from __future__ import annotations

from src.models.baskets import MIN_CONFIDENCE, MIN_COUNT, MIN_SUPPORT, rules_for_product
from src.tools.common import ToolInputError, is_blank
from src.tools.store import DataStore

HOW_TO_READ = (
    "in_pct_of_its_orders (confidence) = of the orders with the first product, the share that "
    "also had the other one. lift = how many times more likely the other product is in an order "
    "that has the first one than in any order (1 = no link; 2 or more = a strong link)."
)


def _product(baskets, column: int) -> dict:
    code = baskets.codes[column]
    return {"stock_code": str(code), "product": str(baskets.names.get(code, code))}


def bought_together(
    store: DataStore, product: str = "", period: str = "last_12_months", top_n: int = 8
) -> dict:
    """Products bought together, for one product or for the shop as a whole."""
    top_n = max(1, min(int(top_n), 20))
    span = store.period(period)
    baskets, rules = store.basket_rules(span)
    if baskets.n < 50:
        raise ToolInputError(
            f"Only {baskets.n} orders in {span.describe()}: too few to find products bought "
            "together. Use a longer period, e.g. last_12_months."
        )
    base = {
        "period": span.describe(),
        "orders_analysed": baskets.n,
        "method": "Market basket analysis: each order is a basket; Apriori finds the product "
        f"sets in at least {MIN_SUPPORT:.0%} of the orders, then association rules are "
        "scored by confidence and lift.",
        "how_to_read": HOW_TO_READ,
    }

    if not is_blank(product):
        code = store.product(product)
        if code not in set(baskets.codes):
            raise ToolInputError(
                f"'{store.products.at[code, 'product']}' was not ordered in {span.describe()}. "
                "Try a longer period."
            )
        column = baskets.column(code)
        orders_with = int(baskets.matrix[:, column].sum())
        found = rules_for_product(baskets, code)
        found = found[(found["confidence"] >= 0.1) & (found["lift"] > 1)].head(top_n)
        items = [
            {
                **_product(baskets, int(row.consequent)),
                "orders_together": int(row.count),
                "in_pct_of_its_orders": round(100 * row.confidence, 1),
                "lift": round(float(row.lift), 1),
            }
            for row in found.itertuples()
        ]
        others = [store.products.at[c, "product"] for c in store.product_matches(product)[1:4]]
        result = {
            **base,
            "product": {
                **_product(baskets, column),
                "orders_with_it": orders_with,
                "share_of_orders_pct": round(100 * orders_with / baskets.n, 1),
            },
            "also_bought": items,
        }
        if not items:
            result["notes"] = (
                f"No product was in at least {MIN_COUNT} of its orders with a lift above 1."
            )
        if others:
            result["other_products_matching"] = others
        return result

    pairs = rules[rules["antecedent"].map(len) == 1].copy()
    pairs["first"] = pairs["antecedent"].map(lambda items: items[0])
    pairs["pair"] = [
        tuple(sorted(p)) for p in zip(pairs["first"], pairs["consequent"], strict=True)
    ]
    # One line per pair: keep the direction with the higher confidence.
    best = (
        pairs.sort_values("confidence", ascending=False)
        .drop_duplicates("pair")
        .sort_values(["count", "lift"], ascending=False)
        .head(top_n)
    )
    items = []
    for row in best.itertuples():
        first, then = _product(baskets, int(row.first)), _product(baskets, int(row.consequent))
        items.append(
            {
                "if_bought": first["product"],
                "also_bought": then["product"],
                "stock_codes": [first["stock_code"], then["stock_code"]],
                "orders_together": int(row.count),
                "share_of_orders_pct": round(100 * row.support, 1),
                "in_pct_of_its_orders": round(100 * row.confidence, 1),
                "lift": round(float(row.lift), 1),
            }
        )
    sets_of_three = rules[rules["antecedent"].map(len) == 2].copy()
    sets_of_three["items"] = [
        tuple(sorted((*a, c)))
        for a, c in zip(sets_of_three["antecedent"], sets_of_three["consequent"], strict=True)
    ]
    sets_of_three = sets_of_three.sort_values(["count", "confidence"], ascending=False)
    bundles = []
    for row in sets_of_three.drop_duplicates("items").head(3).itertuples():
        names = [_product(baskets, int(c))["product"] for c in (*row.antecedent, row.consequent)]
        bundles.append(
            {
                "products": names,
                "orders_together": int(row.count),
                "share_of_orders_pct": round(100 * row.support, 1),
            }
        )
    return {
        **base,
        "rules_found": int(len(rules)),
        "top_pairs": items,
        "top_sets_of_three": bundles,
        "notes": f"Pairs ranked by how many orders hold both (rules with confidence at least "
        f"{MIN_CONFIDENCE:.0%}). Products sold in colour or flavour variants often top the "
        "list; give a product name to see what goes with it.",
    }
