"""Market basket analysis: which products are bought together (Apriori + association rules).

Each order (invoice) is a basket of products. Apriori finds the itemsets that appear in at
least `min_support` of the baskets, one size at a time: a set of 3 can only be frequent if every
pair inside it is frequent, so most candidates are never counted. From each frequent itemset we
make rules "if a basket has A (and B), it also has C" and measure them:

    support    = share of all baskets that hold the whole itemset
    confidence = support(itemset) / support(antecedent)
                 ("of the orders with A, the share that also have C")
    lift       = confidence / support(C)
                 (how many times more likely C is when A is in the basket; 1 = no link)

Baskets are a sparse 0/1 matrix (orders x products), so counting pairs is one matrix product.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse

MIN_SUPPORT = 0.01  # an itemset must be in at least 1% of the orders
MIN_CONFIDENCE = 0.3
MIN_COUNT = 10  # and in at least 10 orders, so short periods do not give rules from 2 orders


@dataclass
class Baskets:
    """Orders x products as a sparse 0/1 matrix, with the product codes and names."""

    matrix: sparse.csc_matrix
    codes: np.ndarray  # stock code of each column
    names: pd.Series  # stock code -> description

    @property
    def n(self) -> int:
        return self.matrix.shape[0]

    @property
    def support(self) -> np.ndarray:
        return np.asarray(self.matrix.sum(axis=0)).ravel() / self.n

    def column(self, code: str) -> int:
        return int(np.flatnonzero(self.codes == code)[0])


def build_baskets(rows: pd.DataFrame) -> Baskets:
    """One basket per invoice, one column per product (stock code)."""
    invoice = rows["invoice"].astype("category")
    product = rows["stock_code"].astype("category")
    ones = np.ones(len(rows), dtype=np.int8)
    matrix = sparse.csr_matrix(
        (ones, (invoice.cat.codes, product.cat.codes)),
        shape=(len(invoice.cat.categories), len(product.cat.categories)),
    )
    matrix = (matrix > 0).astype(np.int32).tocsc()  # a product twice in an order counts once
    names = rows.groupby("stock_code", observed=True)["description"].first()
    return Baskets(matrix, np.asarray(product.cat.categories), names)


def _count(baskets: Baskets, columns: tuple[int, ...]) -> int:
    """Orders that hold every product in `columns`."""
    hits = baskets.matrix[:, list(columns)].sum(axis=1)
    return int((np.asarray(hits).ravel() == len(columns)).sum())


def apriori(
    baskets: Baskets, min_support: float = MIN_SUPPORT, max_len: int = 3, min_count: int = MIN_COUNT
) -> pd.DataFrame:
    """Frequent itemsets (as tuples of column numbers) with their support and order count."""
    floor = max(min_support * baskets.n, min_count)
    counts = np.asarray(baskets.matrix.sum(axis=0)).ravel()
    level = {(int(i),): int(counts[i]) for i in np.flatnonzero(counts >= floor)}
    found = dict(level)

    if max_len >= 2 and level:
        # Size 2: count every pair of frequent products at once with a matrix product.
        keep = np.array(sorted(i for (i,) in level))
        sub = baskets.matrix[:, keep]
        pair_counts = (sub.T @ sub).toarray()
        rows, cols = np.nonzero(np.triu(pair_counts, k=1) >= floor)
        level = {
            (int(keep[a]), int(keep[b])): int(pair_counts[a, b])
            for a, b in zip(rows, cols, strict=True)
        }
        found |= level

    for size in range(3, max_len + 1):
        # Join two frequent sets that share all but their last item, then prune any candidate
        # with a subset that is not frequent (the Apriori property).
        frequent = sorted(level)
        candidates = {
            a + (b[-1],) for a, b in combinations(frequent, 2) if a[:-1] == b[:-1] and a[-1] < b[-1]
        }
        candidates = {
            c for c in candidates if all(sub in level for sub in combinations(c, size - 1))
        }
        level = {c: n for c in sorted(candidates) if (n := _count(baskets, c)) >= floor}
        if not level:
            break
        found |= level

    return pd.DataFrame(
        {
            "items": list(found),
            "count": list(found.values()),
            "support": [n / baskets.n for n in found.values()],
        }
    )


def association_rules(
    itemsets: pd.DataFrame, baskets: Baskets, min_confidence: float = MIN_CONFIDENCE
) -> pd.DataFrame:
    """Rules "antecedent -> one product" from itemsets of 2 or more, with confidence and lift."""
    support = dict(zip(itemsets["items"], itemsets["support"], strict=True))
    rules = []
    for items, count, both in itemsets[itemsets["items"].map(len) >= 2].itertuples(index=False):
        for consequent in items:
            antecedent = tuple(i for i in items if i != consequent)
            confidence = both / support[antecedent]
            if confidence >= min_confidence:
                rules.append(
                    {
                        "antecedent": antecedent,
                        "consequent": consequent,
                        "count": count,
                        "support": both,
                        "confidence": confidence,
                        "lift": confidence / support[(consequent,)],
                    }
                )
    columns = ["antecedent", "consequent", "count", "support", "confidence", "lift"]
    return pd.DataFrame(rules, columns=columns)


def rules_for_product(baskets: Baskets, code: str, min_count: int = MIN_COUNT) -> pd.DataFrame:
    """Rules "this product -> another product" for one product, whatever its support.

    The same measures as association_rules, with the antecedent fixed, so a product that is in
    too few orders for the shop-wide Apriori run still gets its own pairs."""
    column = baskets.column(code)
    with_it = baskets.matrix[:, column]
    n_with = int(with_it.sum())
    together = np.asarray((with_it.T @ baskets.matrix).todense()).ravel()
    together[column] = 0
    support = baskets.support
    keep = np.flatnonzero(together >= min_count)
    confidence = together[keep] / n_with
    return pd.DataFrame(
        {
            "consequent": keep,
            "count": together[keep],
            "support": together[keep] / baskets.n,
            "confidence": confidence,
            "lift": confidence / support[keep],
        }
    ).sort_values(["confidence", "lift"], ascending=False, ignore_index=True)
