"""
Greedy knapsack with complementary group bonuses.

Implements the candidate-selection heuristic from the project report:
at each step, solo items and unfinished groups compete under the same
marginal value / additional size ratio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, List, Optional, Sequence, Set, Tuple
import random
import unittest


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """A single knapsack item."""

    size: float
    value: float
    name: str = ""

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError(f"item size must be non-negative, got {self.size}")
        if self.value < 0:
            raise ValueError(f"item value must be non-negative, got {self.value}")


@dataclass(frozen=True)
class Group:
    """A complementary group that awards a bonus when fully selected."""

    members: Tuple[int, ...]
    bonus: float
    name: str = ""

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("group must contain at least one member index")
        if len(set(self.members)) != len(self.members):
            raise ValueError(f"group members must be unique, got {self.members}")
        if self.bonus < 0:
            raise ValueError(f"group bonus must be non-negative, got {self.bonus}")


@dataclass
class SelectionStep:
    """Record of one greedy selection (for visualization / debugging)."""

    candidate_type: str  # "solo" or "group"
    items_added: Tuple[int, ...]
    ratio: float
    group_index: Optional[int] = None


@dataclass
class GreedyResult:
    """Output of the greedy complementary-group knapsack algorithm."""

    selected: Set[int]
    objective: float
    total_size: float
    steps: List[SelectionStep] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Validation and objective
# ---------------------------------------------------------------------------


def validate_instance(
    items: Sequence[Item],
    capacity: float,
    groups: Sequence[Group],
) -> None:
    """Raise ValueError if the instance is malformed."""
    if capacity < 0:
        raise ValueError(f"capacity must be non-negative, got {capacity}")
    n = len(items)
    for g_idx, group in enumerate(groups):
        for i in group.members:
            if i < 0 or i >= n:
                raise ValueError(
                    f"group {g_idx} references invalid item index {i} "
                    f"(n={n})"
                )


def objective_value(
    selected: Iterable[int],
    items: Sequence[Item],
    groups: Sequence[Group],
) -> float:
    """
    Compute f(A) = sum of item values in A plus bonuses for completed groups.
    """
    chosen = set(selected)
    total = sum(items[i].value for i in chosen)
    for group in groups:
        if all(m in chosen for m in group.members):
            total += group.bonus
    return total


def total_size(selected: Iterable[int], items: Sequence[Item]) -> float:
    """Sum of sizes of selected items."""
    return sum(items[i].size for i in selected)


def is_feasible(
    selected: Iterable[int],
    items: Sequence[Item],
    capacity: float,
) -> bool:
    """True iff selected items fit in the knapsack and indices are unique."""
    chosen = list(selected)
    if len(chosen) != len(set(chosen)):
        return False
    n = len(items)
    if any(i < 0 or i >= n for i in chosen):
        return False
    return total_size(chosen, items) <= capacity + 1e-12


# ---------------------------------------------------------------------------
# Greedy algorithm (report pseudocode)
# ---------------------------------------------------------------------------


def greedy_complementary_knapsack(
    items: Sequence[Item],
    capacity: float,
    groups: Sequence[Group] = (),
    *,
    track_steps: bool = True,
) -> GreedyResult:
    """
    Greedy approximation for knapsack with complementary groups.

    Solo candidates {i} and group remainders G \\ A are scored with the same
    ratio (f(A ∪ C) - f(A)) / size(C). The feasible candidate with the highest
    ratio is accepted each iteration.

    Theoretical complexity (report):
        O(n^2 |G| (n + |G|))
    """
    validate_instance(items, capacity, groups)

    n = len(items)
    selected: Set[int] = set()
    remaining = float(capacity)
    steps: List[SelectionStep] = []

    while True:
        best_items: Optional[Tuple[int, ...]] = None
        best_ratio = float("-inf")
        best_type = ""
        best_group: Optional[int] = None

        # Solo candidates
        for i in range(n):
            if i in selected:
                continue
            size_c = items[i].size
            if size_c > remaining + 1e-12:
                continue
            if size_c == 0:
                # Zero-size items: accept if they add positive marginal value.
                # Ratio is undefined for size 0; treat positive-value free items
                # as infinitely good, otherwise skip.
                cand = {i}
                delta = objective_value(selected | cand, items, groups) - objective_value(
                    selected, items, groups
                )
                if delta <= 0:
                    continue
                ratio = float("inf")
            else:
                cand = {i}
                delta = objective_value(selected | cand, items, groups) - objective_value(
                    selected, items, groups
                )
                ratio = delta / size_c

            if ratio > best_ratio:
                best_ratio = ratio
                best_items = (i,)
                best_type = "solo"
                best_group = None

        # Group candidates (remaining unselected members of each group)
        for g_idx, group in enumerate(groups):
            cand_list = tuple(i for i in group.members if i not in selected)
            if not cand_list:
                continue
            size_c = sum(items[i].size for i in cand_list)
            if size_c > remaining + 1e-12:
                continue
            cand_set = set(cand_list)
            delta = objective_value(selected | cand_set, items, groups) - objective_value(
                selected, items, groups
            )
            if size_c == 0:
                if delta <= 0:
                    continue
                ratio = float("inf")
            else:
                ratio = delta / size_c

            if ratio > best_ratio:
                best_ratio = ratio
                best_items = cand_list
                best_type = "group"
                best_group = g_idx

        if best_items is None:
            break

        selected.update(best_items)
        remaining -= sum(items[i].size for i in best_items)
        if track_steps:
            steps.append(
                SelectionStep(
                    candidate_type=best_type,
                    items_added=best_items,
                    ratio=best_ratio,
                    group_index=best_group,
                )
            )

    return GreedyResult(
        selected=selected,
        objective=objective_value(selected, items, groups),
        total_size=total_size(selected, items),
        steps=steps,
    )


# ---------------------------------------------------------------------------
# Exact solver (tiny instances only)
# ---------------------------------------------------------------------------


def brute_force_optimal(
    items: Sequence[Item],
    capacity: float,
    groups: Sequence[Group] = (),
) -> Tuple[Set[int], float]:
    """
    Enumerate all feasible subsets. Suitable only for tiny n (n <= ~16).
    Returns (best_selected_set, best_objective).
    """
    validate_instance(items, capacity, groups)
    n = len(items)
    if n > 20:
        raise ValueError(f"brute-force refused for n={n}; use n <= 20")

    best_sel: Set[int] = set()
    best_obj = 0.0

    for bits in product([0, 1], repeat=n):
        chosen = {i for i, b in enumerate(bits) if b}
        if total_size(chosen, items) > capacity + 1e-12:
            continue
        obj = objective_value(chosen, items, groups)
        if obj > best_obj:
            best_obj = obj
            best_sel = chosen

    return best_sel, best_obj


# ---------------------------------------------------------------------------
# Instance generation
# ---------------------------------------------------------------------------


def generate_instance(
    n: int,
    g: int,
    capacity: Optional[float] = None,
    *,
    seed: int = 0,
    max_group_size: int = 4,
    size_range: Tuple[float, float] = (1.0, 10.0),
    value_range: Tuple[float, float] = (1.0, 20.0),
    bonus_range: Tuple[float, float] = (5.0, 40.0),
) -> Tuple[List[Item], float, List[Group]]:
    """
    Random complementary-group knapsack instance with a fixed seed.

    Groups may overlap. Capacity defaults to roughly half the total size so
    packing decisions are nontrivial.
    """
    if n < 0 or g < 0:
        raise ValueError("n and g must be non-negative")
    if g > 0 and n == 0:
        raise ValueError("cannot create groups with n=0")

    rng = random.Random(seed)
    items = [
        Item(
            size=rng.uniform(*size_range),
            value=rng.uniform(*value_range),
            name=f"item_{i}",
        )
        for i in range(n)
    ]

    groups: List[Group] = []
    for j in range(g):
        k = rng.randint(1, min(max_group_size, n))
        members = tuple(sorted(rng.sample(range(n), k)))
        groups.append(
            Group(
                members=members,
                bonus=rng.uniform(*bonus_range),
                name=f"group_{j}",
            )
        )

    if capacity is None:
        total = sum(it.size for it in items)
        capacity = 0.5 * total if total > 0 else 0.0

    return items, float(capacity), groups


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestComplementaryKnapsack(unittest.TestCase):
    def test_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            Item(size=-1, value=1)
        with self.assertRaises(ValueError):
            Group(members=(), bonus=1)
        with self.assertRaises(ValueError):
            validate_instance([Item(1, 1)], 5, [Group(members=(3,), bonus=1)])

    def test_feasibility_and_non_overlap(self) -> None:
        items = [Item(3, 5), Item(4, 6), Item(2, 4)]
        capacity = 7.0
        groups = [Group(members=(0, 2), bonus=3)]
        result = greedy_complementary_knapsack(items, capacity, groups)
        self.assertTrue(is_feasible(result.selected, items, capacity))
        self.assertEqual(len(result.selected), len(set(result.selected)))
        self.assertLessEqual(result.total_size, capacity + 1e-12)

    def test_group_bonus_only_when_complete(self) -> None:
        items = [Item(1, 1), Item(1, 1), Item(1, 1)]
        groups = [Group(members=(0, 1), bonus=10)]
        self.assertEqual(objective_value({0}, items, groups), 1)
        self.assertEqual(objective_value({0, 1}, items, groups), 12)
        self.assertEqual(objective_value({0, 1, 2}, items, groups), 13)

    def test_objective_matches_manual(self) -> None:
        items = [Item(2, 5, "a"), Item(3, 6, "b"), Item(4, 7, "c")]
        groups = [Group(members=(0, 1), bonus=8), Group(members=(1, 2), bonus=1)]
        selected = {0, 1, 2}
        # values 5+6+7=18, both groups complete -> +8+1=9, total 27
        self.assertEqual(objective_value(selected, items, groups), 27)

    def test_solo_vs_group_same_ratio(self) -> None:
        # Group remainder should beat a weak solo item when bonus is large.
        items = [
            Item(5, 1, "racket"),
            Item(5, 1, "balls"),
            Item(5, 6, "book"),
        ]
        capacity = 10.0
        groups = [Group(members=(0, 1), bonus=20, name="tennis")]
        result = greedy_complementary_knapsack(items, capacity, groups)
        self.assertEqual(result.selected, {0, 1})
        self.assertEqual(result.objective, 22)
        self.assertTrue(any(s.candidate_type == "group" for s in result.steps))

    def test_approximation_vs_bruteforce(self) -> None:
        ratios = []
        for seed in range(12):
            items, capacity, groups = generate_instance(
                n=8, g=3, seed=seed, size_range=(1, 5), value_range=(1, 10)
            )
            greedy = greedy_complementary_knapsack(items, capacity, groups)
            _, opt = brute_force_optimal(items, capacity, groups)
            self.assertTrue(is_feasible(greedy.selected, items, capacity))
            self.assertAlmostEqual(
                greedy.objective,
                objective_value(greedy.selected, items, groups),
            )
            if opt > 0:
                ratios.append(greedy.objective / opt)
                self.assertLessEqual(greedy.objective, opt + 1e-9)
                self.assertGreaterEqual(greedy.objective / opt, 0.0)
        self.assertTrue(ratios)
        # Heuristic should usually be nontrivial; average ratio > 0.5 on these seeds.
        self.assertGreater(sum(ratios) / len(ratios), 0.5)

    def test_empty_and_edge_cases(self) -> None:
        result = greedy_complementary_knapsack([], 10.0, [])
        self.assertEqual(result.selected, set())
        self.assertEqual(result.objective, 0.0)

        items = [Item(10, 5), Item(1, 1)]
        result = greedy_complementary_knapsack(items, 0.0, [])
        self.assertEqual(result.selected, set())


def run_tests() -> unittest.TestResult:
    """Run the module test suite and return the result object."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestComplementaryKnapsack)
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


if __name__ == "__main__":
    raise SystemExit(0 if run_tests().wasSuccessful() else 1)
