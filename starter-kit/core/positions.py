"""
Chess960 starting positions.

Every Chess960 position has a number from 0 to 959 (number 518 is the
normal chess starting position). A round of the competition uses a fixed
list of numbers chosen from a seed, so the same seed always gives the same
positions, which makes every round reproducible and checkable.
"""

import random

from . import variants


def board_class(variant="standard"):
    """chess.Board for normal rules, or the board class of a rule variant (see core/variants.py)."""
    return variants.find(variant)


def start_board(position_id, variant="standard"):
    """The starting board for Chess960 position `position_id` (0-959)."""
    if not 0 <= position_id <= 959:
        raise ValueError("Chess960 position numbers go from 0 to 959")
    return board_class(variant).from_chess960_pos(position_id)


def pick_positions(n, seed):
    """n distinct position numbers, always the same for the same seed."""
    return random.Random(seed).sample(range(960), n)
