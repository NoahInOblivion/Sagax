from typing import Literal

from pydantic import BaseModel, Field

Variant = Literal[
    "chess960",
    "standard",
    "threecheck",
    "kingofthehill",
    "atomic",
    "crazyhouse",
    "racingkings",
    "antichess",
    "horde",
]


class GameRequest(BaseModel):
    variant: Variant = "chess960"
    start_fen: str | None = None
    moves: list[str] = Field(default_factory=list, max_length=1000)
    position_id: int | None = Field(default=None, ge=0, le=959)


class MoveRequest(GameRequest):
    uci: str


class BotMoveRequest(GameRequest):
    time_limit: float = Field(default=0.25, ge=0, le=60)
