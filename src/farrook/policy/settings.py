"""Validated settings of an agent, and presets."""

import tomllib
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from farrook.engine.maia import MAX_ELO, MIN_ELO
from farrook.paths import config_path
from farrook.policy.style import StyleModel


class AgentSettings(BaseModel):
    """What kind of player the agent imitates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    elo: int = Field(1500, ge=MIN_ELO, le=MAX_ELO, description="Lichess blitz rating to imitate")
    accuracy: Annotated[float, Field(ge=0, le=100)] | Literal["auto"] = Field(
        "auto", description="target Lichess accuracy, or auto for what is natural at this rating"
    )
    style: float = Field(0.0, ge=-1, le=1, description="-1 positional, +1 attacking")
    style_strength: float = Field(0.0, ge=0, le=1)
    # Only 1.2% of human moves lose more than 50, and this limit does not reduce agreement with
    # humans; see docs/evaluation.md.
    max_loss: float = Field(
        50.0, gt=0, le=100, description="largest win-percentage loss allowed per move"
    )
    temperature: float = Field(1.0, gt=0, le=5)
    engine: Literal["maia", "stockfish"] = "maia"


def load_preset(name: str, **overrides: Any) -> AgentSettings:
    """Load a preset from ``configs/presets.toml`` and apply overrides."""
    presets = preset_table()
    if name not in presets:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(presets)}.")
    return AgentSettings(**{**presets[name], **overrides})


def preset_table() -> dict[str, dict[str, Any]]:
    """Return the raw presets."""
    with config_path("presets.toml").open("rb") as file:
        return tomllib.load(file)


def load_style_model() -> StyleModel:
    """Load feature weights and scales."""
    with config_path("style.toml").open("rb") as file:
        return StyleModel(**tomllib.load(file))
