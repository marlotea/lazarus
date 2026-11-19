"""Binning and window: the pool's defaults, which every dataset resolves with (a `binning`
operation will override them per dataset). Spikes of good units (IBL label 1) only."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

AlignEvent = Literal["stimOn_times", "firstMovement_times", "feedback_times"]


class Window(BaseModel):
    """Seconds around one trial event."""

    model_config = ConfigDict(extra="forbid")

    align_event: AlignEvent = Field(
        "stimOn_times",
        title="Align event",
        description="Trial event the window is centred on.",
    )
    pre_s: float = Field(
        0.5, ge=0, le=10, title="Window before (s)", description="Seconds before the event."
    )
    post_s: float = Field(
        1.0, ge=0, le=10, title="Window after (s)", description="Seconds after the event."
    )


class Binning(Window):
    """A window plus the width of one time bin."""

    bin_size_ms: int = Field(
        20, ge=1, le=1000, title="Bin size (ms)", description="Width of one time bin."
    )

    @property
    def window(self) -> Window:
        return Window(align_event=self.align_event, pre_s=self.pre_s, post_s=self.post_s)

    @model_validator(mode="after")
    def _window_holds_a_bin(self) -> Binning:
        if (self.pre_s + self.post_s) * 1000 < self.bin_size_ms:
            raise PydanticCustomError(
                "window_too_short",
                "The window must be at least one bin long",
                {"field": "post_s"},
            )
        return self
