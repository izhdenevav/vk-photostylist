import numpy as np

from vk_photostylist.infer.styles import Style
from vk_photostylist.styles.base import BaseStyle
from vk_photostylist.styles.contrast import Contrast
from vk_photostylist.styles.cool_tone import CoolTone
from vk_photostylist.styles.default import Default
from vk_photostylist.styles.film_grain import FilmGrain
from vk_photostylist.styles.monochrome import Monochrome
from vk_photostylist.styles.pixelate import Pixelate
from vk_photostylist.styles.sepia import Sepia
from vk_photostylist.styles.sharpen import Sharpen
from vk_photostylist.styles.soft_focus import SoftFocus
from vk_photostylist.styles.vignette import Vignette
from vk_photostylist.styles.warm_tone import WarmTone

STYLE_REGISTRY: dict[Style, type[BaseStyle]] = {
    Style.MONOCHROME: Monochrome,
    Style.SEPIA: Sepia,
    Style.CONTRAST: Contrast,
    Style.FILM_GRAIN: FilmGrain,
    Style.VIGNETTE: Vignette,
    Style.COOL_TONE: CoolTone,
    Style.WARM_TONE: WarmTone,
    Style.SHARPEN: Sharpen,
    Style.SOFT_FOCUS: SoftFocus,
    Style.PIXELATE: Pixelate,
    Style.DEFAULT: Default,
}


def apply_style(image: np.ndarray, style: Style | str, **kwargs) -> np.ndarray:
    try:
        style_key = Style(style)
    except ValueError as error:
        raise ValueError(f"Unknown style: {style!r}") from error

    style_class = STYLE_REGISTRY[style_key]

    return style_class()(image, **kwargs)
