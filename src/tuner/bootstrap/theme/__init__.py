from tuner.bootstrap.theme import tokyo_day, tokyo_night  # noqa: F401
from tuner.bootstrap.theme.console import ThemedConsole
from tuner.bootstrap.theme.detect import detect_terminal_theme
from tuner.bootstrap.theme.registry import get_theme
from tuner.core.settings import settings

# Map detected theme mode to theme name
_THEME_MAP = {
    "dark": "tokyo-night",
    "light": "tokyo-day",
}

# Use user setting if set, otherwise auto-detect
if settings.cli.theme is not None:
    _theme_name = settings.cli.theme
else:
    _detected_mode = detect_terminal_theme()
    _theme_name = _THEME_MAP.get(_detected_mode, "tokyo-night")

theme = get_theme(_theme_name)
console = ThemedConsole(theme)
