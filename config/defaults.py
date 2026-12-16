"""Project-wide typed constants that are not user-configurable settings."""

from __future__ import annotations

# Perception
UI_VALUE_MAX_CHARS = 160
UI_TREE_SKIP_ROLES = frozenset(
    {"Pane", "Group", "Custom", "ScrollBar", "Thumb", "TitleBar", "Image"}
)
BROWSER_MAX_ELEMENTS = 200
BROWSER_TEXT_MAX_CHARS = 20_000
BROWSER_SETTLE_MS = 350
TOKENS_PER_IMAGE = 800
TOKENS_PER_MESSAGE_OVERHEAD = 4

# Tool/agent behaviour
DEFAULT_BATCH_ACTIONS = 4
OBSERVATION_EPOCH_KEEP = 3

# Model routing: task types with a per-task FreeLLMAPI model suffix.
FREELLMAPI_TASK_SUFFIX = {
    "chat": "auto:fast",
    "planning": "auto:smart",
    "action_selection": "auto:smart",
    "ui_reasoning": "auto:smart",
    "vision": "auto",
    "recovery": "auto:smart",
    "verification": "auto:reliable",
    "summarization": "auto:reliable",
}

# Session defaults
DEFAULT_SESSION_TITLE = "New conversation"
MAX_SESSIONS_LISTED = 50

# Chrome profile candidates, used only for diagnostics/README parity.
CHROME_EXTENSION_ID = "mmlmfjhmonkocbjadbfplnigmagldckm"
