"""Strict, validated application configuration.

All secrets come from environment variables (optionally via a local .env file).
Nothing is ever hardcoded or substituted with a placeholder.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


class ChromeMode(StrEnum):
    EXTENSION = "extension"
    CDP = "cdp"
    LAUNCH = "launch"


class SafetyMode(StrEnum):
    ALWAYS = "always"
    RISKY_ONLY = "risky_only"
    DESTRUCTIVE_ONLY = "destructive_only"
    NEVER = "never"


class VisionMode(StrEnum):
    OFF = "off"
    ON_DEMAND = "on_demand"
    EVERY_STEP = "every_step"


def _blank_to_none(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        return None
    return value


class Settings(BaseSettings):
    """Every runtime knob in one place. Field names map to UPPER_SNAKE env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
        case_sensitive=False,
    )

    # --- FreeLLMAPI -------------------------------------------------------
    freellmapi_base_url: str = Field(min_length=1)
    freellmapi_api_key: SecretStr = Field(min_length=1)
    freellmapi_model: str = "auto"
    freellmapi_timeout_s: float = 60.0
    # Local gateway should start streaming quickly; a stuck request fails over
    # to Gemini instead of blocking the turn for a full minute.
    freellmapi_first_event_timeout_s: float = Field(default=25.0, gt=0)

    # --- Gemini -----------------------------------------------------------
    gemini_api_key: SecretStr = Field(min_length=1)
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_model: str = "gemini-3.5-flash-lite"

    # --- Chrome -----------------------------------------------------------
    chrome_connection_mode: ChromeMode = ChromeMode.EXTENSION
    chrome_profile_dir: str = "Default"
    chrome_executable_path: Path | None = None
    chrome_user_data_dir: Path | None = None
    chrome_cdp_url: str = "http://127.0.0.1:9222"
    chrome_automation_profile_dir: Path = Path("./data/chrome-profile")
    playwright_extension_token: SecretStr | None = None
    chrome_connect_timeout_s: float = 120.0
    chrome_window_timeout_s: float = Field(default=6.0, gt=0)
    app_window_timeout_s: float = Field(default=6.0, gt=0)

    # --- Desktop input pacing --------------------------------------------
    desktop_type_interval_s: float = Field(default=0.05, ge=0.0, le=0.5)
    desktop_key_delay_s: float = Field(default=0.08, ge=0.0, le=0.5)
    desktop_mouse_move_s: float = Field(default=0.3, ge=0.0, le=2.0)
    desktop_action_settle_s: float = Field(default=0.25, ge=0.0, le=2.0)

    # --- Agent budgets ----------------------------------------------------
    agent_max_iterations: int = Field(default=40, ge=1, le=500)
    agent_max_actions: int = Field(default=200, ge=1, le=5000)
    agent_max_batch_actions: int = Field(default=4, ge=1, le=20)
    agent_max_recovery_attempts: int = Field(default=3, ge=0, le=20)
    agent_max_task_seconds: float = Field(default=900.0, gt=0)
    model_request_timeout_s: float = Field(default=60.0, gt=0)
    model_stream_idle_timeout_s: float = Field(default=30.0, gt=0)
    model_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    tool_timeout_s: float = Field(default=20.0, gt=0)
    routing_policy: str | None = None

    # --- Perception -------------------------------------------------------
    vision_mode: VisionMode = VisionMode.ON_DEMAND
    screenshot_max_edge: int = Field(default=1280, ge=320, le=4096)
    screenshot_jpeg_quality: int = Field(default=70, ge=20, le=95)
    ui_tree_max_nodes: int = Field(default=400, ge=20, le=4000)
    ui_tree_max_depth: int = Field(default=12, ge=1, le=40)
    ui_name_max_chars: int = Field(default=80, ge=16, le=400)
    ocr_enabled: bool = False
    browser_allow_js_eval: bool = False

    # --- Memory -----------------------------------------------------------
    db_path: Path = Path("./data/agent.db")
    context_budget_tokens: int = Field(default=20_000, ge=2_000)
    context_keep_recent_messages: int = Field(default=12, ge=2, le=200)
    screenshot_retention_hours: float = Field(default=24.0, ge=0)

    # --- Logging / safety -------------------------------------------------
    log_level: str = "INFO"
    log_dir: Path = Path("./logs")
    safety_mode: SafetyMode = SafetyMode.RISKY_ONLY
    dry_run: bool = False
    emergency_hotkey: str = "ctrl+alt+shift+q"

    # --- Validators -------------------------------------------------------
    @field_validator(
        "chrome_executable_path",
        "chrome_user_data_dir",
        "playwright_extension_token",
        "routing_policy",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        return _blank_to_none(value)

    @field_validator("freellmapi_base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("FREELLMAPI_BASE_URL must start with http:// or https://")
        return value

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("LOG_LEVEL must be DEBUG/INFO/WARNING/ERROR/CRITICAL")
        return level

    # --- Derived paths ----------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return self.db_path.parent

    @property
    def screenshot_dir(self) -> Path:
        return self.data_dir / "screenshots"

    @property
    def extension_token(self) -> str | None:
        token = self.playwright_extension_token
        return token.get_secret_value() if token else None

    def secret_values(self) -> list[str]:
        """Concrete secret strings, used by the log redaction filter."""
        values: list[str] = [
            self.freellmapi_api_key.get_secret_value(),
            self.gemini_api_key.get_secret_value(),
        ]
        token = self.extension_token
        if token:
            values.append(token)
        return [v for v in values if v]

    def public_view(self) -> dict[str, object]:
        """Safe-to-print configuration (no secret material)."""
        return {
            "freellmapi_base_url": self.freellmapi_base_url,
            "freellmapi_model": self.freellmapi_model,
            "freellmapi_api_key": "set" if self.freellmapi_api_key else "missing",
            "gemini_model": self.gemini_model,
            "gemini_fallback_model": self.gemini_fallback_model,
            "gemini_api_key": "set" if self.gemini_api_key else "missing",
            "chrome_connection_mode": self.chrome_connection_mode.value,
            "chrome_profile_dir": self.chrome_profile_dir,
            "chrome_extension_token": "set" if self.extension_token else "not set",
            "db_path": str(self.db_path),
            "safety_mode": self.safety_mode.value,
            "dry_run": self.dry_run,
            "vision_mode": self.vision_mode.value,
        }

    def prepare_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


# Human-readable purpose of every variable that has no safe default.
REQUIRED_ENV_HELP: dict[str, str] = {
    "FREELLMAPI_BASE_URL": (
        "Universal OpenAI-compatible endpoint of your FreeLLMAPI router, "
        "for example http://localhost:3001/v1"
    ),
    "FREELLMAPI_API_KEY": (
        "Unified FreeLLMAPI key (starts with 'freellmapi-'), copied from the "
        "router dashboard Keys page"
    ),
    "GEMINI_API_KEY": "Google AI Studio API key (https://aistudio.google.com/apikey)",
}


def _format_validation_error(exc: ValidationError, env_file: str | Path | None) -> str:
    lines: list[str] = ["Configuration is invalid.", ""]
    missing: list[str] = []
    other: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        name = loc.upper() if loc else "UNKNOWN"
        if err.get("type") == "missing":
            missing.append(name)
        else:
            other.append(f"  {name}: {err.get('msg', 'invalid value')}")
    if missing:
        lines.append("Missing required environment variables:")
        for name in missing:
            help_text = REQUIRED_ENV_HELP.get(name, "required")
            lines.append(f"  - {name}: {help_text}")
        lines.append("")
    if other:
        lines.append("Invalid values:")
        lines.extend(other)
        lines.append("")
    lines.append("How to fix:")
    if env_file and Path(env_file).exists():
        lines.append(f"  1. Edit '{env_file}' and set the variables listed above.")
    else:
        lines.append("  1. Copy '.env.example' to '.env':   copy .env.example .env")
        lines.append("  2. Fill in the variables listed above.")
    lines.append("  3. Never commit '.env' — it contains secrets.")
    return "\n".join(lines)


def load_settings(env_file: str | Path | None = ".env") -> Settings:
    """Load and validate settings, raising ConfigError with an actionable message."""
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, env_file)) from exc
