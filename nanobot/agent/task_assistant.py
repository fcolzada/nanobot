"""Task Assistant extension for nanobot.

Registers the task tool, inactivity tool, and cron jobs defined in
workspace/task_assistant.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.tasks import register_task_tool
from nanobot.agent.tools.inactivity import register_inactivity_tool
from nanobot.config.schema import Config
from nanobot.cron.service import CronService
from nanobot.cron.types import CronSchedule
from nanobot.session.manager import SessionManager


CONFIG_FILE = "task_assistant.json"

DEFAULT_TIMEZONE = "UTC"
DEFAULT_SESSION_KEY = "cli:direct"
DEFAULT_THRESHOLD_MINUTES = 30

DEFAULT_MORNING_BRIEFING_PROMPT = """Review my TASKS.md and give me a morning briefing:

1. What's due today or overdue?
2. What are my high-priority active tasks?
3. What should I focus on first?
4. Any tasks that should be moved to backlog or broken down?
5. Any tasks I can mark complete?

Be concise and actionable. Use the task tool to read and update tasks as needed."""


DEFAULT_EVENING_REVIEW_PROMPT = """Review my TASKS.md and give me an evening summary:

1. What did I complete today?
2. What's still in progress?
3. What should be prioritized for tomorrow?
4. Any new tasks to add?

Be concise. Update task statuses/priorities as appropriate."""


DEFAULT_HOURLY_CHECKIN_PROMPT = """Check if I've been inactive using the inactivity tool with the configured threshold.

If I have been inactive (is_inactive: true):
- Give me a gentle check-in about my current task progress
- Ask what I'm working on or if I need help
- Suggest breaking down large tasks if I seem stuck
- Be brief and supportive

If I have NOT been inactive (is_inactive: false):
- Return exactly: __NOOP__
- Do not add any other text"""


@dataclass
class TaskAssistantTask:
    """A single scheduled task defined in task_assistant.json."""

    name: str
    prompt: str
    schedule: str  # cron expression, e.g. "0 9 * * *"
    enabled: bool = True
    checkin_inactivity_task: bool = False
    threshold_minutes: int | None = None  # per-task override for checkin tasks


@dataclass
class TaskAssistantConfig:
    """Parsed task_assistant.json configuration."""

    timezone: str = DEFAULT_TIMEZONE
    session_key: str = DEFAULT_SESSION_KEY
    threshold_minutes: int = DEFAULT_THRESHOLD_MINUTES
    tasks: list[TaskAssistantTask] = field(default_factory=list)


def _load_config(workspace: Path) -> dict[str, Any]:
    """Load task assistant config from workspace/task_assistant.json."""
    config_path = workspace / CONFIG_FILE
    if not config_path.exists():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _parse_config(raw: dict[str, Any]) -> TaskAssistantConfig:
    """Parse raw config dict into TaskAssistantConfig."""
    config = TaskAssistantConfig(
        timezone=raw.get("timezone", DEFAULT_TIMEZONE) or DEFAULT_TIMEZONE,
        session_key=raw.get("session_key", DEFAULT_SESSION_KEY) or DEFAULT_SESSION_KEY,
        threshold_minutes=raw.get("threshold_minutes", DEFAULT_THRESHOLD_MINUTES)
        or DEFAULT_THRESHOLD_MINUTES,
    )

    raw_tasks = raw.get("tasks", [])
    if not isinstance(raw_tasks, list):
        logger.warning("task_assistant.json: 'tasks' must be a list, ignoring")
        raw_tasks = []

    seen_names: set[str] = set()
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, dict):
            logger.warning("task_assistant.json: task at index {} is not an object, skipping", idx)
            continue
        name = item.get("name")
        prompt = item.get("prompt")
        schedule = item.get("schedule")
        if not name or not prompt or not schedule:
            logger.warning(
                "task_assistant.json: task at index {} missing name/prompt/schedule, skipping",
                idx,
            )
            continue
        if name in seen_names:
            logger.warning("task_assistant.json: duplicate task name '{}', skipping", name)
            continue
        seen_names.add(name)

        task_threshold = item.get("threshold_minutes")
        if task_threshold is not None:
            try:
                task_threshold = int(task_threshold)
            except (TypeError, ValueError):
                logger.warning(
                    "task_assistant.json: task '{}' has invalid threshold_minutes, ignoring",
                    name,
                )
                task_threshold = None

        config.tasks.append(
            TaskAssistantTask(
                name=name,
                prompt=prompt,
                schedule=schedule,
                enabled=bool(item.get("enabled", True)),
                checkin_inactivity_task=bool(item.get("checkin_inactivity_task", False)),
                threshold_minutes=task_threshold,
            )
        )

    # When no tasks are configured, provide the three built-in defaults so the
    # feature works out of the box without a config file.
    if not config.tasks:
        config.tasks = [
            TaskAssistantTask(
                name="morning-task-briefing",
                prompt=DEFAULT_MORNING_BRIEFING_PROMPT,
                schedule="0 9 * * *",
            ),
            TaskAssistantTask(
                name="evening-task-review",
                prompt=DEFAULT_EVENING_REVIEW_PROMPT,
                schedule="0 18 * * *",
            ),
            TaskAssistantTask(
                name="hourly-inactivity-checkin",
                prompt=DEFAULT_HOURLY_CHECKIN_PROMPT,
                schedule="0 * * * 1-5",
                checkin_inactivity_task=True,
            ),
        ]

    return config


def _upsert_cron_job(
    cron: CronService,
    name: str,
    schedule: CronSchedule,
    message: str,
    session_key: str,
    origin_channel: str,
    origin_chat_id: str,
) -> None:
    """Create or update cron job to match desired configuration."""
    for job in cron.list_jobs(include_disabled=True):
        if job.name == name:
            # Check if config changed
            schedule_changed = (job.schedule.kind != schedule.kind
                                or job.schedule.expr != schedule.expr
                                or job.schedule.tz != schedule.tz
                                or job.schedule.at_ms != schedule.at_ms
                                or job.schedule.every_ms != schedule.every_ms)
            message_changed = job.payload.message != message
            session_changed = (job.payload.session_key != session_key
                               or job.payload.origin_channel != origin_channel
                               or job.payload.origin_chat_id != origin_chat_id)

            if schedule_changed or message_changed or session_changed:
                logger.info("Cron job '{}' config changed, updating", name)
                # If session/origin changed, must recreate (update_job doesn't support those)
                if session_changed:
                    cron.remove_job(job.id)
                    cron.add_job(
                        name=name,
                        schedule=schedule,
                        message=message,
                        session_key=session_key,
                        origin_channel=origin_channel,
                        origin_chat_id=origin_chat_id,
                    )
                else:
                    cron.update_job(
                        job.id,
                        schedule=schedule,
                        message=message,
                    )
            else:
                logger.debug("Cron job '{}' up to date", name)
            return

    # Not found - create new
    logger.info("Cron job '{}' created", name)
    cron.add_job(
        name=name,
        schedule=schedule,
        message=message,
        session_key=session_key,
        origin_channel=origin_channel,
        origin_chat_id=origin_chat_id,
    )


def setup_task_assistant(
    tools: ToolRegistry,
    cron: CronService,
    workspace: Path,
    session_manager: SessionManager,
    session_key: str = DEFAULT_SESSION_KEY,
    *,
    timezone: str = DEFAULT_TIMEZONE,
    threshold_minutes: int = DEFAULT_THRESHOLD_MINUTES,
) -> None:
    """Register task tool, inactivity tool, and cron jobs from task_assistant.json.

    All scheduling is driven by workspace/task_assistant.json. The function-level
    timezone/threshold_minutes parameters are fallbacks only when the config file
    does not specify them.

    Args:
        tools: ToolRegistry to register the task tool
        cron: CronService to register scheduled jobs
        workspace: Workspace root path
        session_manager: SessionManager for inactivity tool
        session_key: Session key to bind cron jobs to (default: "cli:direct")
        timezone: Fallback timezone for cron expressions
        threshold_minutes: Fallback inactivity threshold in minutes (default: 30)

    Config format (workspace/task_assistant.json):
    {
        "timezone": "Europe/Rome",
        "session_key": "telegram:27748529",
        "threshold_minutes": 30,
        "tasks": [
            {
                "name": "morning-task-briefing",
                "prompt": "Review my TASKS.md ...",
                "schedule": "0 9 * * *",
                "enabled": true
            },
            {
                "name": "hourly-inactivity-checkin",
                "prompt": "Check inactivity ...",
                "schedule": "0 * * * 1-5",
                "checkin_inactivity_task": true,
                "threshold_minutes": 5,
                "enabled": true
            }
        ]
    }

    Tasks flagged checkin_inactivity_task=true are expected to call the inactivity
    tool and may supply a per-task threshold_minutes override.
    """
    # Load and parse config file; config overrides function-level defaults
    config = _parse_config(_load_config(workspace))

    effective_timezone = config.timezone or timezone
    effective_session_key = config.session_key or session_key
    effective_threshold = config.threshold_minutes or threshold_minutes

    memory_dir = workspace / "memory"

    # Register the task tool
    register_task_tool(tools, memory_dir)

    # Register the inactivity tool (root threshold is the default;
    # per-task checkin tasks may override via execute() threshold_minutes)
    register_inactivity_tool(
        tools, session_manager, threshold_minutes=effective_threshold
    )

    # Register cron jobs from config
    if ":" in effective_session_key:
        origin_channel, origin_chat_id = effective_session_key.split(":", 1)
    else:
        origin_channel, origin_chat_id = "cli", effective_session_key

    for task in config.tasks:
        if not task.enabled:
            continue
        _upsert_cron_job(
            cron,
            task.name,
            CronSchedule(kind="cron", expr=task.schedule, tz=effective_timezone),
            task.prompt,
            effective_session_key,
            origin_channel,
            origin_chat_id,
        )


def setup_task_assistant_from_config(
    tools: ToolRegistry,
    cron: CronService,
    session_manager: SessionManager,
    config: Config,
    session_key: str = DEFAULT_SESSION_KEY,
) -> None:
    """Setup from nanobot Config object (reads workspace/task_assistant.json if present)."""
    setup_task_assistant(
        tools=tools,
        cron=cron,
        workspace=config.workspace_path,
        session_manager=session_manager,
        session_key=session_key,
        timezone=config.agents.defaults.timezone or DEFAULT_TIMEZONE,
        threshold_minutes=DEFAULT_THRESHOLD_MINUTES,
    )