#!/usr/bin/env python3
"""
Kill Switch - Safety override controls for autonomous agents.

Provides emergency stop capability and safety checks for
autonomous pipeline execution.

Version: 3.2.0
"""

from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
import os
import logging
import stat
import subprocess


LEGACY_HALT_PATH = "/tmp/agent_halt"
VOLATILE_ROOTS = ("/tmp", "/run", "/dev/shm")
HALT_PATH_SETTING = "TFM_WATCHER_HALT_PATH"
RESTART_HOLD = ("Keep affected services stopped using the service controls until the lead "
                "has verified the halt state and released the restart hold. Restart affected processes after recovery.")
logger = logging.getLogger(__name__)
_last_lookup_issue = {}
_unconfirmed = {}


def configured_halt():
    return HALT_PATH_SETTING in os.environ


def default_halt_path() -> str:
    return os.environ.get(HALT_PATH_SETTING, LEGACY_HALT_PATH)


def _halt_paths(path):
    if not path or not os.path.isabs(path):
        raise ValueError(f"{HALT_PATH_SETTING} requires an absolute halt file path")
    if path != default_halt_path():
        return (path,)
    real_path = os.path.realpath(path)
    if real_path == LEGACY_HALT_PATH or any(
        os.path.commonpath((real_path, root)) == root for root in VOLATILE_ROOTS
    ):
        raise ValueError(f"{HALT_PATH_SETTING} must name a persistent file: {path}")
    return (path, LEGACY_HALT_PATH)


def _legacy_mode(path):
    return not configured_halt() or (
        path == LEGACY_HALT_PATH and path != default_halt_path()
    )


def _alert(message):
    logger.error("%s", message)
    try:
        subprocess.Popen(["/usr/local/bin/cluster_notify.sh", message],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        logger.warning("Could not send halt alert: %s", exc)


@dataclass(frozen=True)
class HaltStatus:
    path: str
    present: bool = False
    reason: str = ""
    error: str = ""

    @property
    def blocked(self):
        return self.present or bool(self.error)

    @property
    def message(self):
        detail = self.error or self.reason.strip() or (
            "Manual halt requested" if self.present else "No halt file present")
        return f"{self.path}: {detail}"


def _entry(path):
    # Verify the parent even after ENOENT, so a missing state folder never reads clear.
    parent = os.path.dirname(path)
    if not stat.S_ISDIR(os.stat(parent).st_mode):
        raise NotADirectoryError(parent)
    if not os.access(parent, os.R_OK | os.X_OK):
        raise PermissionError(parent)
    try:
        entry = os.lstat(path)
    except FileNotFoundError:
        if not stat.S_ISDIR(os.stat(parent).st_mode):
            raise NotADirectoryError(parent)
        return None
    if not stat.S_ISREG(entry.st_mode):
        raise OSError(f"unexpected halt file type: {path}")
    return entry


def _open_flag(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"unexpected halt file type: {path}")
    return os.fdopen(fd, encoding="utf-8", newline="")


def _inspect(path):
    try:
        entry = _entry(path)
    except OSError as exc:
        return HaltStatus(path, error=f"Halt lookup failed: {exc}")
    if entry is None:
        return HaltStatus(path)
    try:
        with _open_flag(path) as source:
            return HaltStatus(path, present=True, reason=source.read())
    except (OSError, UnicodeError) as exc:
        return HaltStatus(path, present=True, error=f"Halt reason could not be read: {exc}")


def _report_lookup(status):
    if not status.error:
        _last_lookup_issue.pop(status.path, None)
    elif _last_lookup_issue.get(status.path) != status.error:
        _last_lookup_issue[status.path] = status.error
        _alert(f"[WATCHER][HALT] {status.message}")


def _withheld(status):
    """The same status without what the stop file or the system said: its path and the fixed words."""
    return replace(status, reason="", error=status.error.partition(":")[0])


def probe_halt(path=None, *, withhold_reason=False):
    """Inspect the durable and transition flags without running resource checks.

    withhold_reason (the loop on a real stream): the reason can name an unreleased draw file, so the
    alert, the log and the returned status carry the path and the fixed error kind only."""
    shown = _withheld if withhold_reason else (lambda status: status)
    if path is None:
        path = default_halt_path()
    if _legacy_mode(path):
        return HaltStatus(path, present=os.path.exists(path))
    try:
        paths = _halt_paths(path)
    except ValueError as exc:
        result = shown(HaltStatus(path or HALT_PATH_SETTING, error=str(exc)))
        _report_lookup(result)
        return result
    results = [_inspect(candidate) for candidate in paths]
    if len(results) == 2 and results[1].present and os.environ.get("TFM_WATCHER_HALT_LEGACY") == "off":
        legacy = results[1]
        results[1] = HaltStatus(legacy.path, present=True, reason=legacy.reason,
                                error=f"Legacy halt found after cutover: {legacy.message}")
    results = [shown(result) for result in results]
    for result in results:
        _report_lookup(result)
    if path in _unconfirmed:
        return shown(HaltStatus(path, present=any(result.present for result in results),
                                error=_unconfirmed[path]))
    return next((result for result in results if result.blocked), results[0])


def _sync_parent(path):
    fd = os.open(os.path.dirname(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path, reason, *, restoring=False):
    _entry(path)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        with _open_flag(path) as existing:
            os.fsync(existing.fileno())
        _sync_parent(path)
        return

    # Establish the stop before writing its optional reason. An interrupted
    # write can leave an empty or incomplete reason, but readers refuse work.
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
        if not restoring:
            _sync_parent(path)
        out.write(reason)
        out.flush()
        if restoring:
            _sync_parent(path)
        os.fsync(out.fileno())


def _mutation_failed(path, action, exc):
    message = f"Halt {action} could not be confirmed: {exc}. {RESTART_HOLD}"
    _unconfirmed[path] = message
    _alert(f"[WATCHER][HALT] {path or HALT_PATH_SETTING}: {message}")


class SafetyLevel(str, Enum):
    """Safety level for operations."""
    NORMAL = "normal"
    CAUTION = "caution"
    WARNING = "warning"
    CRITICAL = "critical"
    HALT = "halt"


class SafetyCheck(BaseModel):
    """Individual safety check result."""
    
    name: str
    passed: bool
    level: SafetyLevel = SafetyLevel.NORMAL
    message: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict."""
        return {
            "name": self.name,
            "passed": self.passed,
            "level": self.level.value,
            "message": self.message
        }


class KillSwitch(BaseModel):
    """
    Safety kill switch for autonomous operations.
    
    Monitors for:
    1. Manual halt files
    2. Resource thresholds (memory, disk)
    3. Retry limits
    4. Time limits
    5. Anomaly escalation
    """
    
    enabled: bool = True
    halt_file_path: str = "/tmp/agent_halt"
    
    # Thresholds
    max_consecutive_failures: int = 3
    max_retries_per_step: int = 5
    max_runtime_minutes: int = 480  # 8 hours
    min_disk_free_gb: float = 10.0
    max_memory_usage_percent: float = 95.0
    
    # Current state
    consecutive_failures: int = 0
    retries_this_step: int = 0
    start_time: datetime = Field(default_factory=datetime.utcnow)
    
    # Safety checks
    checks: List[SafetyCheck] = Field(default_factory=list)
    current_level: SafetyLevel = SafetyLevel.NORMAL
    
    def __init__(self, **data):
        data.setdefault("halt_file_path", default_halt_path())
        super().__init__(**data)

    def check_all(self) -> bool:
        """
        Run all safety checks.
        
        Returns True if safe to proceed, False if halt required.
        """
        self.checks = []
        
        # 1. Check for manual halt file
        self.checks.append(self._check_halt_file())
        
        # 2. Check consecutive failures
        self.checks.append(self._check_failures())
        
        # 3. Check retry limit
        self.checks.append(self._check_retries())
        
        # 4. Check runtime
        self.checks.append(self._check_runtime())
        
        # 5. Check disk space
        self.checks.append(self._check_disk())
        
        # 6. Check memory
        self.checks.append(self._check_memory())
        
        # Determine overall level
        self._update_level()
        
        return self.is_safe()
    
    def _check_halt_file(self) -> SafetyCheck:
        """Check the shared halt, with main's messages in legacy mode."""
        if _legacy_mode(self.halt_file_path):
            blocked = os.path.exists(self.halt_file_path)
            message = "No halt file present"
            if blocked:
                try:
                    with open(self.halt_file_path) as flag:
                        message = flag.read().strip() or "Manual halt requested"
                except (OSError, UnicodeError):
                    message = "Manual halt file exists"
        else:
            halt = probe_halt(self.halt_file_path)
            blocked, message = halt.blocked, halt.message
        return SafetyCheck(
            name="halt_file",
            passed=not blocked,
            level=SafetyLevel.HALT if blocked else SafetyLevel.NORMAL,
            message=message,
        )

    def _check_failures(self) -> SafetyCheck:
        """Check consecutive failure count."""
        if self.consecutive_failures >= self.max_consecutive_failures:
            return SafetyCheck(
                name="consecutive_failures",
                passed=False,
                level=SafetyLevel.CRITICAL,
                message=f"Too many consecutive failures: {self.consecutive_failures}"
            )
        elif self.consecutive_failures >= self.max_consecutive_failures - 1:
            return SafetyCheck(
                name="consecutive_failures",
                passed=True,
                level=SafetyLevel.WARNING,
                message=f"Approaching failure limit: {self.consecutive_failures}/{self.max_consecutive_failures}"
            )
        
        return SafetyCheck(
            name="consecutive_failures",
            passed=True,
            level=SafetyLevel.NORMAL,
            message=f"Failures: {self.consecutive_failures}/{self.max_consecutive_failures}"
        )
    
    def _check_retries(self) -> SafetyCheck:
        """Check retry count for current step."""
        if self.retries_this_step >= self.max_retries_per_step:
            return SafetyCheck(
                name="retry_limit",
                passed=False,
                level=SafetyLevel.CRITICAL,
                message=f"Max retries reached: {self.retries_this_step}"
            )
        elif self.retries_this_step >= self.max_retries_per_step - 1:
            return SafetyCheck(
                name="retry_limit",
                passed=True,
                level=SafetyLevel.WARNING,
                message=f"Approaching retry limit: {self.retries_this_step}/{self.max_retries_per_step}"
            )
        
        return SafetyCheck(
            name="retry_limit",
            passed=True,
            level=SafetyLevel.NORMAL,
            message=f"Retries: {self.retries_this_step}/{self.max_retries_per_step}"
        )
    
    def _check_runtime(self) -> SafetyCheck:
        """Check total runtime."""
        elapsed = (datetime.utcnow() - self.start_time).total_seconds() / 60
        
        if elapsed >= self.max_runtime_minutes:
            return SafetyCheck(
                name="runtime",
                passed=False,
                level=SafetyLevel.CRITICAL,
                message=f"Max runtime exceeded: {elapsed:.0f} minutes"
            )
        elif elapsed >= self.max_runtime_minutes * 0.9:
            return SafetyCheck(
                name="runtime",
                passed=True,
                level=SafetyLevel.WARNING,
                message=f"Approaching max runtime: {elapsed:.0f}/{self.max_runtime_minutes} minutes"
            )
        
        return SafetyCheck(
            name="runtime",
            passed=True,
            level=SafetyLevel.NORMAL,
            message=f"Runtime: {elapsed:.0f}/{self.max_runtime_minutes} minutes"
        )
    
    def _check_disk(self) -> SafetyCheck:
        """Check disk space."""
        try:
            statvfs = os.statvfs('/')
            free_gb = (statvfs.f_frsize * statvfs.f_bavail) / (1024 ** 3)
            
            if free_gb < self.min_disk_free_gb:
                return SafetyCheck(
                    name="disk_space",
                    passed=False,
                    level=SafetyLevel.CRITICAL,
                    message=f"Low disk space: {free_gb:.1f}GB free"
                )
            elif free_gb < self.min_disk_free_gb * 2:
                return SafetyCheck(
                    name="disk_space",
                    passed=True,
                    level=SafetyLevel.CAUTION,
                    message=f"Disk space getting low: {free_gb:.1f}GB free"
                )
            
            return SafetyCheck(
                name="disk_space",
                passed=True,
                level=SafetyLevel.NORMAL,
                message=f"Disk space: {free_gb:.1f}GB free"
            )
        except Exception as e:
            return SafetyCheck(
                name="disk_space",
                passed=True,
                level=SafetyLevel.CAUTION,
                message=f"Could not check disk: {e}"
            )
    
    def _check_memory(self) -> SafetyCheck:
        """Check memory usage."""
        try:
            with open('/proc/meminfo') as f:
                meminfo = f.read()
            
            total = available = 0
            for line in meminfo.split('\n'):
                if line.startswith('MemTotal:'):
                    total = int(line.split()[1])
                elif line.startswith('MemAvailable:'):
                    available = int(line.split()[1])
            
            if total > 0:
                used_percent = ((total - available) / total) * 100
                
                if used_percent >= self.max_memory_usage_percent:
                    return SafetyCheck(
                        name="memory",
                        passed=False,
                        level=SafetyLevel.CRITICAL,
                        message=f"High memory usage: {used_percent:.1f}%"
                    )
                elif used_percent >= self.max_memory_usage_percent * 0.9:
                    return SafetyCheck(
                        name="memory",
                        passed=True,
                        level=SafetyLevel.WARNING,
                        message=f"Memory usage elevated: {used_percent:.1f}%"
                    )
                
                return SafetyCheck(
                    name="memory",
                    passed=True,
                    level=SafetyLevel.NORMAL,
                    message=f"Memory usage: {used_percent:.1f}%"
                )
        except Exception as e:
            pass
        
        return SafetyCheck(
            name="memory",
            passed=True,
            level=SafetyLevel.NORMAL,
            message="Memory check skipped"
        )
    
    def _update_level(self):
        """Update current safety level based on checks."""
        # Priority: HALT > CRITICAL > WARNING > CAUTION > NORMAL
        level_priority = {
            SafetyLevel.HALT: 4,
            SafetyLevel.CRITICAL: 3,
            SafetyLevel.WARNING: 2,
            SafetyLevel.CAUTION: 1,
            SafetyLevel.NORMAL: 0
        }
        
        max_level = SafetyLevel.NORMAL
        for check in self.checks:
            if level_priority[check.level] > level_priority[max_level]:
                max_level = check.level
        
        self.current_level = max_level
    
    def is_safe(self) -> bool:
        """Check if safe to proceed."""
        if not self.enabled:
            return True
        return self.current_level not in [SafetyLevel.HALT, SafetyLevel.CRITICAL]
    
    def record_success(self):
        """Record a successful operation."""
        self.consecutive_failures = 0
    
    def record_failure(self):
        """Record a failed operation."""
        self.consecutive_failures += 1
    
    def record_retry(self):
        """Record a retry attempt."""
        self.retries_this_step += 1
    
    def reset_step(self):
        """Reset counters for new step."""
        self.retries_this_step = 0
    
    def create_halt_file(self, reason: str = ""):
        """Publish a durable halt without replacing an existing reason."""
        reason = reason or f"Halt created at {datetime.utcnow().isoformat()}"
        if _legacy_mode(self.halt_file_path):
            with open(self.halt_file_path, "w") as flag:
                flag.write(reason)
            return
        try:
            primary, *legacy = _halt_paths(self.halt_file_path)
            if legacy and _entry(primary) is None:
                old = _inspect(legacy[0])
                if old.blocked:
                    _report_lookup(old)
                    reason = old.reason if not old.error else f"Legacy halt migration: {old.message}"
            _publish(primary, reason)
            if not os.path.lexists(primary):
                raise OSError(f"Halt flag disappeared during set: {primary}")
        except (OSError, ValueError) as exc:
            _mutation_failed(self.halt_file_path, "set", exc)
            raise

    def clear_halt_file(self):
        """Clear the transition flag first and confirm the ordered clear on disk."""
        if _legacy_mode(self.halt_file_path):
            if os.path.exists(self.halt_file_path):
                os.remove(self.halt_file_path)
            return
        try:
            paths = _halt_paths(self.halt_file_path)
            for path in paths:
                _entry(path)
            for path in reversed(paths):
                if _entry(path) is None:
                    continue
                previous = _inspect(path)
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    continue
                try:
                    _sync_parent(path)
                except OSError:
                    try:
                        _publish(path, previous.reason, restoring=True)
                    except OSError as restore_error:
                        raise OSError(f"Could not confirm restored halt at {path}: {restore_error}") from restore_error
                    raise
            for path in paths:
                if _entry(path) is not None:
                    raise OSError(f"Halt flag reappeared during clear: {path}")
        except (OSError, ValueError) as exc:
            _mutation_failed(self.halt_file_path, "clear", exc)
            raise

    def to_context_dict(self) -> Dict[str, Any]:
        """
        Generate safety context as clean dict for LLM.
        
        Hybrid JSON approach - data only.
        """
        self.check_all()
        
        return {
            "enabled": self.enabled,
            "safe_to_proceed": self.is_safe(),
            "current_level": self.current_level.value,
            "consecutive_failures": self.consecutive_failures,
            "retries_this_step": self.retries_this_step,
            "runtime_minutes": round((datetime.utcnow() - self.start_time).total_seconds() / 60, 1),
            "checks": [c.to_dict() for c in self.checks if not c.passed or c.level != SafetyLevel.NORMAL]
        }


# Convenience functions
def check_safety() -> bool:
    """Quick safety check."""
    return KillSwitch().check_all()


def create_halt(reason: str = "Manual halt", *, halt_file_path=None):
    """Create halt file to stop agents."""
    ks = KillSwitch(halt_file_path=default_halt_path() if halt_file_path is None else halt_file_path)
    ks.create_halt_file(reason)
    if _legacy_mode(ks.halt_file_path):
        print(f"Halt file created: {ks.halt_file_path}")
    else:
        print(f"Durable halt confirmed: {ks.halt_file_path}")


def clear_halt(*, halt_file_path=None):
    """Clear the legacy flag unless the operator supplies the configured path."""
    ks = KillSwitch(halt_file_path=LEGACY_HALT_PATH if halt_file_path is None else halt_file_path)
    # The historical scripts cannot clear the configured flag even if it is
    # misconfigured to alias the legacy path.
    if halt_file_path is None and configured_halt() and os.path.realpath(default_halt_path()) == LEGACY_HALT_PATH:
        raise ValueError(f"{HALT_PATH_SETTING} aliases the legacy halt")
    ks.clear_halt_file()
    if _legacy_mode(ks.halt_file_path):
        print(f"Halt file cleared: {ks.halt_file_path}")
        if configured_halt():
            print("Legacy-only clear. Any durable halt still stands. With the service halt path set, "
                  "run python3 -m agents.watcher_agent --clear-halt to lift it.")
    else:
        print(f"Shared halt clear confirmed: {ks.halt_file_path}")
