"""工作区路径路由解析、安全边界校验与 Hook 根消歧共享模块。"""

from __future__ import annotations

import ctypes
import os
import stat
from pathlib import Path
from typing import Any, Sequence

# 常见系统保留目录与用户敏感凭据/插件配置目录名称
_FORBIDDEN_UNIX_DIRS = (
    "/etc",
    "/bin",
    "/sbin",
    "/usr",
    "/var",
    "/dev",
    "/proc",
    "/sys",
    "/System",
    "/Library",
)

_FORBIDDEN_HOME_SUBDIRS = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".gemini",
    ".codex",
    ".claude",
    ".cursor",
)


def _storage_stat(path: Path) -> os.stat_result | None:
    """检查存储路径节点，拒绝跟随符号链接和 Windows 重解析点。"""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"无法校验数据库存储路径 {path}: {exc}") from exc
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & reparse_flag:
        raise ValueError(f"拒绝访问符号链接或 Junction 形式的数据库存储路径: {path}")
    return st


def _is_remote_windows_drive(path: Path) -> bool:
    """Windows 下检测是否属于 UNC 或映射网络驱动器（SQLite WAL 不兼容网络文件系统）。"""
    if os.name != "nt":
        return False
    drive = path.drive
    if not drive:
        return False
    if drive.startswith("\\\\") or drive.startswith("//"):
        return True
    root = drive if drive.endswith("\\") else f"{drive}\\"
    try:
        drive_type = ctypes.windll.kernel32.GetDriveTypeW(root)  # type: ignore[attr-defined]
        # DRIVE_REMOTE == 4
        return drive_type == 4
    except (AttributeError, OSError, ValueError) as exc:
        raise ValueError(f"无法确认工作区所在驱动器类型: {root}") from exc


def is_same_or_within(candidate: Path, base: Path) -> bool:
    """按路径组件（非字符串前缀）判断 candidate 是否等于或位于 base 内部。"""
    extra_parts = len(candidate.parts) - len(base.parts)
    if extra_parts < 0:
        return False
    ancestor = candidate.parents[extra_parts - 1] if extra_parts else candidate
    if ancestor.parts == base.parts:
        return True
    # WindowsPath 的相等比较总会折叠大小写，NTFS 目录可以单独启用大小写敏感。
    return os.name == "nt" and ancestor == base and is_same_directory(ancestor, base)


def is_same_directory(a: Path, b: Path) -> bool:
    """通过文件系统身份判断两个已存在的目录是否指向同一位置。"""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def canonical_pool_key(path: Path) -> str:
    """生成用于引擎池归并的规范路径键（合并 Windows 别名并尊重大小写敏感目录）。"""
    resolved = path.resolve()
    try:
        st = os.stat(resolved)
        if st.st_ino:
            return f"ino:{st.st_dev}:{st.st_ino}"
    except OSError:
        pass
    return f"path:{resolved}"


def _forbidden_directories() -> tuple[list[Path], list[Path]]:
    """返回（完全精确禁止的根目录列表, 禁止进入其内部的高危目录前缀列表）。"""
    exact_forbidden: list[Path] = []
    prefix_forbidden: list[Path] = []

    try:
        home = Path.home().resolve()
    except (OSError, RuntimeError):
        pass
    else:
        exact_forbidden.append(home)
        for sub in _FORBIDDEN_HOME_SUBDIRS:
            sensitive_dir = home / sub
            try:
                sensitive_dir = sensitive_dir.resolve(strict=True)
            except (OSError, RuntimeError):
                pass
            prefix_forbidden.append(sensitive_dir)

    if os.name == "nt":
        for env_key in ("SystemRoot", "WINDIR", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
            raw = os.environ.get(env_key, "").strip()
            if raw:
                try:
                    prefix_forbidden.append(Path(raw).resolve())
                except OSError:
                    pass
    else:
        for sys_dir in _FORBIDDEN_UNIX_DIRS:
            prefix_forbidden.append(Path(sys_dir))

    return exact_forbidden, prefix_forbidden


def parse_allowed_roots_env(raw: str | None = None) -> list[Path] | None:
    """解析环境变量 FOCAL_MEM_ALLOWED_ROOTS 配置的允许工作区父目录列表。"""
    source = os.environ.get("FOCAL_MEM_ALLOWED_ROOTS") if raw is None else raw
    if not source or not source.strip():
        return None
    roots: list[Path] = []
    for item in source.split(os.pathsep):
        cleaned = item.strip().strip('"').strip("'")
        if cleaned:
            roots.append(Path(cleaned).expanduser().resolve())
    return roots


def validate_workspace_dir(
    raw_path: str,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
) -> Path:
    """严格校验动态工作区参数：必须为本地绝对存在目录且非敏感系统/凭据路径。"""
    if not isinstance(raw_path, str):
        raise ValueError("workspace_path 必须为字符串类型")
    if "\x00" in raw_path:
        raise ValueError("workspace_path 包含非法空字符")
    if not raw_path.strip():
        raise ValueError("workspace_path 不可为空")

    # 拒绝 UNC、设备路径（\\?\ / \\.\ / //server）与未带盘符/相对路径
    if raw_path.startswith(("\\\\", "//", "\\/", "/\\")):
        raise ValueError(f"拒绝使用 UNC 或设备路径作为工作区（不支持 SQLite WAL）: {raw_path}")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        raise ValueError(f"workspace_path 必须为绝对路径（拒绝相对路径或盘符相对路径）: {raw_path}")
    if _is_remote_windows_drive(candidate):
        raise ValueError(f"拒绝使用网络映射盘作为 FocalMem 工作区（WAL 易损坏）: {candidate}")

    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"workspace_path 指向的目录不存在: {raw_path}") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"无法访问 workspace_path 指向的目录 {raw_path}: {exc}") from exc

    if resolved.drive != candidate.drive and _is_remote_windows_drive(resolved):
        raise ValueError(f"拒绝使用网络映射盘作为 FocalMem 工作区（WAL 易损坏）: {resolved}")

    if not resolved.is_dir():
        raise ValueError(f"workspace_path 必须指向目录（而非文件）: {resolved}")

    # 拒绝文件系统根目录（如 C:\ 或 /）
    if resolved == Path(resolved.anchor) or len(resolved.parts) <= 1:
        raise ValueError(f"拒绝将文件系统根目录直接作为项目工作区: {resolved}")

    exact_forbidden, prefix_forbidden = _forbidden_directories()
    for ex in exact_forbidden:
        if is_same_directory(resolved, ex):
            raise ValueError(f"拒绝将用户主目录本身作为单一项目工作区: {resolved}")

    for pref in prefix_forbidden:
        if is_same_or_within(resolved, pref):
            raise ValueError(f"拒绝将系统目录或敏感配置/凭据目录作为工作区: {resolved}")

    effective_roots = (
        [Path(r).expanduser().resolve() for r in allowed_roots]
        if allowed_roots is not None
        else parse_allowed_roots_env()
    )
    if effective_roots is not None and not any(is_same_or_within(resolved, root) for root in effective_roots):
        raise ValueError(f"workspace_path 不在允许的根目录范围内: {resolved}")

    return resolved


def assert_storage_path_safe(workspace_dir: Path, db_path: Path) -> None:
    """校验词法路径上的父级目录、数据库和 SQLite 辅助文件。"""
    if not db_path.is_absolute() or ".." in db_path.parts:
        raise ValueError(f"工作区 {workspace_dir} 的数据库存储路径必须为规范化绝对路径: {db_path}")

    # 从工作区边界向下检查原路径，允许系统级软链或挂载别名出现在边界以上。
    ws_abs = workspace_dir if workspace_dir.is_absolute() else workspace_dir.absolute()
    parents = db_path.parents
    check_count = 1
    if is_same_or_within(db_path.parent, ws_abs):
        check_count = len(db_path.parent.parts) - len(ws_abs.parts)
    else:
        for index in range(len(parents) - 1, -1, -1):
            directory = parents[index]
            if is_same_directory(directory, ws_abs):
                check_count = index
                break
            try:
                resolved = directory.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if is_same_or_within(resolved, ws_abs):
                # 别名直接通往工作区子目录时也检查别名本身。
                check_count = index + 1
                break

    # 直接建库或使用外置库时，始终检查数据库的直接父目录。
    for directory in reversed(parents[:max(1, check_count)]):
        if directory == Path(directory.anchor):
            continue
        st = _storage_stat(directory)
        if st is None:
            return
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"数据库父路径已存在但不是目录: {directory}")

    for suffix in ("", "-wal", "-shm", "-journal"):
        target = db_path.with_name(db_path.name + suffix)
        st = _storage_stat(target)
        if st is not None and not stat.S_ISREG(st.st_mode):
            raise ValueError(f"数据库路径被异常文件类型占用（非普通文件）: {target}")


def select_hook_workspace(
    payload: dict[str, Any],
    *,
    allowed_roots: Sequence[str | Path] | None = None,
) -> tuple[Path | None, str]:
    """从 Hook stdin payload 中安全解析并消歧唯一工作区；歧义或非法路径返回 (None, reason)。"""
    raw_roots = payload.get("workspacePaths")
    if raw_roots is not None and not isinstance(raw_roots, list):
        return None, "missing_or_invalid_workspace"
    candidates: list[Path] = []
    seen_keys: set[str] = set()
    invalid_root = False

    for item in raw_roots or []:
        try:
            ws = validate_workspace_dir(item, allowed_roots=allowed_roots)
        except ValueError:
            invalid_root = True
            continue
        key = canonical_pool_key(ws)
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(ws)

    raw_cwd = payload.get("cwd")
    cwd_path: Path | None = None
    if raw_cwd is not None:
        try:
            cwd_path = validate_workspace_dir(raw_cwd, allowed_roots=allowed_roots)
        except ValueError:
            return None, "missing_or_invalid_workspace"

    if not raw_roots:
        if cwd_path is not None:
            return cwd_path, "cwd"
        return None, "missing_or_invalid_workspace"

    if len(candidates) == 1 and cwd_path is None and not invalid_root:
        return candidates[0], "single_root"

    # cwd 必须匹配唯一已声明的工作区，不能用不相关的 cwd 或无效候选猜测项目。
    if cwd_path is not None:
        exact = [c for c in candidates if is_same_directory(cwd_path, c)]
        if len(exact) == 1:
            return exact[0], "cwd_matched_root"
        if not invalid_root:
            containing = [c for c in candidates if is_same_or_within(cwd_path, c)]
            if len(containing) == 1:
                return containing[0], "cwd_nested_root"

    return None, "ambiguous_multi_root"
