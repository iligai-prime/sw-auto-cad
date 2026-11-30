"""Safe executor for AI-generated CadQuery Python scripts."""

from __future__ import annotations

import math
import traceback
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq


@dataclass
class CadRunResult:
    success: bool
    step_path: Path | None = None
    error: str | None = None


def execute_cadquery_code(code: str, output_step_path: str | Path) -> CadRunResult:
    """Execute a CadQuery script expecting a `result` variable and export to STEP."""
    out = Path(output_step_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    namespace: dict[str, object] = {
        "cq": cq,
        "cadquery": cq,
        "math": math,
    }

    try:
        exec(compile(code, "<generated_cadquery>", "exec"), namespace)
    except Exception:
        return CadRunResult(success=False, error=traceback.format_exc())

    result = namespace.get("result")
    if result is None:
        return CadRunResult(
            success=False,
            error="Скрипт не создал переменную `result` (ожидается cq.Workplane или cq.Shape).",
        )

    try:
        cq.exporters.export(result, str(out), exportType="STEP")
    except Exception:
        return CadRunResult(
            success=False,
            error=f"Ошибка экспорта STEP:\n{traceback.format_exc()}",
        )

    if not out.exists() or out.stat().st_size == 0:
        return CadRunResult(success=False, error="STEP файл получился пустым.")

    return CadRunResult(success=True, step_path=out)
