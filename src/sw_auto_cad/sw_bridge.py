"""SolidWorks 2024 COM API bridge using pywin32."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SolidWorksStatus:
    connected: bool
    revision: str | None = None
    active_doc: str | None = None
    error: str | None = None


def _connect_solidworks() -> Any:
    """Attach to running SolidWorks or launch SolidWorks 2024 via COM."""
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    for prog_id in ("SldWorks.Application.32", "SldWorks.Application"):
        try:
            sw_app = win32com.client.GetActiveObject(prog_id)
            sw_app.Visible = True
            return sw_app
        except Exception:
            pass

    for prog_id in ("SldWorks.Application.32", "SldWorks.Application"):
        try:
            sw_app = win32com.client.Dispatch(prog_id)
            sw_app.Visible = True
            return sw_app
        except Exception:
            continue

    raise RuntimeError(
        "Не удалось подключиться к SolidWorks 2024 через COM. "
        "Убедитесь, что SolidWorks установлен и (желательно) запущен."
    )


def check_connection() -> SolidWorksStatus:
    """Check if SolidWorks COM automation is available and responsive."""
    try:
        sw_app = _connect_solidworks()
        rev = None
        try:
            rev = str(sw_app.RevisionNumber())
        except Exception:
            pass
        active = None
        try:
            doc = sw_app.ActiveDoc
            if doc is not None:
                active = str(doc.GetTitle())
        except Exception:
            pass
        return SolidWorksStatus(connected=True, revision=rev, active_doc=active)
    except Exception as exc:
        return SolidWorksStatus(connected=False, error=str(exc))


def open_step_in_solidworks(
    step_path: str | Path,
    save_sldprt: bool = False,
) -> Path | None:
    """Open/import a STEP file into SolidWorks 2024 and zoom to fit.

    Returns the saved .sldprt path if save_sldprt=True, otherwise None.
    """
    import win32com.client

    step = Path(step_path).resolve()
    if not step.exists():
        raise FileNotFoundError(f"STEP file not found: {step}")

    sw_app = _connect_solidworks()

    # LoadFile4(FileName, ArgString, ImportData, Errors)
    # GetImportFileData provides the expected ImportStepData COM object
    import_data = sw_app.GetImportFileData(str(step))
    errors = win32com.client.VARIANT(win32com.client.pythoncom.VT_BYREF | win32com.client.pythoncom.VT_I4, 0)
    doc = sw_app.LoadFile4(str(step), "", import_data, errors)

    if doc is None:
        raise RuntimeError(
            f"SolidWorks не смог импортировать {step.name} (код ошибки LoadFile4: {errors.value})."
        )

    try:
        doc.ViewZoomtofit2()
    except Exception:
        pass

    if save_sldprt:
        sldprt_path = step.with_suffix(".sldprt")
        save_errors = win32com.client.VARIANT(win32com.client.pythoncom.VT_BYREF | win32com.client.pythoncom.VT_I4, 0)
        save_warnings = win32com.client.VARIANT(win32com.client.pythoncom.VT_BYREF | win32com.client.pythoncom.VT_I4, 0)
        # 0 = swSaveAsCurrentVersion, 1 = swSaveAsOptions_Silent
        ok = doc.Extension.SaveAs3(
            str(sldprt_path),
            0,
            1,
            None,
            None,
            save_errors,
            save_warnings,
        )
        if not ok:
            raise RuntimeError(
                f"Не удалось сохранить .sldprt (errors={save_errors.value}, warnings={save_warnings.value})"
            )
        return sldprt_path

    return None
