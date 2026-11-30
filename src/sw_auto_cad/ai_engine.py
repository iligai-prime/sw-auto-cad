"""AI pipeline for photo/text -> parametric fastener or CadQuery STEP model.

Supports:
- Google Gemini API (Free Tier via google-genai, e.g. gemini-2.5-flash)
- Local Ollama (via OpenAI-compatible endpoint http://localhost:11434/v1)
- Any OpenAI-compatible API (OpenRouter, DeepSeek, etc.)
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

from .cad_runner import execute_cadquery_code
from .fasteners import FastenerType, generate_fastener_step, normalize_size

ProviderType = Literal["gemini", "openrouter", "ollama", "openai"]

SYSTEM_PROMPT = """Ты — инженер-конструктор САПР (CAD) и эксперт по Python + CadQuery.
Твоя задача: по фото и/или текстовому описанию детали определить, как её лучше построить в 3D (в миллиметрах).

У тебя есть два режима ответа:

1. Если деталь — стандартный крепёж (гайка, шестигранный болт, винт с цилиндрической головкой под шестигранник, плоская шайба) из метрического ряда (M3, M4, M5, M6, M8, M10, M12, M16, M20, M24), верни JSON формата:
```json
{
  "mode": "fastener",
  "fastener_type": "hex_nut",
  "size": "M10",
  "length": 30,
  "part_name": "hex_nut_M10",
  "notes": "Краткое пояснение допущений"
}
```
Допустимые значения `fastener_type`: `"hex_nut"`, `"hex_bolt"`, `"socket_screw"`, `"washer"`.
Если размер на фото не указан, выбери разумный стандартный (например M8 или M10) и укажи это в `notes`.

2. Для любых других деталей (кронштейн, пластина с отверстиями, втулка, фланец, корпус, уголок, нестандартный винт и т.п.) верни JSON с рабочим Python-скриптом на CadQuery:
```json
{
  "mode": "cadquery",
  "part_name": "l_bracket",
  "notes": "Краткое описание размеров и допущений",
  "code": "import cadquery as cq\\n\\nresult = cq.Workplane('XY').box(40, 20, 5)"
}
```

Правила для `code` (CadQuery):
- Все размеры в миллиметрах.
- Итоговый 3D-объект ОБЯЗАТЕЛЬНО должен быть записан в переменную `result` (тип `cq.Workplane` или `cq.Shape`).
- НЕ вызывай `show_object()`, `cq.exporters.export()` или запись файлов — только построй `result`.
- Используй надёжные примитивы CadQuery (`Workplane`, `box`, `cylinder`, `circle`, `rect`, `polygon`, `extrude`, `cutBlind`, `cutThruAll`, `hole`, `fillet`, `chamfer`, `union`, `cut`).
- Будь осторожен с `fillet`/`chamfer`: радиус скругления должен быть строго меньше половины толщины стенки/ребра, иначе ядро OpenCASCADE упадёт.
- Отвечай ТОЛЬКО валидным JSON (можно внутри ```json ... ```).
"""


@dataclass
class GenerationOutcome:
    mode: str
    part_name: str
    step_path: Path
    script_path: Path | None
    notes: str
    attempts: int


def _extract_json(text: str) -> dict:
    """Extract JSON object from raw model response."""
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if brace_match:
            text = brace_match.group(1)
    return json.loads(text)


def _encode_image_b64(image_path: Path) -> tuple[str, str]:
    """Return (mime_type, base64_string) for an image file."""
    suffix = image_path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime = mime_map.get(suffix, "image/png")
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return mime, data


def _call_gemini(
    messages: list[dict],
    image_path: Path | None,
    model_name: str | None = None,
) -> str:
    from google import genai
    from google.genai import errors, types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Не задан GEMINI_API_KEY. Получи бесплатный ключ в Google AI Studio "
            "и добавь его в файл .env (GEMINI_API_KEY=...)."
        )

    client = genai.Client(api_key=api_key)
    primary = model_name or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    candidates = [primary]
    for fallback in (
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-3.7-flash",
        "gemini-3.5-flash",
    ):
        if fallback not in candidates:
            candidates.append(fallback)

    contents: list[object] = []
    if image_path is not None:
        contents.append(Image.open(image_path))

    joined_prompt = "\n\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in messages)
    contents.append(joined_prompt)

    last_exc: Exception | None = None
    for candidate in candidates:
        try:
            response = client.models.generate_content(
                model=candidate,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                ),
            )
            if response.text:
                return response.text
        except (errors.ServerError, errors.ClientError) as exc:
            last_exc = exc
            if getattr(exc, "code", None) in (404, 429, 503):
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gemini вернул пустой ответ.")


def _call_openai_compatible(
    messages: list[dict],
    image_path: Path | None,
    provider: Literal["openrouter", "ollama", "openai"],
    model_name: str | None = None,
) -> str:
    from openai import OpenAI

    if provider == "openrouter":
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "Не задан OPENROUTER_API_KEY в .env (получи бесплатный ключ на https://openrouter.ai/keys)."
            )
        model = model_name or os.getenv("OPENROUTER_MODEL", "openrouter/free")
    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        api_key = os.getenv("OLLAMA_API_KEY", "ollama")
        default_model = "qwen2.5-vl:7b" if image_path else "qwen2.5-coder:7b"
        model = model_name or os.getenv("OLLAMA_MODEL", default_model)
    else:
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Не задан OPENAI_API_KEY в .env.")
        model = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    client = OpenAI(base_url=base_url, api_key=api_key)

    formatted_messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for idx, msg in enumerate(messages):
        if idx == 0 and image_path is not None and msg["role"] == "user":
            mime, b64 = _encode_image_b64(image_path)
            formatted_messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": msg["content"]},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            )
        else:
            formatted_messages.append({"role": msg["role"], "content": msg["content"]})

    resp = client.chat.completions.create(
        model=model,
        messages=formatted_messages,
        temperature=0.2,
    )
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError(f"{provider} вернул пустой ответ.")
    return content


def _invoke_model(
    provider: ProviderType,
    messages: list[dict],
    image_path: Path | None,
    model_name: str | None = None,
) -> str:
    if provider == "gemini":
        try:
            return _call_gemini(messages, image_path=image_path, model_name=model_name)
        except Exception as exc:
            if os.getenv("OPENROUTER_API_KEY"):
                return _call_openai_compatible(
                    messages,
                    image_path=image_path,
                    provider="openrouter",
                    model_name=None,
                )
            raise exc
    return _call_openai_compatible(messages, image_path=image_path, provider=provider, model_name=model_name)


def generate_from_input(
    prompt: str | None,
    image_path: str | Path | None = None,
    output_dir: str | Path = "output",
    provider: ProviderType = "gemini",
    model_name: str | None = None,
    max_retries: int = 3,
) -> GenerationOutcome:
    """Generate a STEP model from a text description and/or photo."""
    if not prompt and not image_path:
        raise ValueError("Нужно указать хотя бы текстовое описание (--prompt) или фото (--image).")

    img = Path(image_path).resolve() if image_path else None
    if img is not None and not img.exists():
        raise FileNotFoundError(f"Файл изображения не найден: {img}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    user_text = prompt or "Определи деталь на фото и построй её 3D-модель в миллиметрах."
    messages: list[dict] = [{"role": "user", "content": user_text}]

    last_error = ""
    for attempt in range(1, max_retries + 1):
        raw_reply = _invoke_model(provider, messages, image_path=img, model_name=model_name)
        try:
            payload = _extract_json(raw_reply)
        except Exception as exc:
            last_error = f"Невалидный JSON в ответе модели: {exc}"
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": f"Ошибка парсинга JSON: {exc}. Верни строго валидный JSON по схеме.",
                }
            )
            continue

        mode = str(payload.get("mode", "cadquery")).strip().lower()
        part_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("part_name", "part"))).strip("_") or "part"
        notes = str(payload.get("notes", ""))

        if mode == "fastener":
            ftype: FastenerType = payload.get("fastener_type", "hex_nut")
            size = normalize_size(str(payload.get("size", "M8")))
            length = float(payload.get("length", 30.0))
            step_path = out_dir / f"{part_name}.step"
            generated = generate_fastener_step(ftype, size, step_path, length=length)
            return GenerationOutcome(
                mode="fastener",
                part_name=part_name,
                step_path=generated,
                script_path=None,
                notes=notes,
                attempts=attempt,
            )

        code = str(payload.get("code", "")).strip()
        if not code:
            last_error = "Поле `code` пустое."
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": "Поле `code` пустое. Напиши полный код CadQuery."})
            continue

        step_path = out_dir / f"{part_name}.step"
        run_res = execute_cadquery_code(code, step_path)
        if run_res.success and run_res.step_path is not None:
            script_path = out_dir / f"{part_name}.py"
            script_path.write_text(code + "\n", encoding="utf-8")
            return GenerationOutcome(
                mode="cadquery",
                part_name=part_name,
                step_path=run_res.step_path,
                script_path=script_path,
                notes=notes,
                attempts=attempt,
            )

        last_error = run_res.error or "Неизвестная ошибка выполнения CadQuery"
        messages.append({"role": "assistant", "content": raw_reply})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Твой код CadQuery упал при выполнении с ошибкой:\n"
                    f"{last_error}\n\n"
                    "Исправь ошибку (проверь радиусы fillet/chamfer, плоскости и переменные) "
                    "и верни обновлённый JSON."
                ),
            }
        )

    raise RuntimeError(f"Не удалось построить модель за {max_retries} попыток. Последняя ошибка:\n{last_error}")


def refine_model(
    feedback: str,
    previous_code: str | None = None,
    previous_summary: str | None = None,
    part_name: str = "part",
    image_path: str | Path | None = None,
    output_dir: str | Path = "output",
    provider: ProviderType = "gemini",
    model_name: str | None = None,
    max_retries: int = 3,
) -> GenerationOutcome:
    """Refine an existing CadQuery model or fastener based on user feedback."""
    if not feedback.strip():
        raise ValueError("Опиши, что именно нужно исправить, добавить или убрать.")

    img = Path(image_path).resolve() if image_path else None
    if img is not None and not img.exists():
        raise FileNotFoundError(f"Файл изображения не найден: {img}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    context_parts = []
    if previous_code:
        context_parts.append(f"Текущий рабочий код CadQuery:\n```python\n{previous_code.strip()}\n```")
    elif previous_summary:
        context_parts.append(f"Текущая модель: {previous_summary}")

    context_parts.append(
        f"Правки от пользователя:\n{feedback.strip()}\n\n"
        "Внеси эти изменения в модель. Сохрани `part_name` таким же или уточни при необходимости. "
        "Верни строго валидный JSON по той же схеме."
    )
    messages: list[dict] = [{"role": "user", "content": "\n\n".join(context_parts)}]

    last_error = ""
    for attempt in range(1, max_retries + 1):
        raw_reply = _invoke_model(provider, messages, image_path=img, model_name=model_name)
        try:
            payload = _extract_json(raw_reply)
        except Exception as exc:
            last_error = f"Невалидный JSON в ответе модели: {exc}"
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": f"Ошибка парсинга JSON: {exc}. Верни строго валидный JSON по схеме.",
                }
            )
            continue

        mode = str(payload.get("mode", "cadquery")).strip().lower()
        safe_name = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("part_name") or part_name)).strip("_")
            or "part"
        )
        notes = str(payload.get("notes", ""))

        if mode == "fastener":
            ftype: FastenerType = payload.get("fastener_type", "hex_nut")
            size = normalize_size(str(payload.get("size", "M8")))
            length = float(payload.get("length", 30.0))
            step_path = out_dir / f"{safe_name}.step"
            generated = generate_fastener_step(ftype, size, step_path, length=length)
            return GenerationOutcome(
                mode="fastener",
                part_name=safe_name,
                step_path=generated,
                script_path=None,
                notes=notes,
                attempts=attempt,
            )

        code = str(payload.get("code", "")).strip()
        if not code:
            last_error = "Поле `code` пустое."
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": "Поле `code` пустое. Напиши полный код CadQuery."})
            continue

        step_path = out_dir / f"{safe_name}.step"
        run_res = execute_cadquery_code(code, step_path)
        if run_res.success and run_res.step_path is not None:
            script_path = out_dir / f"{safe_name}.py"
            script_path.write_text(code + "\n", encoding="utf-8")
            return GenerationOutcome(
                mode="cadquery",
                part_name=safe_name,
                step_path=run_res.step_path,
                script_path=script_path,
                notes=notes,
                attempts=attempt,
            )

        last_error = run_res.error or "Неизвестная ошибка выполнения CadQuery"
        messages.append({"role": "assistant", "content": raw_reply})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Твой обновлённый код CadQuery упал при выполнении с ошибкой:\n"
                    f"{last_error}\n\n"
                    "Исправь ошибку и верни обновлённый JSON."
                ),
            }
        )

    raise RuntimeError(f"Не удалось доработать модель за {max_retries} попыток. Последняя ошибка:\n{last_error}")
