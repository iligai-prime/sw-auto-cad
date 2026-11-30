"""Local drag-and-drop Web UI for SolidWorks Auto-CAD (no extra dependencies)."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT_DIR / "src"))

from sw_auto_cad.ai_engine import generate_from_input, refine_model
from sw_auto_cad.fasteners import generate_fastener_step
from sw_auto_cad.sw_bridge import check_connection, open_step_in_solidworks

HOST = "127.0.0.1"
PORT = 8765

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SolidWorks Auto-CAD</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --ok: #22c55e;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 24px 16px;
    }
    .container {
      width: 100%;
      max-width: 780px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .header h1 { margin: 0; font-size: 22px; }
    .badge {
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 13px;
      background: var(--card);
      border: 1px solid var(--border);
    }
    .badge.ok { border-color: var(--ok); color: #86efac; }
    .badge.warn { border-color: #f59e0b; color: #fcd34d; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .tabs {
      display: flex;
      gap: 8px;
    }
    .tab {
      padding: 8px 16px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: transparent;
      color: var(--muted);
      cursor: pointer;
      font-size: 14px;
      font-weight: 500;
    }
    .tab.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 12px;
      padding: 28px 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.2s, background 0.2s;
      position: relative;
    }
    .dropzone.dragover {
      border-color: var(--accent);
      background: rgba(59, 130, 246, 0.08);
    }
    .dropzone img {
      max-height: 220px;
      max-width: 100%;
      border-radius: 8px;
      margin-top: 10px;
    }
    .clear-img {
      margin-top: 8px;
      background: #334155;
      color: #fff;
      border: none;
      padding: 4px 10px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 12px;
    }
    label { font-size: 13px; color: var(--muted); display: block; margin-bottom: 6px; }
    textarea, select, input[type="number"], input[type="text"] {
      width: 100%;
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 14px;
      font-family: inherit;
    }
    textarea { min-height: 84px; resize: vertical; }
    .row {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
    }
    .checks {
      display: flex;
      gap: 20px;
      flex-wrap: wrap;
      font-size: 14px;
    }
    .checks label {
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--text);
      margin: 0;
      cursor: pointer;
    }
    .btn {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 12px 18px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }
    .btn:hover:not(:disabled) { background: var(--accent-hover); }
    .btn:disabled { opacity: 0.6; cursor: wait; }
    .result {
      padding: 14px;
      border-radius: 10px;
      background: #0f172a;
      border: 1px solid var(--border);
      font-size: 14px;
      line-height: 1.5;
      white-space: pre-wrap;
      display: none;
    }
    .result.show { display: block; }
    .result.ok { border-color: var(--ok); }
    .result.err { border-color: var(--err); color: #fca5a5; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>SolidWorks Auto-CAD</h1>
      <div id="sw-badge" class="badge">Проверка SolidWorks...</div>
    </div>

    <div class="tabs">
      <button class="tab active" data-tab="ai">По фото / описанию (AI)</button>
      <button class="tab" data-tab="fastener">Быстрый крепёж (0 токенов)</button>
    </div>

    <div id="panel-ai" class="card">
      <div id="dropzone" class="dropzone">
        <div id="drop-hint">Перетащи сюда фото детали (или нажми, чтобы выбрать файл)</div>
        <input id="file-input" type="file" accept="image/*" class="hidden" />
        <img id="preview" class="hidden" alt="preview" />
        <div><button id="clear-img" type="button" class="clear-img hidden">Убрать фото</button></div>
      </div>

      <div>
        <label for="prompt">Описание или уточнение размеров (необязательно, если есть фото)</label>
        <textarea id="prompt" placeholder="Например: Г-образный кронштейн 50x40x30 мм, толщина 5 мм, 2 отверстия 6 мм&#10;Или к фото: Гайка М10"></textarea>
      </div>

      <div class="row">
        <div>
          <label for="provider">Нейросеть</label>
          <select id="provider">
            <option value="gemini">Google Gemini (+ автопереключение на OpenRouter)</option>
            <option value="openrouter">OpenRouter (:free модели)</option>
            <option value="ollama">Ollama (локально на ПК)</option>
            <option value="openai">OpenAI-совместимый API</option>
          </select>
        </div>
      </div>

      <div class="checks">
        <label><input id="ai-open" type="checkbox" checked /> Сразу открыть в SolidWorks 2024</label>
        <label><input id="ai-sldprt" type="checkbox" /> Сохранить как .sldprt</label>
      </div>

      <button id="btn-ai" class="btn">Построить 3D-модель</button>
    </div>

    <div id="panel-fastener" class="card hidden">
      <div class="row">
        <div>
          <label for="f-type">Тип крепежа</label>
          <select id="f-type">
            <option value="hex_nut">Гайка шестигранная</option>
            <option value="hex_bolt">Болт шестигранный</option>
            <option value="socket_screw">Винт под внутренний шестигранник</option>
            <option value="washer">Шайба плоская</option>
          </select>
        </div>
        <div>
          <label for="f-size">Размер (резьба)</label>
          <select id="f-size">
            <option>M3</option><option>M4</option><option>M5</option>
            <option>M6</option><option>M8</option><option selected>M10</option>
            <option>M12</option><option>M16</option><option>M20</option><option>M24</option>
          </select>
        </div>
        <div>
          <label for="f-length">Длина, мм (для болта/винта)</label>
          <input id="f-length" type="number" value="30" min="4" max="300" />
        </div>
      </div>

      <div class="checks">
        <label><input id="f-open" type="checkbox" checked /> Сразу открыть в SolidWorks 2024</label>
        <label><input id="f-sldprt" type="checkbox" /> Сохранить как .sldprt</label>
      </div>

      <button id="btn-fastener" class="btn">Создать крепёж</button>
    </div>

    <div id="result" class="result"></div>

    <div id="panel-refine" class="card">
      <div>
        <label for="refine-feedback">Доработка текущей модели (исправить, добавить или убрать)</label>
        <textarea id="refine-feedback" placeholder="Сначала построй модель выше, затем пиши правки. Например: Сделай толщину стенок 8 мм, добавь скругления R2 на края и увеличь отверстия до 8 мм"></textarea>
      </div>
      <button id="btn-refine" class="btn">Применить правки и обновить модель</button>
    </div>
  </div>

  <script>
    const swBadge = document.getElementById("sw-badge");
    const resultBox = document.getElementById("result");
    const refinePanel = document.getElementById("panel-refine");
    let imageB64 = null;
    let imageName = null;
    let lastState = {
      scriptPath: null,
      partName: "part",
      summary: null,
      imagePath: null,
    };

    async function checkStatus() {
      try {
        const res = await fetch("/api/status");
        const data = await res.json();
        if (data.solidworks_connected) {
          swBadge.textContent = "SolidWorks 2024: подключён";
          swBadge.className = "badge ok";
        } else {
          swBadge.textContent = "SolidWorks: не запущен (откроется при запуске)";
          swBadge.className = "badge warn";
        }
      } catch {
        swBadge.textContent = "Сервер недоступен";
        swBadge.className = "badge warn";
      }
    }
    checkStatus();

    document.querySelectorAll(".tab").forEach(tab => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
        tab.classList.add("active");
        const target = tab.dataset.tab;
        document.getElementById("panel-ai").classList.toggle("hidden", target !== "ai");
        document.getElementById("panel-fastener").classList.toggle("hidden", target !== "fastener");
      });
    });

    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    const preview = document.getElementById("preview");
    const dropHint = document.getElementById("drop-hint");
    const clearBtn = document.getElementById("clear-img");

    function loadFile(file) {
      if (!file || !file.type.startsWith("image/")) return;
      imageName = file.name;
      const reader = new FileReader();
      reader.onload = e => {
        const dataUrl = e.target.result;
        imageB64 = dataUrl.split(",")[1];
        preview.src = dataUrl;
        preview.classList.remove("hidden");
        clearBtn.classList.remove("hidden");
        dropHint.textContent = "Фото загружено: " + file.name;
      };
      reader.readAsDataURL(file);
    }

    dropzone.addEventListener("click", e => {
      if (e.target !== clearBtn) fileInput.click();
    });
    fileInput.addEventListener("change", () => loadFile(fileInput.files[0]));
    dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", e => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      loadFile(e.dataTransfer.files[0]);
    });
    clearBtn.addEventListener("click", e => {
      e.stopPropagation();
      imageB64 = null;
      imageName = null;
      fileInput.value = "";
      preview.classList.add("hidden");
      clearBtn.classList.add("hidden");
      dropHint.textContent = "Перетащи сюда фото детали (или нажми, чтобы выбрать файл)";
    });

    function showResult(ok, text) {
      resultBox.textContent = text;
      resultBox.className = "result show " + (ok ? "ok" : "err");
    }

    document.getElementById("btn-ai").addEventListener("click", async () => {
      const btn = document.getElementById("btn-ai");
      const prompt = document.getElementById("prompt").value.trim();
      if (!prompt && !imageB64) {
        showResult(false, "Загрузи фото или напиши описание детали.");
        return;
      }
      btn.disabled = true;
      showResult(true, "Генерирую 3D-модель... Это может занять 5–20 секунд.");
      try {
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            image_b64: imageB64,
            image_name: imageName,
            provider: document.getElementById("provider").value,
            open_sw: document.getElementById("ai-open").checked,
            save_sldprt: document.getElementById("ai-sldprt").checked,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || "Ошибка генерации");
        lastState = {
          scriptPath: data.script_path || null,
          partName: data.part_name || "part",
          summary: data.notes || prompt || "Деталь по фото",
          imagePath: data.uploaded_image_path || null,
        };
        refinePanel.classList.remove("hidden");
        let msg = `Готово! Режим: ${data.mode} (попыток: ${data.attempts})\nSTEP: ${data.step_path}`;
        if (data.script_path) msg += `\nКод CadQuery: ${data.script_path}`;
        if (data.sldprt_path) msg += `\nSLDPRT: ${data.sldprt_path}`;
        if (data.opened_sw) msg += `\nОткрыто в SolidWorks 2024.`;
        if (data.notes) msg += `\n\nКомментарий: ${data.notes}`;
        showResult(true, msg);
      } catch (err) {
        showResult(false, "Ошибка: " + err.message);
      } finally {
        btn.disabled = false;
      }
    });

    document.getElementById("btn-fastener").addEventListener("click", async () => {
      const btn = document.getElementById("btn-fastener");
      btn.disabled = true;
      showResult(true, "Создаю крепёж...");
      try {
        const res = await fetch("/api/fastener", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            type: document.getElementById("f-type").value,
            size: document.getElementById("f-size").value,
            length: Number(document.getElementById("f-length").value || 30),
            open_sw: document.getElementById("f-open").checked,
            save_sldprt: document.getElementById("f-sldprt").checked,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || "Ошибка создания");
        lastState = {
          scriptPath: null,
          partName: `${document.getElementById("f-type").value}_${document.getElementById("f-size").value}`,
          summary: `Крепёж ${document.getElementById("f-type").value} ${document.getElementById("f-size").value} (длина ${document.getElementById("f-length").value} мм)`,
          imagePath: null,
        };
        refinePanel.classList.remove("hidden");
        let msg = `Готово!\nSTEP: ${data.step_path}`;
        if (data.sldprt_path) msg += `\nSLDPRT: ${data.sldprt_path}`;
        if (data.opened_sw) msg += `\nОткрыто в SolidWorks 2024.`;
        showResult(true, msg);
      } catch (err) {
        showResult(false, "Ошибка: " + err.message);
      } finally {
        btn.disabled = false;
      }
    });
    document.getElementById("btn-refine").addEventListener("click", async () => {
      const btn = document.getElementById("btn-refine");
      const feedback = document.getElementById("refine-feedback").value.trim();
      if (!lastState.scriptPath && !lastState.summary) {
        showResult(false, "Сначала построй первую модель выше, а потом вноси правки.");
        return;
      }
      if (!feedback) {
        showResult(false, "Напиши, что нужно исправить или добавить.");
        return;
      }
      btn.disabled = true;
      showResult(true, "Дорабатываю модель по твоим правкам...");
      try {
        const res = await fetch("/api/refine", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            feedback,
            script_path: lastState.scriptPath,
            part_name: lastState.partName,
            previous_summary: lastState.summary,
            image_path: lastState.imagePath,
            provider: document.getElementById("provider").value,
            open_sw: document.getElementById("ai-open").checked,
            save_sldprt: document.getElementById("ai-sldprt").checked,
          }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || "Ошибка доработки");
        lastState = {
          scriptPath: data.script_path || lastState.scriptPath,
          partName: data.part_name || lastState.partName,
          summary: data.notes || feedback,
          imagePath: lastState.imagePath,
        };
        document.getElementById("refine-feedback").value = "";
        let msg = `Обновлено! Режим: ${data.mode} (попыток: ${data.attempts})\nSTEP: ${data.step_path}`;
        if (data.script_path) msg += `\nКод CadQuery: ${data.script_path}`;
        if (data.sldprt_path) msg += `\nSLDPRT: ${data.sldprt_path}`;
        if (data.opened_sw) msg += `\nОткрыто в SolidWorks 2024.`;
        if (data.notes) msg += `\n\nКомментарий: ${data.notes}`;
        showResult(true, msg);
      } catch (err) {
        showResult(false, "Ошибка: " + err.message);
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


class AutoCadHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def log_message(self, format: str, *args: object) -> None:
        return  # Keep console clean

    def do_GET(self) -> None:
        if self.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path == "/api/status":
            st = check_connection()
            self._send_json(
                HTTPStatus.OK,
                {
                    "solidworks_connected": st.connected,
                    "revision": st.revision,
                    "error": st.error,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:
        try:
            data = self._read_json()

            if self.path == "/api/fastener":
                ftype = data["type"]
                size = data["size"]
                length = float(data.get("length", 30.0))
                out_dir = ROOT_DIR / "output"
                fname = f"{ftype}_{size.upper()}x{int(length)}.step" if ftype in ("hex_bolt", "socket_screw") else f"{ftype}_{size.upper()}.step"
                step_path = generate_fastener_step(ftype, size, out_dir / fname, length=length)

                sldprt_path = None
                opened_sw = False
                if data.get("open_sw"):
                    res_sw = open_step_in_solidworks(step_path, save_sldprt=bool(data.get("save_sldprt")))
                    opened_sw = True
                    if res_sw:
                        sldprt_path = str(res_sw)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "step_path": str(step_path),
                        "sldprt_path": sldprt_path,
                        "opened_sw": opened_sw,
                    },
                )
                return

            if self.path == "/api/generate":
                img_path = None
                if data.get("image_b64"):
                    uploads = ROOT_DIR / "output" / "_uploads"
                    uploads.mkdir(parents=True, exist_ok=True)
                    ext = Path(data.get("image_name") or "photo.png").suffix or ".png"
                    img_path = uploads / f"{uuid.uuid4().hex}{ext}"
                    img_path.write_bytes(base64.b64decode(data["image_b64"]))

                outcome = generate_from_input(
                    prompt=data.get("prompt") or None,
                    image_path=img_path,
                    output_dir=ROOT_DIR / "output",
                    provider=data.get("provider") or os.getenv("AI_PROVIDER", "gemini"),
                )

                sldprt_path = None
                opened_sw = False
                if data.get("open_sw"):
                    res_sw = open_step_in_solidworks(outcome.step_path, save_sldprt=bool(data.get("save_sldprt")))
                    opened_sw = True
                    if res_sw:
                        sldprt_path = str(res_sw)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "mode": outcome.mode,
                        "part_name": outcome.part_name,
                        "attempts": outcome.attempts,
                        "step_path": str(outcome.step_path),
                        "script_path": str(outcome.script_path) if outcome.script_path else None,
                        "uploaded_image_path": str(img_path) if img_path else None,
                        "sldprt_path": sldprt_path,
                        "opened_sw": opened_sw,
                        "notes": outcome.notes,
                    },
                )
                return

            if self.path == "/api/refine":
                script_path = data.get("script_path")
                previous_code = None
                if script_path and Path(script_path).exists():
                    previous_code = Path(script_path).read_text(encoding="utf-8")

                outcome = refine_model(
                    feedback=data.get("feedback", ""),
                    previous_code=previous_code,
                    previous_summary=data.get("previous_summary"),
                    part_name=data.get("part_name") or "part",
                    image_path=data.get("image_path"),
                    output_dir=ROOT_DIR / "output",
                    provider=data.get("provider") or os.getenv("AI_PROVIDER", "gemini"),
                )

                sldprt_path = None
                opened_sw = False
                if data.get("open_sw"):
                    res_sw = open_step_in_solidworks(outcome.step_path, save_sldprt=bool(data.get("save_sldprt")))
                    opened_sw = True
                    if res_sw:
                        sldprt_path = str(res_sw)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "mode": outcome.mode,
                        "part_name": outcome.part_name,
                        "attempts": outcome.attempts,
                        "step_path": str(outcome.step_path),
                        "script_path": str(outcome.script_path) if outcome.script_path else None,
                        "sldprt_path": sldprt_path,
                        "opened_sw": opened_sw,
                        "notes": outcome.notes,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    server = ThreadingHTTPServer((HOST, PORT), AutoCadHandler)
    url = f"http://{HOST}:{PORT}"
    print(f"SolidWorks Auto-CAD Web UI запущен: {url}")
    print("Закрой это окно, чтобы остановить сервер.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
