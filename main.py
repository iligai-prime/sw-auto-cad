"""CLI entry point for SolidWorks Auto-CAD."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).parent / "src"))

from sw_auto_cad.ai_engine import generate_from_input
from sw_auto_cad.fasteners import generate_fastener_step
from sw_auto_cad.sw_bridge import check_connection, open_step_in_solidworks


def cmd_check(_args: argparse.Namespace) -> int:
    status = check_connection()
    if status.connected:
        print(f"[OK] SolidWorks подключён (версия: {status.revision or 'неизвестно'})")
        if status.active_doc:
            print(f"     Открытый документ: {status.active_doc}")
    else:
        print(f"[WARN] SolidWorks не отвечает: {status.error}")

    has_gemini = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    has_openrouter = bool(os.getenv("OPENROUTER_API_KEY"))
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    print(f"[CFG] GEMINI_API_KEY: {'задан' if has_gemini else 'не задан'}")
    print(f"[CFG] OPENROUTER_API_KEY: {'задан' if has_openrouter else 'не задан'}")
    print(f"[CFG] OLLAMA_BASE_URL: {ollama_url}")
    print(f"[CFG] OPENAI_API_KEY: {'задан' if has_openai else 'не задан'}")
    return 0


def cmd_fastener(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    if args.type in ("hex_bolt", "socket_screw"):
        filename = f"{args.type}_{args.size.upper()}x{int(args.length)}.step"
    else:
        filename = f"{args.type}_{args.size.upper()}.step"

    step_path = generate_fastener_step(
        fastener_type=args.type,
        size=args.size,
        output_path=out_dir / filename,
        length=args.length,
    )
    print(f"[OK] STEP создан: {step_path}")

    if args.open:
        sldprt = open_step_in_solidworks(step_path, save_sldprt=args.save_sldprt)
        print("[OK] Открыто в SolidWorks 2024")
        if sldprt:
            print(f"[OK] Сохранено в SLDPRT: {sldprt}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    provider = args.provider or os.getenv("AI_PROVIDER", "gemini")
    outcome = generate_from_input(
        prompt=args.prompt,
        image_path=args.image,
        output_dir=args.output_dir,
        provider=provider,
        model_name=args.model,
        max_retries=args.retries,
    )
    print(f"[OK] Режим: {outcome.mode} (попыток: {outcome.attempts})")
    print(f"[OK] STEP создан: {outcome.step_path}")
    if outcome.script_path:
        print(f"[OK] Скрипт CadQuery: {outcome.script_path}")
    if outcome.notes:
        print(f"[INFO] {outcome.notes}")

    if args.open:
        sldprt = open_step_in_solidworks(outcome.step_path, save_sldprt=args.save_sldprt)
        print("[OK] Открыто в SolidWorks 2024")
        if sldprt:
            print(f"[OK] Сохранено в SLDPRT: {sldprt}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sw-auto-cad",
        description="Генератор 3D STEP-моделей по фото и описанию с открытием в SolidWorks 2024.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Проверить связь с SolidWorks 2024 и настройки AI")
    p_check.set_defaults(func=cmd_check)

    p_fast = sub.add_parser("fastener", help="Быстро создать стандартный крепёж (0 токенов)")
    p_fast.add_argument(
        "--type",
        required=True,
        choices=["hex_nut", "hex_bolt", "socket_screw", "washer"],
        help="Тип крепежа",
    )
    p_fast.add_argument("--size", required=True, help="Размер (M3..M24, например M10)")
    p_fast.add_argument("--length", type=float, default=30.0, help="Длина болта/винта в мм")
    p_fast.add_argument("--output-dir", default="output", help="Папка для сохранения")
    p_fast.add_argument("--open", action="store_true", help="Сразу открыть в SolidWorks 2024")
    p_fast.add_argument("--save-sldprt", action="store_true", help="Сохранить как .sldprt рядом со STEP")
    p_fast.set_defaults(func=cmd_fastener)

    p_gen = sub.add_parser("generate", help="Сгенерировать деталь по фото и/или описанию через AI")
    p_gen.add_argument("--prompt", "-p", help="Текстовое описание детали")
    p_gen.add_argument("--image", "-i", help="Путь к фото детали")
    p_gen.add_argument(
        "--provider",
        choices=["gemini", "openrouter", "ollama", "openai"],
        help="AI-провайдер (по умолчанию из AI_PROVIDER или gemini)",
    )
    p_gen.add_argument("--model", help="Переопределить имя модели")
    p_gen.add_argument("--output-dir", default="output", help="Папка для сохранения")
    p_gen.add_argument("--retries", type=int, default=3, help="Число попыток самоисправления")
    p_gen.add_argument("--open", action="store_true", help="Сразу открыть в SolidWorks 2024")
    p_gen.add_argument("--save-sldprt", action="store_true", help="Сохранить как .sldprt рядом со STEP")
    p_gen.set_defaults(func=cmd_generate)

    return parser


def main() -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
