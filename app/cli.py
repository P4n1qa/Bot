"""Консольний режим: та сама логіка бота без Telegram і токена."""
from __future__ import annotations

import sys

from .config import Settings
from .factory import build_manager

USER = "console:local"


def main() -> None:
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    manager = build_manager(Settings())
    print("Бот кафедри (консольний режим). Введіть запит, номер кнопки або «вихід».")
    buttons: list[tuple[str, str]] = []
    while True:
        try:
            text = input("\nВи: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"вихід", "exit", "quit"}:
            break
        if not text:
            continue
        if text.isdigit() and 1 <= int(text) <= len(buttons):
            reply = manager.handle_action(USER, buttons[int(text) - 1][1], "Консоль")
        else:
            reply = manager.handle_text(USER, text, "Консоль")
        buttons = reply.buttons
        print(f"\nБот [{reply.intent}, {reply.confidence:.2f}]:\n{reply.text}")
        for number, (label, _) in enumerate(buttons, 1):
            print(f"  [{number}] {label}")


if __name__ == "__main__":
    main()
