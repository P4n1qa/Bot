"""Адаптер Telegram: приймає оновлення через long polling і передає їх діалоговому менеджеру."""
from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher, F
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import BotCommand, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Message

from .config import Settings
from .dialog import DialogManager, Reply
from .factory import build_manager
from .news import fetch_feed

log = logging.getLogger("department_bot")
MESSAGE_LIMIT = 4096


def keyboard(reply: Reply) -> InlineKeyboardMarkup | None:
    if not reply.buttons:
        return None
    # Довгі підписи займають цілий рядок, короткі розміщуються по два.
    width = 1 if any(len(label) > 20 for label, _ in reply.buttons) else 2
    items = [InlineKeyboardButton(text=label, callback_data=payload) for label, payload in reply.buttons]
    return InlineKeyboardMarkup(inline_keyboard=[items[i:i + width] for i in range(0, len(items), width)])


def split_text(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Ділить довгу відповідь на частини, за можливості між рядками."""
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        cut = cut if cut > 0 else limit
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return [*parts, text]


async def send(message: Message, reply: Reply) -> None:
    *head, last = split_text(reply.text)
    options = LinkPreviewOptions(is_disabled=True)
    for part in head:
        await message.answer(part, link_preview_options=options)
    await message.answer(last, reply_markup=keyboard(reply), link_preview_options=options)


def user_key(chat_id: int, user_id: int) -> str:
    return f"tg:{chat_id}:{user_id}"


def create_dispatcher(manager: DialogManager, settings: Settings) -> Dispatcher:
    dispatcher = Dispatcher()

    async def notify_admin(bot: Bot, reply: Reply, name: str) -> None:
        if reply.booking_id is None or not settings.admin_chat_id:
            return
        try:
            await bot.send_message(settings.admin_chat_id, f"Новий запис на консультацію від {name}.\n{reply.text}")
        except TelegramAPIError:
            log.exception("Не вдалося сповістити адміністратора")

    @dispatcher.message(CommandStart())
    async def start(message: Message) -> None:
        await send(message, manager.handle_text(user_key(message.chat.id, message.from_user.id), "привіт"))

    @dispatcher.message(Command("help"))
    async def help_command(message: Message) -> None:
        await send(message, manager.handle_action(user_key(message.chat.id, message.from_user.id), "intent:help"))

    @dispatcher.message(Command("group"))
    async def group_command(message: Message) -> None:
        await send(message, manager.ask_group())

    @dispatcher.message(Command("my"))
    async def my_command(message: Message) -> None:
        await send(message, manager.my_bookings(user_key(message.chat.id, message.from_user.id)))

    @dispatcher.message(Command("cancel"))
    async def cancel_command(message: Message) -> None:
        await send(message, manager.cancel_flow(user_key(message.chat.id, message.from_user.id)))

    @dispatcher.message(Command("stats"))
    async def stats_command(message: Message) -> None:
        if not settings.admin_chat_id or str(message.chat.id) != settings.admin_chat_id:
            await send(message, Reply("Команда доступна лише адміністратору."))
            return
        stats = manager.storage.stats()
        top = "\n".join(f"• {intent}: {count}" for intent, count in stats["top"])
        await send(message, Reply(
            f"Запитів: {stats['total']}\nНерозпізнаних: {stats['unknown']}\n"
            f"Середній час обробки: {stats['latency_ms']:.1f} мс\n{top}"
        ))

    @dispatcher.message(F.text)
    async def text_message(message: Message, bot: Bot) -> None:
        name = message.from_user.full_name
        reply = manager.handle_text(user_key(message.chat.id, message.from_user.id), message.text, name)
        await send(message, reply)
        await notify_admin(bot, reply, name)

    @dispatcher.message()
    async def other_message(message: Message) -> None:
        await send(message, Reply("Поки що я розумію лише текстові повідомлення. Напишіть запит словами."))

    @dispatcher.callback_query(F.data)
    async def button(query: CallbackQuery, bot: Bot) -> None:
        await query.answer()
        if not isinstance(query.message, Message):
            return
        name = query.from_user.full_name
        reply = manager.handle_action(user_key(query.message.chat.id, query.from_user.id), query.data, name)
        await send(query.message, reply)
        await notify_admin(bot, reply, name)

    @dispatcher.errors()
    async def on_error(event) -> bool:
        log.error("Помилка обробки оновлення", exc_info=event.exception)
        message = event.update.message or (event.update.callback_query and event.update.callback_query.message)
        if isinstance(message, Message):
            try:
                await message.answer("Сталася технічна помилка. Спробуйте ще раз за хвилину.")
            except TelegramAPIError:
                log.exception("Не вдалося повідомити користувача про помилку")
        return True

    return dispatcher


async def refresh_news(manager: DialogManager, settings: Settings) -> None:
    """Періодично оновлює новини; у разі збою лишаються збережені раніше."""
    while True:
        try:
            items = await asyncio.to_thread(fetch_feed, settings.news_feed_url)
            log.info("Оновлено новин: %d", manager.storage.upsert_news(items))
        except Exception:  # мережа або зміна формату стрічки не повинні зупиняти бота
            log.exception("Не вдалося оновити новини")
        await asyncio.sleep(settings.news_refresh_minutes * 60)


async def run() -> None:
    settings = Settings()
    if not settings.bot_token:
        raise SystemExit("Не задано BOT_TOKEN. Скопіюйте .env.example у .env і впишіть токен від @BotFather.")
    manager = build_manager(settings)
    dispatcher = create_dispatcher(manager, settings)
    async with Bot(settings.bot_token) as bot:
        await bot.set_my_commands([
            BotCommand(command="start", description="Почати"),
            BotCommand(command="help", description="Що вміє бот"),
            BotCommand(command="group", description="Змінити групу"),
            BotCommand(command="my", description="Мої записи"),
            BotCommand(command="cancel", description="Скасувати дію"),
        ])
        news_task = asyncio.create_task(refresh_news(manager, settings))
        try:
            await dispatcher.start_polling(bot)
        finally:
            news_task.cancel()
            manager.storage.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run())


if __name__ == "__main__":
    main()
