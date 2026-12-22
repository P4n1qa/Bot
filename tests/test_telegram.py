"""Перевірка адаптера: справжні об'єкти aiogram, підмінено лише мережевий сеанс."""
from datetime import datetime, timezone

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User

from app.config import Settings
from app.telegram_bot import create_dispatcher, split_text

DATE = datetime(2026, 12, 22, tzinfo=timezone.utc)
CHAT, PERSON = Chat(id=5, type="private"), User(id=7, is_bot=False, first_name="Юрій")


class RecordingSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.requests = []

    async def close(self):
        pass

    async def stream_content(self, *args, **kwargs):
        yield b""

    async def make_request(self, bot, method, timeout=None):
        self.requests.append(method)
        return True if isinstance(method, AnswerCallbackQuery) else Message(message_id=1, date=DATE, chat=CHAT)


@pytest.fixture
def telegram(manager):
    session = RecordingSession()
    bot = Bot("1:TEST", session=session)
    dispatcher = create_dispatcher(manager, Settings(admin_chat_id="99"))
    counter = iter(range(1, 1000))

    async def text(value, **extra):
        message = Message(message_id=1, date=DATE, chat=CHAT, from_user=PERSON, text=value, **extra)
        await dispatcher.feed_update(bot, Update(update_id=next(counter), message=message))

    async def press(payload):
        query = CallbackQuery(id="1", from_user=PERSON, chat_instance="1", data=payload,
                              message=Message(message_id=1, date=DATE, chat=CHAT))
        await dispatcher.feed_update(bot, Update(update_id=next(counter), callback_query=query))

    sent = lambda: [r for r in session.requests if isinstance(r, SendMessage)]
    return text, press, sent, session


async def test_start_and_question(telegram):
    text, _, sent, _ = telegram
    await text("/start")
    await text("пошта Сугоняк")
    assert "Вітаю" in sent()[0].text
    assert "org_sii@ztu.edu.ua" in sent()[1].text


async def test_booking_through_buttons_notifies_admin(telegram):
    text, press, sent, session = telegram
    await press("consult:79")
    await press(sent()[-1].reply_markup.inline_keyboard[0][0].callback_data)
    await text("курсова")
    await press("confirm:yes")
    assert sent()[-1].chat_id == "99" and "Юрій" in sent()[-1].text
    assert sum(isinstance(r, AnswerCallbackQuery) for r in session.requests) == 3


async def test_non_text_and_admin_only_command(telegram):
    text, _, sent, _ = telegram
    await text(None)
    await text("/stats")
    assert "текстові" in sent()[0].text
    assert "адміністратору" in sent()[1].text


async def test_error_is_reported_to_user(telegram, manager, monkeypatch):
    text, _, sent, _ = telegram
    monkeypatch.setattr(manager, "handle_text", lambda *a: 1 / 0)
    await text("привіт")
    assert "технічна помилка" in sent()[0].text


def test_split_text_keeps_all_content():
    text = "\n".join(["рядок " * 20] * 100)
    parts = split_text(text, 500)
    assert all(len(p) <= 500 for p in parts)
    assert "\n".join(parts) == text
