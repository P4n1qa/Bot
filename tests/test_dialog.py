from datetime import datetime

U = "u1"


def book(manager, teacher="79", topic="курсова", user=U):
    offer = manager.handle_action(user, f"consult:{teacher}")
    manager.handle_action(user, offer.buttons[0][1])
    manager.handle_text(user, topic)
    return manager.handle_action(user, "confirm:yes", "Юрій")


def test_schedule_asks_group_then_answers_original_question(manager):
    first = manager.handle_text(U, "які пари завтра")
    assert first.sources == ["schedule:ask_group"]
    assert manager.handle_action(U, "group:Кнм-26-1").sources == ["schedule:2026-12-23"]


def test_schedule_respects_week_parity(manager):
    manager.handle_action(U, "group:Кнм-26-1")
    even = manager.handle_text(U, "розклад на 23.12.2026").text  # 16-й тиждень
    odd = manager.handle_text(U, "розклад на 16.12.2026").text  # 15-й тиждень
    assert "Методологія" in even and "Методологія" not in odd


def test_schedule_warns_outside_teaching_period(manager):
    manager.handle_action(U, "group:Кнм-26-1")
    assert "не навчальний день" in manager.handle_text(U, "розклад на понеділок").text


def test_context_keeps_topic(manager):
    manager.handle_text(U, "пошта Сугоняк")
    assert manager.handle_text(U, "а Коротун?").sources == ["teacher:60"]


def test_users_do_not_share_state(manager):
    manager.handle_action("a", "group:КН-24-1")
    assert manager.handle_text("b", "розклад на завтра").sources == ["schedule:ask_group"]


def test_booking_is_saved_listed_and_cancelled(manager):
    reply = book(manager)
    assert reply.booking_id is not None
    listed = manager.my_bookings(U)
    assert "курсова" in listed.text
    manager.handle_action(U, listed.buttons[0][1])
    assert "немає" in manager.my_bookings(U).text


def test_duplicate_booking_is_refused_but_allowed_after_cancel(manager):
    first = book(manager)
    assert book(manager).sources == ["consultation:duplicate"]
    manager.handle_action(U, f"unbook:{first.booking_id}")
    assert book(manager).booking_id is not None


def test_foreign_booking_cannot_be_cancelled(manager):
    reply = book(manager)
    manager.handle_action("intruder", f"unbook:{reply.booking_id}")
    assert len(manager.storage.bookings(U)) == 1


def test_topic_step_accepts_text_that_looks_like_another_intent(manager):
    offer = manager.handle_action(U, "consult:79")
    manager.handle_action(U, offer.buttons[0][1])
    assert manager.handle_text(U, "розклад сесії").sources == ["consultation:confirm"]


def test_slots_are_in_future_and_skip_holidays(manager):
    slots = manager.free_slots("79", 20)
    assert slots
    assert all(d >= "2026-12-22" and not "2026-12-28" <= d <= "2027-01-10" for d, _ in slots)
    manager.clock = lambda: datetime(2026, 12, 24, 13, 30)  # четвер, після прийомної години
    assert ("2026-12-24", "13:00") not in manager.free_slots("79", 20)


def test_invalid_and_stale_buttons_are_safe(manager):
    for payload in ["", "nope", "slot:79:2020-01-01:13:00", "slot:x", "confirm:yes", "group:ХХ", "article:Z9",
                    "unbook:abc", "consult:0", "intent:zzz", "day:bad"]:
        assert manager.handle_action(U, payload).intent == "expired", payload


def test_unknown_request_gets_menu(manager):
    reply = manager.handle_text(U, "як приготувати борщ")
    assert reply.intent == "unknown" and reply.buttons


def test_empty_and_symbol_only_text(manager):
    for text in ["", "???", "😀", "a" * 5000]:
        assert manager.handle_text(U, text).text


def test_every_button_payload_fits_telegram_limit(manager):
    replies = [manager.handle_action(U, f"intent:{i}") for i in
               ("schedule", "news", "contacts", "documents", "consultation", "session", "admission", "help")]
    replies.append(manager.handle_action(U, "consult:79"))
    assert all(len(p.encode()) <= 64 for r in replies for _, p in r.buttons)


def test_log_hides_user_and_counts_unknown(manager):
    manager.handle_text("tg:123:456", "як приготувати борщ")
    row = manager.storage.db.execute("SELECT * FROM request_log").fetchone()
    assert "456" not in row["user_hash"] and row["intent"] == "unknown"
    assert manager.storage.stats()["unknown"] == 1
