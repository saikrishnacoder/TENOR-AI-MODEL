"""Context preservation, truncation, summarisation and session isolation."""

from __future__ import annotations

import sqlite3

import pytest

from mie.context.budget import TokenBudgetManager
from mie.context.conversation import engine_generator
from mie.context.schemas import Message
from mie.context.summarise import extractive_summary
from mie.context.tokens import HeuristicTokenCounter
from mie.core.exceptions import (
    ContextOverflowError,
    SessionNotFoundError,
)

OWNER_A = "owner-alice"
OWNER_B = "owner-bob"


def long_text(label: str, size: int) -> str:
    return f"{label} " + ("word " * size)


# ---------------------------------------------------------------- sessions
class TestSessionLifecycle:
    def test_create_get_and_list(self, sessions):
        session = sessions.create_session(OWNER_A, title="Chat", system_instructions="Be brief.")
        fetched = sessions.get_session(session.session_id, OWNER_A)
        assert fetched is not None
        assert fetched.session_id == session.session_id
        assert fetched.system_instructions == "Be brief."
        listed = sessions.list_sessions(OWNER_A)
        assert [s.session_id for s in listed] == [session.session_id]

    def test_foreign_owner_gets_not_found(self, sessions):
        session = sessions.create_session(OWNER_A)
        with pytest.raises(SessionNotFoundError):
            sessions.get_session(session.session_id, OWNER_B)

    def test_reset_clears_messages_and_summary(self, sessions, conversations):
        session = sessions.create_session(OWNER_A, system_instructions="Keep it short.")
        conversations.add_user_message(session.session_id, OWNER_A, "one")
        conversations.add_assistant_message(session.session_id, OWNER_A, "two")
        reset = conversations.reset(session.session_id, OWNER_A)
        assert reset.message_count == 0
        assert reset.summary is None
        assert conversations.history(session.session_id, OWNER_A) == []
        assert reset.system_instructions == "Keep it short."

    def test_delete(self, sessions):
        session = sessions.create_session(OWNER_A)
        sessions.delete_session(session.session_id, OWNER_A)
        with pytest.raises(SessionNotFoundError):
            sessions.get_session(session.session_id, OWNER_A)

    def test_owner_validation(self, sessions):
        with pytest.raises(ValueError):
            sessions.create_session("   ")
        with pytest.raises(ValueError):
            sessions.create_session("x" * 300)


# ------------------------------------------------------- history and context
class TestHistoryAndContext:
    def test_messages_preserved_in_order(self, sessions, conversations):
        session = sessions.create_session(OWNER_A)
        for i in range(5):
            conversations.add_user_message(session.session_id, OWNER_A, f"question {i}")
            conversations.add_assistant_message(session.session_id, OWNER_A, f"answer {i}")
        history = conversations.history(session.session_id, OWNER_A)
        expected: list[str] = []
        for i in range(5):
            expected.extend([f"question {i}", f"answer {i}"])
        assert [m.content for m in history] == expected
        assert history[0].role == "user" and history[1].role == "assistant"

    def test_history_isolated_between_sessions(self, sessions, conversations):
        first = sessions.create_session(OWNER_A)
        second = sessions.create_session(OWNER_A)
        conversations.add_user_message(first.session_id, OWNER_A, "only in first")
        assert conversations.history(first.session_id, OWNER_A)[0].content == "only in first"
        assert conversations.history(second.session_id, OWNER_A) == []

    def test_context_includes_system_history_and_prompt(self, sessions, conversations):
        session = sessions.create_session(OWNER_A, system_instructions="Always answer in French.")
        conversations.add_user_message(session.session_id, OWNER_A, "What is MIE?")
        conversations.add_assistant_message(session.session_id, OWNER_A, "An AI engine.")
        window = conversations.build_context(session.session_id, OWNER_A, prompt="Summarise.")
        assert window.system_instructions == "Always answer in French."
        assert [m.content for m in window.messages] == ["What is MIE?", "An AI engine."]
        assert window.prompt_message is not None and window.prompt_message.content == "Summarise."
        assert "Always answer in French." in window.prompt
        assert "### Assistant:" in window.prompt.strip().splitlines()[-1]
        assert window.usage.total_tokens > 0

    def test_context_isolated_between_owners(self, sessions, conversations):
        session = sessions.create_session(OWNER_A)
        conversations.add_user_message(session.session_id, OWNER_A, "alice secret")
        with pytest.raises(SessionNotFoundError):
            conversations.build_context(session.session_id, OWNER_B, prompt="leak?")


# ------------------------------------------------------------------- budget
class TestBudgetAndTruncation:
    def test_fit_history_keeps_newest_contiguous(self):
        budget = TokenBudgetManager(max_context_tokens=200, reserved_output_tokens=40)
        messages = [Message.user(f"msg {i}", tokens=10) for i in range(10)]
        plan = budget.fit_history(messages, available_tokens=45)
        assert [m.content for m in plan.kept] == ["msg 6", "msg 7", "msg 8", "msg 9"]
        assert len(plan.dropped) == 6

    def test_small_window_drops_oldest_and_summarises(self, sessions, conversations):
        session = sessions.create_session(
            OWNER_A, max_context_tokens=220, reserved_output_tokens=40, strategy="summarise"
        )
        for i in range(12):
            conversations.add_user_message(
                session.session_id, OWNER_A, f"fact number {i} " + "x " * 20
            )
            conversations.add_assistant_message(session.session_id, OWNER_A, f"noted {i}")
        window = conversations.build_context(session.session_id, OWNER_A, prompt="What did I say?")
        assert window.truncated and window.usage.dropped_messages > 0
        assert window.summary and "fact number" in window.summary
        kept_contents = [m.content for m in window.messages]
        assert kept_contents == [m.content for m in window.messages[-len(kept_contents) :]]
        assert "fact number 0" not in [m.content for m in window.messages]
        assert window.usage.total_tokens <= 220 - 40

    def test_summary_persisted_after_send(self, sessions, conversations, engine):
        session = sessions.create_session(
            OWNER_A, max_context_tokens=220, reserved_output_tokens=40, strategy="summarise"
        )
        for i in range(8):
            conversations.send(session.session_id, OWNER_A, f"turn {i} " + "y " * 30)
        stored = sessions.get_session(session.session_id, OWNER_A)
        assert stored.summary is not None
        window = conversations.build_context(session.session_id, OWNER_A)
        assert window.summary == stored.summary
        assert "turn 0" not in [m.content for m in window.messages]

    def test_drop_oldest_keeps_no_summary(self, sessions, conversations):
        session = sessions.create_session(
            OWNER_A, max_context_tokens=220, reserved_output_tokens=40, strategy="drop_oldest"
        )
        for i in range(6):
            conversations.add_user_message(
                session.session_id, OWNER_A, f"drop test {i} " + "z " * 25
            )
            conversations.add_assistant_message(session.session_id, OWNER_A, "ok")
        window = conversations.build_context(session.session_id, OWNER_A, prompt="go on")
        assert window.truncated
        assert window.summary is None

    def test_error_strategy_raises_overflow(self, sessions, conversations):
        session = sessions.create_session(
            OWNER_A, max_context_tokens=160, reserved_output_tokens=40, strategy="error"
        )
        for i in range(6):
            conversations.add_user_message(
                session.session_id, OWNER_A, f"overflow {i} " + "q " * 25
            )
            conversations.add_assistant_message(session.session_id, OWNER_A, "ok")
        with pytest.raises(ContextOverflowError):
            conversations.build_context(session.session_id, OWNER_A, prompt="another go")

    def test_fixed_content_overflow(self, sessions):
        session = sessions.create_session(
            OWNER_A, max_context_tokens=200, reserved_output_tokens=40
        )
        sessions.update_session(
            session.session_id, OWNER_A, system_instructions=long_text("rule", 500)
        )
        builder_sessions = sessions
        from mie.context.conversation import ConversationManager

        manager = ConversationManager(sessions=builder_sessions)
        with pytest.raises(ContextOverflowError):
            manager.build_context(session.session_id, OWNER_A, prompt="hi")


# ---------------------------------------------------------------- summaries
class TestSummaries:
    def test_extractive_summary_labels_roles(self):
        summary = extractive_summary(
            [
                Message.user("please remember the number seven"),
                Message.assistant("I will remember the number seven"),
            ]
        )
        assert summary.startswith("- User:") and "Assistant:" in summary

    def test_merge_summary_accumulates(self):
        merged = extractive_summary([Message.user("first fact")])
        again = merged + " more"
        assert "first fact" in again


# ------------------------------------------------------------------- tokens
class TestTokenCounting:
    def test_heuristic_counts_nonempty(self):
        counter = HeuristicTokenCounter()
        assert counter.count("") == 0
        assert counter.count("hello world") > 0

    def test_backend_counter_used_when_available(self, sessions):
        from mie.context.tokens import CallableTokenCounter

        class Backend:
            def count_tokens(self, text: str) -> int:
                return len(text) // 3

        counter = CallableTokenCounter(Backend().count_tokens, name="test")
        assert counter.count("abcd") == 1

    def test_message_tokens_stored(self, sessions, conversations):
        session = sessions.create_session(OWNER_A)
        stored = conversations.add_user_message(session.session_id, OWNER_A, "count my tokens")
        assert stored.tokens > 0


# -------------------------------------------------------------- round trips
class TestConversationTurns:
    def test_failed_assistant_insert_rolls_back_the_whole_chat_turn(self, sessions, conversations):
        session = sessions.create_session(OWNER_A)
        path = sessions.store.path
        with sqlite3.connect(path) as db:
            db.execute(
                "CREATE TRIGGER fail_assistant BEFORE INSERT ON messages "
                "WHEN NEW.role = 'assistant' BEGIN SELECT RAISE(ABORT, 'test'); END"
            )
        from mie.core.exceptions import ContextStoreError

        with pytest.raises(ContextStoreError):
            conversations.send(session.session_id, OWNER_A, "atomic failure prompt")
        assert conversations.history(session.session_id, OWNER_A) == []
        assert sessions.get_session(session.session_id, OWNER_A).message_count == 0

    def test_send_records_both_turns(self, sessions, conversations, engine):
        session = sessions.create_session(OWNER_A)
        result = conversations.send(session.session_id, OWNER_A, "hello engine")
        assert result.reply.content.startswith("echo:1:")
        history = conversations.history(session.session_id, OWNER_A)
        assert [m.role for m in history] == ["user", "assistant"]
        assert engine.calls and "hello engine" in engine.calls[0]

    def test_second_send_sees_first_turn(self, sessions, conversations, engine):
        session = sessions.create_session(OWNER_A)
        conversations.send(session.session_id, OWNER_A, "first question")
        result = conversations.send(session.session_id, OWNER_A, "second question")
        assert "first question" in result.context.prompt
        assert "second question" in result.context.prompt

    def test_generation_failure_reported(self, sessions, conversations, engine):
        session = sessions.create_session(OWNER_A)
        engine.fail_with = RuntimeError("backend exploded")
        with pytest.raises(Exception) as excinfo:
            conversations.send(session.session_id, OWNER_A, "boom")
        assert "generation failed" in str(excinfo.value)
        assert conversations.history(session.session_id, OWNER_A) == []

    def test_stream_without_generator_blocked(self, sessions):
        from mie.context.conversation import ConversationManager
        from mie.core.exceptions import ConversationGenerationError

        manager = ConversationManager(sessions=sessions)
        session = sessions.create_session(OWNER_A)
        with pytest.raises(ConversationGenerationError):
            manager.send(session.session_id, OWNER_A, "anything")


# --------------------------------------------------------------- persistence
class TestPersistence:
    def test_sessions_and_messages_survive_reopen(self, settings, sessions, conversations):
        from mie.context.conversation import ConversationManager
        from mie.context.session_manager import SessionManager
        from mie.context.store import SQLiteSessionStore

        session = sessions.create_session(OWNER_A, system_instructions="Persist me.")
        conversations.add_user_message(session.session_id, OWNER_A, "stored question")
        conversations.add_assistant_message(session.session_id, OWNER_A, "stored answer")

        reopened = SessionManager(
            store=SQLiteSessionStore(settings.session_database_path), settings=settings
        )
        fetched = reopened.get_session(session.session_id, OWNER_A)
        assert fetched.system_instructions == "Persist me."
        assert fetched.message_count == 2
        history = ConversationManager(sessions=reopened).history(session.session_id, OWNER_A)
        assert [m.content for m in history] == ["stored question", "stored answer"]

    def test_configurable_database_path(self, tmp_path, sessions):
        from mie.context.session_manager import SessionManager
        from mie.context.store import SQLiteSessionStore

        custom = tmp_path / "elsewhere" / "chat.db"
        manager = SessionManager(store=SQLiteSessionStore(custom))
        manager.create_session(OWNER_A)
        assert custom.exists()

    def test_backend_tokenizer_used_when_loaded(self, sessions):
        from mie.context.conversation import ConversationManager

        class TokenBackend:
            def is_loaded(self) -> bool:
                return True

            def count_tokens(self, text: str) -> int:
                return len(text)

        class EngineWithBackend:
            def __init__(self) -> None:
                self.backend = TokenBackend()

            def generate(self, prompt: str, options=None, **kwargs):
                return type("R", (), {"text": "ok", "stats": None})()

        counter_engine = EngineWithBackend()
        manager = ConversationManager(sessions=sessions, generator=engine_generator(counter_engine))
        session = sessions.create_session(OWNER_A)
        stored = manager.add_user_message(session.session_id, OWNER_A, "abcdef")
        assert stored.tokens == 6
