"""Persistent memory engine: retrieval accuracy, isolation, updates and deletion."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mie.core.exceptions import (
    MemoryDisabledError,
    MemoryLimitError,
    MemoryNotFoundError,
)
from mie.memory import (
    JudgedQuery,
    MemoryManager,
    MemoryRetriever,
    MemorySummarizer,
    RankingWeights,
    SQLiteMemoryStore,
    evaluate_retriever,
    ndcg_at_k,
    recall_at_k,
)


def _ids(result) -> list[str]:
    return [hit.memory.id for hit in result.hits]


# --------------------------------------------------------------------- creation
class TestCreateAndPersist:
    def test_all_six_categories_store_and_read_back(self, manager: MemoryManager, clock):
        records = {
            "short_term": manager.remember(
                "alice", "User asked about SQLite", category="short_term", session_id="s1"
            ),
            "long_term": manager.remember("alice", "Alice lives in Jaipur", category="long_term"),
            "preference": manager.remember("alice", "Prefers dark mode", category="preference"),
            "project": manager.remember("alice", "Apollo ships in March", category="project"),
            "knowledge": manager.remember("alice", "SQLite is embedded", category="knowledge"),
            "summary": manager.remember(
                "alice", "Session covered SQLite", category="summary", session_id="s1"
            ),
        }
        assert len(records) == 6
        assert len({r.id for r in records.values()}) == 6
        for category, record in records.items():
            assert record.category == category
            assert record.owner_id == "alice"
            assert record.id.startswith("mem_")
            assert manager.get("alice", record.id) == record

    def test_short_term_and_summary_require_session_id(self, manager: MemoryManager):
        for category in ("short_term", "summary"):
            with pytest.raises(ValueError, match="requires a session_id"):
                manager.remember("alice", "orphan memory", category=category)

    def test_validation_rejects_bad_input(self, manager: MemoryManager):
        with pytest.raises(ValueError):
            manager.remember("  ", "content")
        with pytest.raises(ValueError):
            manager.remember("alice", "   ")
        with pytest.raises(ValueError):
            manager.remember("alice", "")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            manager.remember("alice", "x", category="unknown")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            manager.remember("alice", "x", importance=1.5)
        with pytest.raises(ValueError):
            manager.remember("alice", "x", tags=[""])

    def test_default_expiry_policy_per_category(self, manager: MemoryManager, clock):
        short = manager.remember("alice", "short", category="short_term", session_id="s1")
        long = manager.remember("alice", "long", category="long_term")
        assert short.expires_at == clock.now + timedelta(hours=24)
        assert long.expires_at is None

    def test_persistence_across_reopen(self, mem_store, manager, clock, tmp_path: Path):
        record = manager.remember(
            "alice",
            "Alice prefers Python",
            category="preference",
            tags=["language"],
            metadata={"origin": "explicit"},
        )
        manager.update_settings(
            "alice", long_term_ttl_hours=12.0, disabled_categories=["knowledge"]
        )

        reopened = MemoryManager(SQLiteMemoryStore(mem_store.path), clock=clock)
        loaded = reopened.get("alice", record.id)
        assert loaded.id == record.id
        assert loaded.content == "Alice prefers Python"
        assert loaded.tags == ["language"]
        assert loaded.metadata == {"origin": "explicit"}
        assert loaded.created_at == record.created_at
        settings = reopened.settings("alice")
        assert settings.long_term_ttl_hours == 12.0
        assert settings.disabled_categories == ["knowledge"]
        assert _ids(reopened.retrieve("alice", "Python preference")) == [record.id]

    def test_list_filters_and_pagination(self, manager: MemoryManager):
        a = manager.remember("alice", "alpha one", category="project", tags=["x"])
        b = manager.remember("alice", "beta two", category="project", tags=["x", "y"])
        c = manager.remember(
            "alice", "gamma three", category="short_term", session_id="s1", tags=["y"]
        )
        assert {r.id for r in manager.list_memories("alice", category="project")} == {a.id, b.id}
        assert {r.id for r in manager.list_memories("alice", session_id="s1")} == {c.id}
        assert {r.id for r in manager.list_memories("alice", tag="y")} == {b.id, c.id}
        assert {r.id for r in manager.list_memories("alice", category="project", tag="y")} == {b.id}
        page = manager.list_memories("alice", category="project", limit=1, offset=1)
        assert len(page) == 1

    def test_get_missing_raises(self, manager: MemoryManager):
        with pytest.raises(MemoryNotFoundError):
            manager.get("alice", "mem_doesnotexist")


# --------------------------------------------------------------------- isolation
class TestIsolation:
    def test_users_never_see_each_others_memories(self, manager: MemoryManager):
        secret = manager.remember("alice", "The pineapple vault code is 4411", category="knowledge")
        manager.remember("bob", "Bob likes bicycles", category="preference")

        result = manager.retrieve("bob", "pineapple vault code")
        assert result.found is False
        assert result.hits == []
        assert secret.id not in _ids(manager.retrieve("bob", ""))

        with pytest.raises(MemoryNotFoundError):
            manager.get("bob", secret.id)
        with pytest.raises(MemoryNotFoundError):
            manager.update("bob", secret.id, content="hijacked")
        with pytest.raises(MemoryNotFoundError):
            manager.forget("bob", secret.id)

        assert manager.forget_many("bob", category="knowledge") == 0
        assert manager.get("alice", secret.id).content == "The pineapple vault code is 4411"
        assert manager.stats("bob").total == 1
        assert manager.stats("alice").total == 1

    def test_settings_are_per_owner(self, manager: MemoryManager):
        alice_mem = manager.remember("alice", "Alice memory")
        manager.update_settings("bob", enabled=False)
        assert manager.settings("alice").enabled is True
        assert _ids(manager.retrieve("alice", "Alice memory")) == [alice_mem.id]

    def test_session_scoped_memories_do_not_leak_between_sessions(self, manager: MemoryManager):
        short = manager.remember(
            "alice", "short term zebra note", category="short_term", session_id="s1"
        )
        tied = manager.remember("alice", "project zebra plan", category="project", session_id="s1")
        summary = manager.remember(
            "alice", "summary zebra recap", category="summary", session_id="s1"
        )
        global_mem = manager.remember("alice", "long term zebra fact", category="long_term")

        in_s1 = manager.retrieve("alice", "zebra", session_id="s1")
        assert set(_ids(in_s1)) >= {short.id, tied.id, summary.id, global_mem.id}

        in_s2 = manager.retrieve("alice", "zebra", session_id="s2")
        assert _ids(in_s2) == [global_mem.id]

        no_session = manager.retrieve("alice", "zebra")
        assert _ids(no_session) == [global_mem.id]

        for result in (in_s1, in_s2, no_session):
            assert all(hit.memory.owner_id == "alice" for hit in result.hits)

    def test_session_scoped_records_not_visible_to_other_owner_even_same_session_id(
        self, manager: MemoryManager
    ):
        alice = manager.remember(
            "alice", "alice secret short note", category="short_term", session_id="shared-name"
        )
        result = manager.retrieve("bob", "alice secret short", session_id="shared-name")
        assert result.found is False
        assert alice.id not in _ids(result)

    def test_isolation_survives_reopen(self, mem_store, clock):
        first = MemoryManager(SQLiteMemoryStore(mem_store.path), clock=clock)
        alice = first.remember("alice", "alice persistent pineapple")
        second = MemoryManager(SQLiteMemoryStore(mem_store.path), clock=clock)
        assert second.retrieve("bob", "pineapple").found is False
        assert _ids(second.retrieve("alice", "pineapple")) == [alice.id]


# --------------------------------------------------------------------- retrieval
class TestRetrievalAccuracy:
    @pytest.fixture
    def corpus(self, manager: MemoryManager) -> dict[str, str]:
        m = manager
        return {
            "dark": m.remember(
                "alice", "I prefer dark mode in every editor", category="preference"
            ).id,
            "metric": m.remember(
                "alice", "Use metric units for all measurements", category="preference"
            ).id,
            "apollo": m.remember(
                "alice", "Project Apollo launch deadline is March fifteenth", category="project"
            ).id,
            "borealis": m.remember(
                "alice", "Project Borealis budget is forty thousand dollars", category="project"
            ).id,
            "postgres": m.remember(
                "alice", "PostgreSQL uses MVCC for concurrent transactions", category="knowledge"
            ).id,
            "sqlite": m.remember(
                "alice", "SQLite stores the entire database in a single file", category="knowledge"
            ).id,
            "jaipur": m.remember("alice", "Alice's home city is Jaipur", category="long_term").id,
            "report": m.remember(
                "alice",
                "The quarterly report must be emailed to the finance team",
                category="long_term",
            ).id,
            "fastapi": m.remember(
                "alice",
                "We decided to use FastAPI for the memory service endpoints",
                category="short_term",
                session_id="s1",
            ).id,
            "pagination": m.remember(
                "alice",
                "The client asked for pagination on the memory list endpoint",
                category="short_term",
                session_id="s1",
            ).id,
            "staging": m.remember(
                "alice",
                "Temporary note: deploy the staging build on Friday",
                category="long_term",
                session_id="s1",
            ).id,
        }

    def test_judged_query_set_meets_relevance_threshold(self, manager, corpus):
        judged = [
            JudgedQuery(query="dark mode editor preference", relevant={corpus["dark"]: 2}),
            JudgedQuery(query="launch deadline Apollo", relevant={corpus["apollo"]: 2}),
            JudgedQuery(query="Borealis budget", relevant={corpus["borealis"]: 2}),
            JudgedQuery(query="PostgreSQL MVCC transactions", relevant={corpus["postgres"]: 2}),
            JudgedQuery(query="SQLite single file", relevant={corpus["sqlite"]: 2}),
            JudgedQuery(query="home city Jaipur", relevant={corpus["jaipur"]: 2}),
            JudgedQuery(query="quarterly report finance", relevant={corpus["report"]: 2}),
            JudgedQuery(
                query="FastAPI memory service endpoints",
                relevant={corpus["fastapi"]: 2},
                session_id="s1",
            ),
            JudgedQuery(
                query="pagination list endpoint",
                relevant={corpus["pagination"]: 2},
                session_id="s1",
            ),
            JudgedQuery(
                query="staging build Friday deploy",
                relevant={corpus["staging"]: 2},
                session_id="s1",
            ),
        ]
        report = evaluate_retriever(manager.retriever, "alice", judged, k=3)
        assert report.query_count == len(judged)
        assert report.mean_recall_at_k == 1.0
        assert report.mean_ndcg_at_k >= 0.95
        for row in report.queries:
            assert row.recall_at_k == 1.0, row

    def test_ranking_improvement_is_measured_before_and_after(self, mem_store, clock):
        clock.now = datetime(2026, 1, 10, 12, 0, tzinfo=UTC) - timedelta(days=100)
        manager = MemoryManager(mem_store, clock=clock)
        old = manager.remember("carol", "Nebula telescope calibration guide")
        clock.advance(days=98)
        newer = manager.remember("carol", "Telescope maintenance schedule")
        judged = [JudgedQuery(query="nebula telescope calibration", relevant={old.id: 2})]

        recency_only = MemoryRetriever(
            mem_store,
            clock=clock,
            weights=RankingWeights(
                lexical_weight=0.0,
                phrase_weight=0.0,
                recency_weight=1.0,
                importance_weight=0.0,
                access_weight=0.0,
                category_weight=0.0,
                pinned_weight=0.0,
            ),
        )
        before = evaluate_retriever(recency_only, "carol", judged, k=1)
        after = evaluate_retriever(manager.retriever, "carol", judged, k=1)
        assert before.mean_recall_at_k == 0.0
        assert before.mean_ndcg_at_k == 0.0
        assert before.queries[0].returned_ids == [newer.id]
        assert after.mean_recall_at_k == 1.0
        assert after.mean_ndcg_at_k == 1.0
        assert after.queries[0].returned_ids == [old.id]

    def test_hits_carry_scores_terms_breakdown_and_explanation(self, manager, corpus):
        result = manager.retrieve("alice", "Apollo launch deadline")
        top = result.hits[0]
        assert top.memory.id == corpus["apollo"]
        assert 0.0 < top.score <= 1.0
        assert set(top.matched_terms) == {"apollo", "launch", "deadline"}
        for key in (
            "lexical",
            "bm25",
            "coverage",
            "phrase",
            "recency",
            "importance",
            "access",
            "category",
            "pinned",
        ):
            assert key in top.breakdown
        assert "matched 3/3 query terms" in top.explanation
        assert "exact phrase" in top.explanation
        assert top.breakdown["phrase"] == 1.0
        assert result.found is True

    def test_higher_importance_wins_on_equal_content(self, manager):
        low = manager.remember("alice", "database backup cadence weekly", importance=0.1)
        high = manager.remember("alice", "database backup cadence weekly", importance=0.95)
        hits = manager.retrieve("alice", "database backup cadence").hits
        assert [hit.memory.id for hit in hits] == [high.id, low.id]
        assert hits[0].breakdown["importance"] > hits[1].breakdown["importance"]

    def test_newer_memory_wins_on_equal_content(self, manager, clock):
        old = manager.remember("alice", "database backup cadence weekly")
        clock.advance(days=40)
        new = manager.remember("alice", "database backup cadence weekly")
        hits = manager.retrieve("alice", "database backup cadence").hits
        assert [hit.memory.id for hit in hits] == [new.id, old.id]
        assert hits[0].breakdown["recency"] > hits[1].breakdown["recency"]

    def test_retrieval_increments_access_count(self, manager):
        record = manager.remember("alice", "telemetry pipeline notes")
        first = manager.retrieve("alice", "telemetry pipeline").hits[0]
        second = manager.retrieve("alice", "telemetry pipeline").hits[0]
        assert first.memory.access_count == 1
        assert second.memory.access_count == 2
        assert manager.get("alice", record.id).access_count == 2

    def test_filters_category_tags_and_limit(self, manager, corpus):
        only_projects = manager.retrieve("alice", "project", categories=["project"])
        assert {hit.memory.id for hit in only_projects.hits} == {
            corpus["apollo"],
            corpus["borealis"],
        }
        tagged = manager.remember(
            "alice", "proton decay experiment notes", category="knowledge", tags=["physics"]
        )
        found = manager.retrieve("alice", "proton decay", tags=["physics"])
        assert _ids(found) == [tagged.id]
        assert manager.retrieve("alice", "zebra", limit=1).hits == []
        limited = manager.retrieve("alice", "memory endpoint", session_id="s1", limit=1)
        assert len(limited.hits) == 1

    def test_no_invention_when_nothing_matches(self, manager, corpus):
        result = manager.retrieve("alice", "favorite football soccer stadium world cup")
        assert result.found is False
        assert result.hits == []
        assert result.context_text() == ""
        assert result.note == "No stored memories match this query."
        result_no_session = manager.retrieve("alice", "FastAPI endpoints")
        assert result_no_session.found is False
        assert result_no_session.context_text() == ""

    def test_context_text_is_verbatim_stored_content(self, manager, corpus):
        result = manager.retrieve("alice", "Apollo deadline")
        text = result.context_text()
        stored = manager.get("alice", corpus["apollo"])
        assert stored.content in text
        assert stored.id in text
        assert "[project]" in text
        truncated = result.context_text(max_chars=30)
        assert len(truncated) <= 30

    def test_empty_query_lists_by_importance_and_recency(self, manager):
        low = manager.remember("alice", "low priority item", importance=0.1)
        high = manager.remember("alice", "high priority item", importance=0.9)
        result = manager.retrieve("alice", "")
        assert result.found is True
        assert _ids(result) == [high.id, low.id]

    def test_metrics_match_hand_computed_formula(self):
        assert recall_at_k(["a", "b", "c"], {"b", "d"}, 2) == 0.5
        assert recall_at_k(["a"], {"a"}, 0) == 0.0
        gains = {"a": 2.0, "b": 1.0}
        ideal = (2.0**2 - 1.0) / 1.0 + (2.0**1 - 1.0) / 1.5849625007211563
        actual = (2.0**1 - 1.0) / 1.0 + (2.0**2 - 1.0) / 1.5849625007211563
        assert ndcg_at_k(["b", "a"], gains, 2) == pytest.approx(actual / ideal)
        assert ndcg_at_k(["a", "b"], gains, 2) == pytest.approx(1.0)


# --------------------------------------------------------------------- updates
class TestUpdates:
    def test_update_content_changes_what_is_retrieved(self, manager, clock):
        record = manager.remember("alice", "Alice uses the PostgreSQL database")
        clock.advance(hours=1)
        updated = manager.update("alice", record.id, content="Alice switched to SQLite storage")
        assert updated.id == record.id
        assert updated.created_at == record.created_at
        assert updated.updated_at > record.updated_at
        assert updated.content == "Alice switched to SQLite storage"
        assert manager.retrieve("alice", "PostgreSQL database").found is False
        assert _ids(manager.retrieve("alice", "SQLite storage")) == [record.id]
        assert manager.get("alice", record.id).content == "Alice switched to SQLite storage"

    def test_update_fields_and_validation(self, manager):
        record = manager.remember("alice", "draft note", category="long_term", tags=["old"])
        updated = manager.update(
            "alice",
            record.id,
            category="project",
            importance=0.9,
            tags=["New", "new", "fresh"],
            metadata={"owner": "team"},
            pinned=True,
            source="assistant",
        )
        assert updated.category == "project"
        assert updated.importance == 0.9
        assert updated.tags == ["new", "fresh"]
        assert updated.metadata == {"owner": "team"}
        assert updated.pinned is True
        assert updated.source == "assistant"
        with pytest.raises(ValueError):
            manager.update("alice", record.id, content="   ")
        with pytest.raises(ValueError):
            manager.update("alice", record.id, category="short_term")

    def test_update_expiry_rules(self, manager, clock):
        record = manager.remember("alice", "short note", category="short_term", session_id="s1")
        assert record.expires_at == clock.now + timedelta(hours=24)

        pinned = manager.update("alice", record.id, pinned=True)
        assert pinned.expires_at is None
        unpinned = manager.update("alice", record.id, pinned=False)
        assert unpinned.expires_at == clock.now + timedelta(hours=24)

        explicit = manager.update("alice", record.id, expires_at=clock.now + timedelta(hours=2))
        assert explicit.expires_at == clock.now + timedelta(hours=2)
        cleared = manager.update("alice", record.id, expires_at=None)
        assert cleared.expires_at is None

    def test_update_foreign_owner_leaves_record_untouched(self, manager):
        record = manager.remember("alice", "original text")
        with pytest.raises(MemoryNotFoundError):
            manager.update("bob", record.id, content="changed by bob")
        assert manager.get("alice", record.id).content == "original text"
        with pytest.raises(MemoryNotFoundError):
            manager.update("alice", "mem_missingid", content="x")


# --------------------------------------------------------------------- deletion
class TestDeletion:
    def test_forget_removes_from_store_and_retrieval(self, manager):
        record = manager.remember("alice", "temporary pineapple fact")
        manager.forget("alice", record.id)
        with pytest.raises(MemoryNotFoundError):
            manager.get("alice", record.id)
        with pytest.raises(MemoryNotFoundError):
            manager.forget("alice", record.id)
        assert manager.retrieve("alice", "temporary pineapple").found is False
        assert manager.list_memories("alice") == []

    def test_forget_foreign_owner_does_not_delete(self, manager):
        record = manager.remember("alice", "keep me")
        with pytest.raises(MemoryNotFoundError):
            manager.forget("bob", record.id)
        assert manager.get("alice", record.id).id == record.id

    def test_forget_many_by_category_session_and_tag(self, manager):
        a = manager.remember("alice", "one", category="project", tags=["p"])
        manager.remember("alice", "two", category="short_term", session_id="s1")
        c = manager.remember("alice", "three", category="short_term", session_id="s2")
        d = manager.remember("alice", "four", category="knowledge", tags=["keep"])
        bob = manager.remember("bob", "bob short", category="short_term", session_id="s1")

        assert manager.forget_many("alice", session_id="s1") == 1
        assert {r.id for r in manager.list_memories("alice")} == {a.id, c.id, d.id}
        assert manager.forget_many("alice", category="project") == 1
        assert {r.id for r in manager.list_memories("alice")} == {c.id, d.id}
        assert manager.forget_many("alice", tag="keep") == 1
        assert {r.id for r in manager.list_memories("alice")} == {c.id}
        assert manager.get("bob", bob.id).id == bob.id

    def test_expiration_hides_and_purges(self, manager, clock):
        short = manager.remember(
            "alice", "ephemeral short note", category="short_term", session_id="s1"
        )
        long = manager.remember("alice", "durable long note", category="long_term")
        pinned = manager.remember(
            "alice", "pinned short note", category="short_term", session_id="s1", pinned=True
        )
        explicit = manager.remember(
            "alice",
            "explicit finite note",
            category="knowledge",
            expires_at=clock.now + timedelta(hours=1),
        )
        bob_short = manager.remember(
            "bob", "bob ephemeral short note", category="short_term", session_id="s9"
        )

        clock.advance(hours=25)
        assert _ids(manager.retrieve("alice", "ephemeral", session_id="s1")) == []
        assert _ids(manager.retrieve("alice", "explicit finite")) == []
        visible = {r.id for r in manager.list_memories("alice")}
        assert visible == {long.id, pinned.id}
        with_expired = {r.id for r in manager.list_memories("alice", include_expired=True)}
        assert with_expired == {short.id, explicit.id, long.id, pinned.id}
        assert manager.stats("alice").expired == 2
        assert manager.stats("alice").active == 2

        # Owner-scoped purge removes only alice's expired rows.
        assert manager.expire("alice") == 2
        assert manager.get("bob", bob_short.id).is_expired(clock.now) is True
        assert {r.id for r in manager.list_memories("alice", include_expired=True)} == {
            long.id,
            pinned.id,
        }
        # Bob's expired row is still present until purged; global purge cleans it.
        assert manager.expire() == 1
        assert manager.list_memories("bob", include_expired=True) == []

    def test_retrieval_does_not_depend_on_purge(self, manager, clock):
        manager.remember("alice", "short lived kiwi note", category="short_term", session_id="s1")
        clock.advance(hours=25)
        assert manager.retrieve("alice", "kiwi note", session_id="s1").found is False
        assert manager.expire("alice") == 1

    def test_settings_ttl_applies_to_new_memories(self, manager, clock):
        manager.update_settings("alice", long_term_ttl_hours=2.0)
        expiring = manager.remember("alice", "long term with ttl", category="long_term")
        assert expiring.expires_at == clock.now + timedelta(hours=2)
        manager.update_settings("alice", long_term_ttl_hours=None)
        permanent = manager.remember("alice", "long term permanent", category="long_term")
        assert permanent.expires_at is None
        clock.advance(hours=3)
        assert manager.retrieve("alice", "ttl").found is False
        assert _ids(manager.retrieve("alice", "permanent")) == [permanent.id]

    def test_max_memories_limit_and_purge_before_limit_check(self, manager, clock):
        manager.update_settings("alice", max_memories=2)
        first = manager.remember("alice", "first memory", category="short_term", session_id="s1")
        second = manager.remember("alice", "second memory")
        with pytest.raises(MemoryLimitError):
            manager.remember("alice", "third memory")

        # After expiry, the next remember purges the expired row first and fits under the cap.
        clock.advance(hours=25)
        third = manager.remember("alice", "third memory")
        assert {r.id for r in manager.list_memories("alice", include_expired=True)} == {
            second.id,
            third.id,
        }
        with pytest.raises(MemoryNotFoundError):
            manager.get("alice", first.id)


# --------------------------------------------------------------------- settings
class TestSettings:
    def test_defaults_and_updates_persist(self, manager, clock, mem_store):
        defaults = manager.settings("alice")
        assert defaults.enabled is True
        assert defaults.short_term_ttl_hours == 24.0
        assert defaults.long_term_ttl_hours is None
        assert defaults.max_memories == 10_000

        clock.advance(hours=1)
        updated = manager.update_settings(
            "alice",
            enabled=True,
            disabled_categories=["knowledge", "knowledge"],
            short_term_ttl_hours=6.0,
            max_memories=50,
            summarise_sessions=False,
        )
        assert updated.disabled_categories == ["knowledge"]
        assert updated.short_term_ttl_hours == 6.0
        assert updated.max_memories == 50
        assert updated.summarise_sessions is False
        assert updated.updated_at == clock.now
        assert manager.settings("alice") == updated

        reopened = MemoryManager(SQLiteMemoryStore(mem_store.path), clock=clock)
        assert reopened.settings("alice").max_memories == 50

    def test_unknown_setting_rejected(self, manager):
        with pytest.raises(ValueError, match="Unknown memory setting"):
            manager.update_settings("alice", not_a_setting=1)

    def test_disable_all_memory_blocks_store_and_retrieval_but_keeps_data(self, manager):
        existing = manager.remember("alice", "existing tiger memory")
        manager.update_settings("alice", enabled=False)

        with pytest.raises(MemoryDisabledError):
            manager.remember("alice", "new memory")
        result = manager.retrieve("alice", "tiger memory")
        assert result.enabled is False
        assert result.found is False
        assert result.hits == []
        assert result.context_text() == ""
        assert manager.get("alice", existing.id).content == "existing tiger memory"
        assert manager.stats("alice").enabled is False
        assert manager.stats("alice").total == 1

        manager.update_settings("alice", enabled=True)
        assert _ids(manager.retrieve("alice", "tiger memory")) == [existing.id]

    def test_disabled_category_blocks_new_and_hides_existing(self, manager):
        existing = manager.remember("alice", "walrus knowledge entry", category="knowledge")
        other = manager.remember("alice", "walrus project entry", category="project")
        manager.update_settings("alice", disabled_categories=["knowledge"])

        with pytest.raises(MemoryDisabledError):
            manager.remember("alice", "new walrus knowledge", category="knowledge")
        assert _ids(manager.retrieve("alice", "walrus")) == [other.id]
        assert manager.get("alice", existing.id).id == existing.id
        with pytest.raises(MemoryDisabledError):
            manager.update("alice", other.id, category="knowledge")
        assert _ids(manager.retrieve("alice", "walrus", categories=["knowledge"])) == []

        manager.update_settings("alice", disabled_categories=[])
        assert {hit.memory.id for hit in manager.retrieve("alice", "walrus").hits} == {
            existing.id,
            other.id,
        }


# --------------------------------------------------------------------- summaries
class TestSummarizer:
    def test_summarise_text_is_extractive(self, manager: MemoryManager):
        summarizer = manager.summarizer
        source = (
            "MIE runs models locally. "
            "The memory engine stores facts in SQLite. "
            "Retrieval ranks stored records by relevance. "
            "Unrelated filler sentence about weather."
        )
        summary = summarizer.summarise_text(source, max_chars=90)
        assert 0 < len(summary) <= 90
        assert len(summary) < len(source)
        source_sentences = {s.strip() for s in source.split(". ") if s.strip()}
        for part in summary.replace("…", "").split(". "):
            part = part.strip().rstrip(".")
            assert any(part in sentence for sentence in source_sentences) or part in source

    def test_summarise_text_empty_and_long_single_sentence(self, manager):
        s = manager.summarizer
        assert s.summarise_text("   ") == ""
        assert s.summarise_text("short text") == "short text"
        long_sentence = "word " * 100
        result = s.summarise_text(long_sentence.strip(), max_chars=20)
        assert len(result) <= 20
        assert result.endswith("…")
        assert result[:-1] in long_sentence

    def test_summarise_memories_only_uses_stored_text(self, manager):
        record = manager.remember("alice", "Stored fact one about SQLite.")
        text = manager.summarizer.summarise_memories([record], max_chars=500)
        assert record.content in text
        assert text.startswith("[long_term] ")
        assert manager.summarizer.summarise_memories([], max_chars=500) == ""

    def test_session_summary_uses_only_that_session(self, manager, clock):
        s1_a = manager.remember(
            "alice", "Session one discussed SQLite schemas.", category="short_term", session_id="s1"
        )
        s1_b = manager.remember(
            "alice", "Project plan for session one migration.", category="project", session_id="s1"
        )
        s2 = manager.remember(
            "alice", "Session two secret zebra plans.", category="short_term", session_id="s2"
        )
        global_mem = manager.remember(
            "alice", "Owner-wide global walrus preference.", category="preference"
        )

        result = manager.summarise_session("alice", "s1", max_chars=500)
        assert result.summary is not None
        summary = result.summary
        assert summary.category == "summary"
        assert summary.session_id == "s1"
        assert summary.owner_id == "alice"
        assert set(result.source_ids) == {s1_a.id, s1_b.id}
        assert result.sources_count == 2
        assert s1_a.content in result.summary_text
        assert s1_b.content in result.summary_text
        assert s2.content not in result.summary_text
        assert global_mem.content not in result.summary_text
        assert summary.metadata["source_memory_ids"] == result.source_ids
        assert len(summary.content) <= 500

        # Summary is stored and visible only inside its own session.
        in_s1 = manager.retrieve("alice", "SQLite schemas", session_id="s1")
        assert summary.id in _ids(in_s1)
        in_s2 = manager.retrieve("alice", "SQLite schemas", session_id="s2")
        assert summary.id not in _ids(in_s2)
        assert summary.id not in _ids(manager.retrieve("alice", "SQLite schemas"))

    def test_summary_does_not_invent_words(self, manager):
        a = manager.remember(
            "alice", "Alpha beta gamma delta.", category="short_term", session_id="s1"
        )
        b = manager.remember(
            "alice", "Epsilon zeta eta theta.", category="short_term", session_id="s1"
        )
        result = manager.summarise_session("alice", "s1", max_chars=500)
        source_words = set((a.content + " " + b.content).lower().split())
        summary_words = set(result.summary_text.lower().split())
        allowed_extra = {"[short_term]", "[long_term]", "[preference]", "[project]", "[knowledge]"}
        assert summary_words - allowed_extra <= source_words

    def test_forget_sources_replaces_short_term_with_summary(self, manager):
        a = manager.remember("alice", "First short fact.", category="short_term", session_id="s1")
        b = manager.remember("alice", "Second short fact.", category="short_term", session_id="s1")
        keep = manager.remember("alice", "Keep long fact.", category="long_term")
        result = manager.summarise_session("alice", "s1", forget_sources=True)
        assert result.forgotten_sources == 2
        assert result.summary is not None
        remaining = {r.id for r in manager.list_memories("alice")}
        assert remaining == {result.summary.id, keep.id}
        for gone in (a.id, b.id):
            with pytest.raises(MemoryNotFoundError):
                manager.get("alice", gone)

    def test_summary_persist_false_and_empty_session(self, manager):
        empty = manager.summarise_session("alice", "empty-session")
        assert empty.summary is None
        assert empty.summary_text == ""
        assert empty.sources_count == 0
        assert manager.list_memories("alice") == []

        manager.remember("alice", "One short fact.", category="short_term", session_id="s1")
        no_persist = manager.summarise_session("alice", "s1", persist=False)
        assert no_persist.summary is None
        assert "One short fact." in no_persist.summary_text
        assert manager.list_memories("alice", category="summary") == []
        with pytest.raises(ValueError, match="persist=True"):
            manager.summarise_session("alice", "s1", persist=False, forget_sources=True)

    def test_summary_respects_settings(self, manager):
        manager.remember("alice", "One short fact.", category="short_term", session_id="s1")
        manager.update_settings("alice", summarise_sessions=False)
        with pytest.raises(MemoryDisabledError):
            manager.summarise_session("alice", "s1")
        manager.update_settings("alice", summarise_sessions=True, enabled=False)
        with pytest.raises(MemoryDisabledError):
            manager.summarise_session("alice", "s1")
        manager.update_settings("alice", enabled=True, disabled_categories=["summary"])
        with pytest.raises(MemoryDisabledError):
            manager.summarise_session("alice", "s1")

    def test_standalone_summarizer_accepts_store(self, mem_store):
        summarizer = MemorySummarizer(mem_store)
        assert summarizer.summarise_text("A sentence. Another sentence.", max_chars=100) == (
            "A sentence. Another sentence."
        )
