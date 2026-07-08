"""tests/test_trace.py —— trace.py dataclass 单测."""
from __future__ import annotations

from rag.trace import AbstainReason, RetrievedChunk, RunResult, RunTrace


class TestRetrievedChunk:
    def test_default_embedding_score_none(self):
        c = RetrievedChunk(rank=1, score=0.5, chunk="x", original_index=0)
        assert c.embedding_score is None

    def test_explicit_embedding_score(self):
        c = RetrievedChunk(rank=1, score=0.8, chunk="x", original_index=0, embedding_score=0.5)
        assert c.embedding_score == 0.5


class TestRunTrace:
    def test_defaults(self):
        t = RunTrace(original_query="Q")
        assert t.original_query == "Q"
        assert t.rewritten_query is None
        assert t.effective_query == ""
        assert t.retrieved == []
        assert t.reranked is None
        assert t.hard_abstained is False
        assert t.soft_abstained is False
        assert t.abstain_reason == AbstainReason.NONE
        assert t.top1_score == 0.0

    def test_to_dict_enum_becomes_str(self):
        t = RunTrace(original_query="Q", abstain_reason=AbstainReason.HARD_THRESHOLD)
        d = t.to_dict()
        # AbstainReason(str, Enum) 继承 str, asdict 保留 Enum 实例但值等价 str
        assert d["abstain_reason"] == AbstainReason.HARD_THRESHOLD
        assert d["abstain_reason"] == "hard"

    def test_to_dict_recurses_into_retrieved(self):
        t = RunTrace(
            original_query="Q",
            retrieved=[RetrievedChunk(rank=1, score=0.9, chunk="x", original_index=0)],
        )
        d = t.to_dict()
        assert isinstance(d["retrieved"], list)
        assert isinstance(d["retrieved"][0], dict)
        assert d["retrieved"][0]["rank"] == 1
        assert d["retrieved"][0]["chunk"] == "x"


class TestAbstainReason:
    def test_str_subclass(self):
        assert AbstainReason.HARD_THRESHOLD == "hard"
        assert AbstainReason.SOFT_KEYWORD == "soft"
        assert AbstainReason.NONE == "none"

    def test_json_compatible_values(self):
        # 继承 str 意味着可以直接放进 JSON 序列化,不用 .value
        import json
        payload = {"reason": AbstainReason.HARD_THRESHOLD}
        assert json.dumps(payload) == '{"reason": "hard"}'


class TestRunResult:
    def test_construction(self):
        trace = RunTrace(original_query="Q")
        r = RunResult(answer="A", abstained=False, trace=trace, pipeline_name="baseline")
        assert r.answer == "A"
        assert r.abstained is False
        assert r.trace is trace
        assert r.pipeline_name == "baseline"
