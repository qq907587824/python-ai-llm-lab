"""tests/test_abstain.py —— HardAbstain / SoftAbstain 单测."""
from __future__ import annotations

import pytest

from rag.abstain import HardAbstain, SoftAbstain


class TestHardAbstain:
    def test_below_threshold_abstains(self):
        h = HardAbstain(threshold=0.30)
        should, reason = h.should_abstain(0.05)
        assert should is True
        assert "0.05" in reason or "0.0500" in reason
        assert "0.3" in reason

    def test_above_threshold_ok(self):
        h = HardAbstain(threshold=0.30)
        should, reason = h.should_abstain(0.9)
        assert should is False
        assert reason == ""

    def test_at_threshold_ok(self):
        # 边界值: score == threshold 不拒答 (条件是严格小于)
        h = HardAbstain(threshold=0.30)
        should, _ = h.should_abstain(0.30)
        assert should is False

    def test_default_threshold_from_config(self):
        from rag import config
        h = HardAbstain()
        assert h.threshold == config.HARD_ABSTAIN_THRESHOLD

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            HardAbstain(threshold=1.5)
        with pytest.raises(ValueError):
            HardAbstain(threshold=-0.1)


class TestSoftAbstain:
    def test_matches_keyword(self):
        s = SoftAbstain()
        is_soft, kw = s.check("文档里没有提到相关信息")
        assert is_soft is True
        # 匹配任一 SOFT_ABSTAIN_KEYWORDS 元素
        assert kw in ("没有提到", "文档里没有", "无法回答", "不知道", "未提及")

    def test_normal_answer_not_soft(self):
        s = SoftAbstain()
        is_soft, kw = s.check("单元测试通过 make unit-test 命令运行")
        assert is_soft is False
        assert kw == ""

    def test_empty_answer_is_soft(self):
        s = SoftAbstain()
        is_soft, kw = s.check("")
        assert is_soft is True
        assert "empty" in kw.lower()

    def test_custom_keywords(self):
        s = SoftAbstain(keywords=("特殊拒答词",))
        assert s.check("这是特殊拒答词吗")[0] is True
        assert s.check("没有提到")[0] is False  # 默认 keyword 不再生效
