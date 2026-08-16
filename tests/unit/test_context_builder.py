"""ContextBuilder / ContextPolicy 单元测试。"""

from __future__ import annotations

import pytest

from agent_base.context import (
    ContextBuilder,
    ContextItem,
    ContextItemType,
    ContextPolicy,
    apply_policy,
)


def _item(
    id: str,
    content: str,
    *,
    type: str = ContextItemType.USER.value,
    priority: int = 0,
) -> ContextItem:
    return ContextItem(id=id, type=type, content=content, priority=priority)


def test_apply_policy_drops_blank_and_whitespace() -> None:
    items = [
        _item("a", "keep"),
        _item("b", ""),
        _item("c", "   "),
        _item("d", "also"),
    ]
    out = apply_policy(items, ContextPolicy())
    assert [x.id for x in out] == ["a", "d"]


def test_apply_policy_sorts_by_priority_then_type() -> None:
    items = [
        _item("u", "user", type=ContextItemType.USER.value, priority=1),
        _item("r", "ret", type=ContextItemType.RETRIEVAL.value, priority=10),
        _item("s", "sys", type=ContextItemType.SYSTEM.value, priority=10),
        _item("m", "mem", type=ContextItemType.MEMORY.value, priority=5),
    ]
    out = apply_policy(items, ContextPolicy(priority_order=True))
    assert [x.id for x in out] == ["s", "r", "m", "u"]


def test_apply_policy_truncates_content() -> None:
    items = [_item("long", "abcdefghij", type=ContextItemType.SYSTEM.value)]
    out = apply_policy(items, ContextPolicy(max_chars_per_item=4))
    assert out[0].content == "abcd"


def test_apply_policy_max_items() -> None:
    items = [
        _item(f"i{i}", f"c{i}", priority=i) for i in range(5)
    ]
    out = apply_policy(items, ContextPolicy(max_items=2))
    assert len(out) == 2
    assert [x.id for x in out] == ["i4", "i3"]


def test_apply_policy_rejects_negative_max_items() -> None:
    with pytest.raises(ValueError, match="max_items"):
        apply_policy([_item("a", "x")], ContextPolicy(max_items=-1))


def test_builder_maps_roles_and_prefixes() -> None:
    builder = ContextBuilder(ContextPolicy(priority_order=False))
    messages = builder.build(
        [
            _item("s", "rules", type=ContextItemType.SYSTEM.value),
            _item("u", "hello", type=ContextItemType.USER.value),
            _item("r", "doc", type=ContextItemType.RETRIEVAL.value),
            _item("m", "pref", type=ContextItemType.MEMORY.value),
            _item("t", "ok", type=ContextItemType.TOOL.value),
            _item("st", "flag", type=ContextItemType.STATE.value),
        ]
    )
    assert messages == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hello"},
        {"role": "system", "content": "[retrieval]\ndoc"},
        {"role": "system", "content": "[memory]\npref"},
        {"role": "system", "content": "[tool]\nok"},
        {"role": "system", "content": "[state]\nflag"},
    ]


def test_builder_applies_policy_before_map() -> None:
    builder = ContextBuilder(
        ContextPolicy(max_items=1, max_chars_per_item=100, priority_order=True)
    )
    messages = builder.build(
        [
            _item("low", "ignored", type=ContextItemType.USER.value, priority=0),
            _item("high", "kept", type=ContextItemType.SYSTEM.value, priority=9),
            _item("blank", "", type=ContextItemType.SYSTEM.value, priority=99),
        ]
    )
    assert messages == [{"role": "system", "content": "kept"}]


def test_unknown_type_defaults_to_system_role() -> None:
    builder = ContextBuilder()
    messages = builder.build([_item("x", "custom", type="custom_ext")])
    assert messages == [{"role": "system", "content": "custom"}]
