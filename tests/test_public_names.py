"""What ``import cadence`` gives, and where the parts are that live in their modules alone."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

import cadence as cd

API = Path(__file__).resolve().parents[1] / "docs" / "api.md"


def test_the_top_level_names_each_part_once_and_holds_it():
    assert len(cd.__all__) == len(set(cd.__all__))
    for name in cd.__all__:
        assert getattr(cd, name) is not None
    assert not set(cd.__all__) & set(cd._MOVED)


@pytest.mark.parametrize("name", sorted(cd._MOVED))
def test_a_part_of_a_module_alone_says_where_it_is(name):
    module = f"cadence.{cd._MOVED[name]}"
    assert not hasattr(cd, name)
    with pytest.raises(AttributeError, match=re.escape(f"from {module} import {name}")):
        getattr(cd, name)
    assert callable(getattr(importlib.import_module(module), name))


def test_an_unknown_name_is_refused_as_any_module_refuses_it():
    with pytest.raises(AttributeError, match="module 'cadence' has no attribute 'Cortex'"):
        _ = cd.Cortex


def test_the_api_page_lists_the_top_level():
    if not API.exists():
        pytest.skip("the guides are not part of this checkout")
    page = API.read_text()
    listed = page.split("<!-- top-level:begin -->", 1)[1].split("<!-- top-level:end -->", 1)[0]
    assert re.findall(r"`(\w+)`", listed) == sorted(cd.__all__, key=str.lower)
