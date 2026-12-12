"""The scikit-learn tool-vs-RAG router (app/router)."""

import pytest

from app.router.intent_router import route

pytestmark = pytest.mark.skipif(route("fee koto") is None, reason="router not trained")


@pytest.mark.parametrize("question", [
    "cse porte koto taka lagbe", "bba er fi koto", "eee er khoroc koto", "scolarship koto pabo",
    "কম্পিউটার সাইন্স পড়তে কত লাগে", "how much is the tuition fee", "amar ssc 4.8 hsc 5, koto waiver?",
])
def test_money_questions_go_to_the_tool(question):
    assert route(question) == "tool"


@pytest.mark.parametrize("question", [
    "hostel ase?", "What about CSE?", "llb porte chai", "admission fee ki bkash e dewa jabe",
    "scholarship er niyom ki", "ক্যাম্পাস কোথায়", "admission form er dam koto?", "hsc 4.8",
])
def test_everything_else_goes_to_rag(question):
    assert route(question) == "rag"


def test_a_bare_number_is_left_to_the_history_rules():
    assert route("2025") is None
