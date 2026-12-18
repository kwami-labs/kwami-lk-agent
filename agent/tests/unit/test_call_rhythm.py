"""The rhythm of a call: what the voice reads, a reply cut off, and the waits that decide a turn has ended."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agent import INTERRUPTED_NOTE, KwamiAgent, was_cut_off
from src.domain import KwamiConfig, KwamiVoiceConfig
from src.runtime import turn_gate, turn_taking
from src.utils.spoken import _may_join, spoken_form, spoken_transform

# =============================================================================
# Hours, figures and links, as they are said
# =============================================================================


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ("A las 17:00 tienes el dentista.", "A las cinco de la tarde tienes el dentista."),
        ("Son las 19:30.", "Son las siete y media de la tarde."),
        ("Quedamos 9:15 h.", "Quedamos las nueve y cuarto de la mañana."),
        ("Las 13:45 es buena hora.", "Las dos menos cuarto de la tarde es buena hora."),
        ("a las 23:45", "a las doce menos cuarto de la noche"),
        ("a la 1:00", "a la una de la madrugada"),
        ("de 8:05 a 22:10", "de las ocho y 5 de la mañana a las diez y 10 de la noche"),
        ("la cita de las 12:20", "la cita de las doce y 20 del mediodía"),
    ],
)
def test_hours_are_said_the_spanish_way(written: str, said: str) -> None:
    assert spoken_form(written, "es") == said


def test_hours_in_english_on_a_twelve_hour_clock() -> None:
    assert spoken_form("At 17:30 or 9:00.", "en") == "At 5:30 PM or 9 AM."
    assert spoken_form("At 0:15.", "en") == "At 12:15 AM."


def test_dates_are_said_with_the_month() -> None:
    assert spoken_form("Fue el 15/12/2026.", "es") == "Fue el 15 de diciembre de 2026."
    assert spoken_form("On 3.1.27", "en") == "On 3 January 2027"
    assert spoken_form("El 32/13/2026", "es") == "El 32/13/2026"


def test_links_and_addresses_are_said_by_their_site() -> None:
    assert spoken_form("Mira https://www.kwami.io/precios?x=1.", "es") == ("Mira kwami punto io.")
    assert spoken_form("Entra en google.com, ya.", "es") == "Entra en google punto com, ya."
    assert spoken_form("Escribe a ana.lopez@gmail.com", "es") == (
        "Escribe a ana punto lopez arroba gmail punto com"
    )
    assert spoken_form("Mail bob@acme.io", "en") == "Mail bob at acme dot io"
    assert spoken_form("See www.bbc.co.uk", "en") == "See bbc dot co dot uk"


def test_figures_and_units_in_spanish() -> None:
    assert spoken_form("Quedan 1.500 € y sube un 3.5%.", "es") == (
        "Quedan 1500 euros y sube un 3,5 por ciento."
    )
    assert spoken_form("18 °C, 7º y 20km/h; a 3 km.", "es") == (
        "18 grados, 7 grados y 20 kilómetros por hora; a 3 kilómetros."
    )
    assert spoken_form("€25, $30 o 40$.", "es") == "25 euros, 30 dólares o 40 dólares."
    assert spoken_form("La versión 1.9.2 y 1.500,5", "es") == "La versión 1.9.2 y 1.500,5"


def test_figures_and_units_in_english() -> None:
    assert spoken_form("18°C, 7°, 20 km/h, 3km, 25%, 5€, €4, $3.50", "en") == (
        "18 degrees, 7 degrees, 20 kilometres per hour, 3 kilometres, 25 percent, "
        "5 euros, 4 euros, 3.50 dollars"
    )


def test_text_with_nothing_to_say_differently_is_left_alone() -> None:
    assert spoken_form("", "es") == ""
    assert spoken_form("Hola, ¿qué tal?", "es") == "Hola, ¿qué tal?"
    assert spoken_form("Son 5 minutos.", "es") == "Son 5 minutos."
    # No rules for these: Spanish words in a French reply would be worse than the digits.
    for language in ("fr", "", None):
        assert spoken_form("Rendez-vous à 17:30.", language) == "Rendez-vous à 17:30."


@pytest.mark.parametrize(
    ("word", "joins"),
    [("las ", True), ("17:30 ", True), ("€ ", True), ("$5 ", True), ("km/h ", True)],
)
def test_words_that_may_still_become_a_figure_wait(word: str, joins: bool) -> None:
    assert _may_join(word) is joins


def test_plain_words_flow_on() -> None:
    assert not _may_join("tarde ")


async def _stream(chunks: list[str], language: str = "es") -> list[str]:
    async def chunks_in():
        for chunk in chunks:
            yield chunk

    return [out async for out in spoken_transform(lambda: language)(chunks_in())]


async def test_the_stream_reads_a_figure_split_across_chunks() -> None:
    out = await _stream(
        ["Tienes", " el dentista a ", "las ", "17", ":00", " y ", "cuesta 25", " €. Mira ", "ya."]
    )
    assert "".join(out) == "Tienes el dentista a las cinco de la tarde y cuesta 25 euros. Mira ya."
    # The words before the figure did not wait for it.
    assert out[0] == "Tienes el dentista a "


async def test_the_stream_holds_nothing_back_at_its_end() -> None:
    assert await _stream(["Hola"]) == ["Hola"]
    assert await _stream(["las 9:00 "]) == ["las nueve de la mañana "]
    assert await _stream([]) == []


# =============================================================================
# A reply the user cut off
# =============================================================================


def _item(role: str, interrupted: bool = False, kind: str = "message") -> SimpleNamespace:
    return SimpleNamespace(type=kind, role=role, interrupted=interrupted)


def test_a_reply_cut_off_is_seen_past_the_tool_calls_after_it() -> None:
    ctx = SimpleNamespace(items=[_item("user"), _item("assistant", True), _item("", kind="fc")])
    assert was_cut_off(ctx)


@pytest.mark.parametrize(
    "items",
    [[], [_item("assistant")], [_item("assistant", True), _item("user")]],
)
def test_a_reply_heard_whole_is_not_cut_off(items: list[SimpleNamespace]) -> None:
    assert not was_cut_off(SimpleNamespace(items=items))
    assert not was_cut_off(None)


class _Context:
    def __init__(self, *items: SimpleNamespace) -> None:
        self.items = list(items)
        self.notes: list[str] = []

    def add_message(self, *, role: str, content: str) -> None:
        self.notes.append(content)


async def test_the_voice_is_told_it_was_cut_off_and_not_to_start_over() -> None:
    agent = KwamiAgent(KwamiConfig())
    ctx = _Context(_item("assistant", True))
    await agent.on_user_turn_completed(ctx, SimpleNamespace(content=["Vale, en una frase."]))
    assert INTERRUPTED_NOTE in ctx.notes
    ctx = _Context(_item("assistant"))
    await agent.on_user_turn_completed(ctx, SimpleNamespace(content=["Vale, en una frase."]))
    assert INTERRUPTED_NOTE not in ctx.notes
    await agent.on_exit()


# =============================================================================
# The waits
# =============================================================================


def test_the_waits_are_shorter_and_the_same_for_app_and_call() -> None:
    voice = KwamiVoiceConfig()
    assert (voice.min_endpointing_delay, voice.max_endpointing_delay) == (0.5, 2.5)
    assert turn_taking.ENDPOINTING_MAX_DELAY == 2.5
    assert turn_taking.FALSE_INTERRUPTION_TIMEOUT == 1.0
    assert turn_gate.HOLD_SECONDS == 1.2
