"""Hours, figures and links said the way a person says them (Spanish and English).

The voices read what they are given: "17:30" came out as "diecisiete treinta",
"1.500" as "uno punto quinientos" and a link letter by letter, slash by slash.
A person on a call says "las cinco y media de la tarde", "mil quinientos" and
"kwami punto io". This rewrites the reply on its way to the voice, never
the text the app shows or memory keeps.

`spoken_form` is pure; `spoken_transform` applies it to the streamed reply
without holding the voice back: words flow on as they arrive, and only a run
of words that may still become one of these (a number, "las", a unit) waits
for the word after it.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator, Callable

_ES_HOURS = (
    "doce",
    "una",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
)
_ES_MONTHS = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)
_EN_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_TIME = re.compile(
    r"(?<![\d:.,])(?P<art>\b(?:[Ll]as?|LAS?)\s+)?(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)"
    r"(?:\s?h\b)?(?![\d:])"
)
_DATE = re.compile(r"(?<![\d/.])(?P<d>[0-3]?\d)[/.](?P<mo>[01]?\d)[/.](?P<y>\d{4}|\d{2})(?![\d/])")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?![\d.,]*\d)")
_DECIMAL = re.compile(r"(?<![\d.,])(\d+)\.(\d{1,2})(?![\d.])")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.IGNORECASE)
_DOMAIN = re.compile(
    r"\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\."
    r"(?:com|es|org|net|io|app|dev|ai|co|eu|info|me|tv|uk|fr|de|it|pt|mx|ar)\b(?:/\S*)?",
    re.IGNORECASE,
)
_TRAILING = ".,;:!?)»\"'"


def _es_period(hour: int) -> str:
    if hour < 6:
        return "de la madrugada"
    if hour < 12:
        return "de la mañana"
    if hour < 14:
        return "del mediodía"
    if hour < 21:
        return "de la tarde"
    return "de la noche"


def _es_time(match: re.Match[str]) -> str:
    hour, minute = int(match["h"]), int(match["m"])
    period = _es_period(hour)
    if minute == 45:
        hour = (hour + 1) % 24
        if hour:
            period = _es_period(hour)
    word = _ES_HOURS[hour % 12]
    article = "la" if word == "una" else "las"
    said = match["art"] or ""
    if said[:1].isupper():
        article = article.capitalize()
    if minute == 0:
        rest = ""
    elif minute == 15:
        rest = " y cuarto"
    elif minute == 30:
        rest = " y media"
    elif minute == 45:
        rest = " menos cuarto"
    else:
        rest = f" y {minute}"
    return f"{article} {word}{rest} {period}"


def _en_time(match: re.Match[str]) -> str:
    hour, minute = int(match["h"]), int(match["m"])
    half = "AM" if hour < 12 else "PM"
    twelve = hour % 12 or 12
    art = match["art"] or ""
    clock = f"{twelve} {half}" if minute == 0 else f"{twelve}:{minute:02d} {half}"
    return f"{art}{clock}"


def _date(match: re.Match[str], spanish: bool) -> str:
    day, month, year = int(match["d"]), int(match["mo"]), match["y"]
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match[0]
    full = year if len(year) == 4 else f"20{year}"
    if spanish:
        return f"{day} de {_ES_MONTHS[month - 1]} de {full}"
    return f"{day} {_EN_MONTHS[month - 1]} {full}"


def _site(address: str, dot: str) -> str:
    """A link as it is said: its site, without the scheme, "www" or the path."""
    bare = re.sub(r"^(?:https?://)?(?:www\.)?", "", address, flags=re.IGNORECASE)
    host = re.split(r"[/?#]", bare, maxsplit=1)[0]
    return host.lower().replace(".", f" {dot} ")


def _link(match: re.Match[str], dot: str) -> str:
    found = match[0]
    tail = ""
    while found and found[-1] in _TRAILING:
        tail = found[-1] + tail
        found = found[:-1]
    return _site(found, dot) + tail


def _email(match: re.Match[str], spanish: bool) -> str:
    user, _, host = match[0].partition("@")
    dot = "punto" if spanish else "dot"
    at = "arroba" if spanish else "at"
    return f"{user.replace('.', f' {dot} ')} {at} {host.lower().replace('.', f' {dot} ')}"


def _units(text: str, spanish: bool) -> str:
    pairs: tuple[tuple[str, str], ...]
    if spanish:
        pairs = (
            (r"(\d)\s?km/h\b", r"\1 kilómetros por hora"),
            (r"(\d)\s?[°º]\s?C\b", r"\1 grados"),
            (r"(\d)\s?[°º](?![\w])", r"\1 grados"),
            (r"(\d)\s?%", r"\1 por ciento"),
            (r"(\d)\s?€", r"\1 euros"),
            (r"€\s?(\d+(?:[.,]\d+)*)", r"\1 euros"),
            (r"\$\s?(\d+(?:[.,]\d+)*)", r"\1 dólares"),
            (r"(\d)\s?\$", r"\1 dólares"),
            (r"(\d)\s?km\b", r"\1 kilómetros"),
        )
    else:
        pairs = (
            (r"(\d)\s?km/h\b", r"\1 kilometres per hour"),
            (r"(\d)\s?[°º]\s?C\b", r"\1 degrees"),
            (r"(\d)\s?[°º](?![\w])", r"\1 degrees"),
            (r"(\d)\s?%", r"\1 percent"),
            (r"(\d)\s?€", r"\1 euros"),
            (r"€\s?(\d+(?:[.,]\d+)*)", r"\1 euros"),
            (r"\$\s?(\d+(?:[.,]\d+)*)", r"\1 dollars"),
            (r"(\d)\s?km\b", r"\1 kilometres"),
        )
    for pattern, replacement in pairs:
        text = re.sub(pattern, replacement, text)
    return text


def spoken_form(text: str, language: str | None) -> str:
    """The reply as the voice should read it; untouched in a language with no rules here."""
    spoken = (language or "")[:2].lower()
    if spoken not in ("es", "en") or not any(c.isdigit() or c in "@.%€$°º" for c in text):
        return text
    spanish = spoken == "es"
    dot = "punto" if spanish else "dot"
    text = _EMAIL.sub(lambda m: _email(m, spanish), text)
    text = _URL.sub(lambda m: _link(m, dot), text)
    text = _DOMAIN.sub(lambda m: _link(m, dot), text)
    text = _DATE.sub(lambda m: _date(m, spanish), text)
    text = _TIME.sub(_es_time if spanish else _en_time, text)
    text = _units(text, spanish)
    if spanish:
        text = _THOUSANDS.sub(lambda m: m[0].replace(".", ""), text)
        text = _DECIMAL.sub(r"\1,\2", text)
    return text


_UNITS = frozenset(("€", "$", "%", "°", "º", "°c", "ºc", "km", "km/h", "h"))
_ARTICLES = frozenset(("la", "las"))


def _may_join(word: str) -> bool:
    """Whether this word could still become part of a time, figure or unit."""
    bare = word.strip().lower().rstrip(",;")
    return bare in _ARTICLES or bare in _UNITS or any(c.isdigit() for c in bare) or bare[:1] in "€$"


def spoken_transform(
    language: Callable[[], str | None],
) -> Callable[[AsyncIterable[str]], AsyncIterable[str]]:
    """A text transform for the session's voice (`tts_text_transforms`).

    `language` is read for every reply, so a call that changes language mid-way
    is read in the new one.
    """

    async def transform(chunks: AsyncIterable[str]) -> AsyncIterator[str]:
        lang = language()
        pending = ""
        async for chunk in chunks:
            pending += chunk
            # Whole words only: the last one may still be arriving.
            cut = max(pending.rfind(" "), pending.rfind("\n"))
            if cut < 0:
                continue
            words = re.split(r"(?<=\s)(?=\S)", pending[: cut + 1])
            keep = len(words)
            while keep and _may_join(words[keep - 1]):
                keep -= 1
            if not keep:
                continue
            ready = "".join(words[:keep])
            pending = "".join(words[keep:]) + pending[cut + 1 :]
            yield spoken_form(ready, lang)
        if pending:
            yield spoken_form(pending, lang)

    return transform
