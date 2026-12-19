"""The language of the texts the server writes (result tables, notes, error messages): Japanese,
the language the app is written in, or English.

The browser says which with the cookie "tychestat_lang", set by the language switch on the screen
(static/i18n.js). A text is written in both languages where it is made: tr("日本語", "English"),
with f-strings on both sides when it holds values. Both sides are evaluated, so no side effects
inside. Without a request (tests, notebooks, scripts) the language is Japanese unless set() is called.
"""
from __future__ import annotations

from contextvars import ContextVar

COOKIE = "tychestat_lang"
_lang: ContextVar[str] = ContextVar("tychestat_lang", default="ja")


def current() -> str:
    return _lang.get()


def set(lang: str) -> None:  # noqa: A001 - reads naturally as lang.set("en")
    """For notebooks and scripts, which have no cookie."""
    _lang.set("en" if lang == "en" else "ja")


def tr(ja, en):
    """The text in the language of the request."""
    return en if _lang.get() == "en" else ja


class LangMiddleware:
    """Sets the language for the request from the cookie (plain ASGI, so the value reaches the
    endpoint and the worker thread it runs in)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        lang = "ja"
        for name, value in scope.get("headers", []):
            if name == b"cookie":
                for part in value.decode("latin-1").split(";"):
                    k, _, v = part.strip().partition("=")
                    if k == COOKIE and v == "en":
                        lang = "en"
        token = _lang.set(lang)
        try:
            await self.app(scope, receive, send)
        finally:
            _lang.reset(token)
