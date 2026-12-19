// The language of the screen: Japanese or English.
//
// Every text is written in both languages where it is used: L("日本語", "English"). The server
// writes its texts (result tables, notes, errors) in the language of the cookie set below (lang.py).
// The choice is kept in the browser; changing it reloads the page, so nothing re-renders on its own.
const KEY = "tychestat.lang";

export const lang = (() => {
  try { return localStorage.getItem(KEY) === "en" ? "en" : "ja"; } catch (e) { return "ja"; }
})();
document.documentElement.lang = lang;
document.cookie = `tychestat_lang=${lang}; path=/; max-age=31536000; samesite=lax`;

export function L(ja, en) {
  return lang === "en" ? en : ja;
}

/** An English term with its Japanese name beside it on the Japanese screen: "Contingency(分割表)". */
export function P(en, ja) {
  return lang === "en" ? en : `${en}(${ja})`;
}

export function setLang(next) {
  try { localStorage.setItem(KEY, next); } catch (e) { /* storage unavailable: the choice cannot be kept */ }
  window.location.reload();
}
