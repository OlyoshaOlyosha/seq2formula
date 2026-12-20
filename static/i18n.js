/* Minimal i18n for the dashboard.

   English is the CANONICAL language: the markup and the JS render
   strings are English by construction. A locale file maps English
   text to the translation:
   static/_locales/ru/messages.json = { "Sequence": "Последовательность" }
   A future language = one more folder with the same flat map; en
   needs no file.

   Language resolution (first match wins):
   1. localStorage "lang" (Settings -> Interface language)
   2. navigator.language — ru* -> ru, anything else -> en

   Usage:
   - DOM:  i18n.apply() walks text nodes, title=, placeholder=,
           aria-label= and data-tip= and swaps those present in the map.
   - JS:   i18n.t("Run") -> "Запустить" (or the input when lang=en).

   The settings select re-seeds localStorage and reloads: dynamic
   strings are rendered from too many places for a live swap to be
   fully consistent. */

"use strict";

(function () {
  const LOCALES = ["en", "ru"];

  function detect() {
    const saved = localStorage.getItem("lang");
    if (saved && LOCALES.includes(saved)) return saved;
    const langs = navigator.languages || [navigator.language || "en"];
    for (const l of langs) {
      if (/^ru\b/i.test(l)) return "ru";
    }
    return "en";
  }

  const api = {
    lang: "en",
    locales: LOCALES,      // the settings page renders its select from this
    ready: null,
    t(text, ...args) {
      let out = (api.lang !== "en" && map[text]) || text;
      if (args.length) {
        // A translation may inline plural variants as {one|few|many} (or
        // {singular|plural}): the group is picked by the first number.
        if (out.includes("|")) {
          const n = args.find((a) => typeof a === "number");
          out = out.replace(/\{([^{}]*\|[^{}]*)\}/g, (m, forms) => {
            const list = forms.split("|");
            // No number to count: the "many" form is the safe default.
            return n === undefined ? list[list.length - 1] : plural(n, list);
          });
        }
        out = out.replace(/\{(\d+)\}/g, (m, i) =>
          args[Number(i)] !== undefined ? String(args[Number(i)]) : m);
      }
      return out;
    },
    set(langCode) {
      if (!LOCALES.includes(langCode)) return;
      localStorage.setItem("lang", langCode);
      location.reload();
    },
    apply,
    // read-only view of the active locale map, for reverse lookups
    // (e.g. matching a stored Russian preset name to its English key)
    get map() { return map; },
  };

  let map = {};     // en text -> translated text ({} for en)

  // Russian plural rule (one|few|many); two forms mean singular|plural.
  function plural(n, forms) {
    if (forms.length === 2) return n === 1 ? forms[0] : forms[1];
    const abs = Math.abs(n);
    const i = Math.floor(abs);
    if (abs !== i) return forms[1];        // 1.5 поколения
    if (i % 10 === 1 && i % 100 !== 11) return forms[0];
    if (i % 10 >= 2 && i % 10 <= 4 && !(i % 100 >= 12 && i % 100 <= 14)) return forms[1];
    return forms[2];
  }

  async function load() {
    const lang = detect();
    document.documentElement.lang = lang;
    if (lang !== "en") {
      try {
        const res = await fetch(`/static/_locales/${lang}/messages.json`);
        map = await res.json();
        try {
          localStorage.setItem(`i18n_cache_${lang}`, JSON.stringify(map));
        } catch (e) { /* quota full: the cache is only a fallback */ }
      } catch (e) {
        // The server may be down: keep the UI translated from the last copy.
        try {
          map = JSON.parse(localStorage.getItem(`i18n_cache_${lang}`) || "{}");
        } catch (e2) {
          map = {};
        }
        console.error("i18n: failed to load locale", e);
      }
    }
    api.lang = lang;              // en is canonical: nothing to fetch
    if (lang !== "en") apply();
  }

  function apply(root) {
    if (api.lang === "en") return;
    root = root || document;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const plain = n.nodeValue.trim();
      const translated = map[plain];
      if (translated) {
        n.nodeValue = translated;
      }
    }
    for (const attr of ["title", "placeholder", "aria-label", "data-tip"]) {
      for (const el of root.querySelectorAll(`[${attr}]`)) {
        const translated = map[el.getAttribute(attr)];
        if (translated) el.setAttribute(attr, translated);
      }
    }
  }

  window.i18n = api;
  api.ready = load();     // assigned AFTER the api object exists
})();
