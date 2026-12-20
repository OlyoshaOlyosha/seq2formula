// Report UI strings that have no Russian translation.
// Scans the static HTML (text nodes and the attributes i18n.apply covers)
// and the literal i18n.t("...") keys in the JS, then diffs against the ru map.
// Usage: node scripts/check_i18n.mjs   (run from the repo root)
import { readFileSync } from "node:fs";

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8");
const ru = JSON.parse(read("static/_locales/ru/messages.json"));

const html = ["static/index.html", "static/neuro.html"].map(read).join("\n");
const js = ["static/app.js", "static/neuro.js", "static/i18n.js"].map(read).join("\n");

// text nodes: drop scripts/styles/comments/tags, keep lines with letters
const bare = html
  .replace(/<script[\s\S]*?<\/script>/g, "")
  .replace(/<style[\s\S]*?<\/style>/g, "")
  .replace(/<!--[\s\S]*?-->/g, "")
  .replace(/<[^>]+>/g, "\n");
const texts = new Set();
for (const line of bare.split("\n")) {
  const t = line.replace(/\s+/g, " ").trim();
  if (t.length > 1 && /[A-Za-z]/.test(t)) texts.add(t);
}
// attributes i18n.apply translates (the DOM decodes HTML entities)
const unescape = (s) => s.replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/&amp;/g, "&");
for (const m of html.matchAll(/\b(?:title|placeholder|aria-label|data-tip)="([^"]+)"/g)) {
  if (/[A-Za-z]/.test(m[1])) texts.add(unescape(m[1]));
}
// literal translation keys in the JS
for (const m of js.matchAll(/i18n\.t\(\s*"([^"]+)"/g)) texts.add(m[1]);

const missing = [...texts].filter((t) => !(t in ru)).sort();
console.log(`${texts.size} strings checked, ${missing.length} without a ru translation`);
for (const t of missing) console.log("  " + JSON.stringify(t));
