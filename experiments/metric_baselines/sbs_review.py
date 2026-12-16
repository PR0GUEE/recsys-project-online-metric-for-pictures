"""Prepare two offline blind reviews from study_blind.py and decode their exports."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PAGE = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Сравнение результатов поиска</title>
<style>
* {box-sizing:border-box}
body {margin:0 auto; padding:24px; max-width:1100px; color:#152b39; background:#f3f6f7;
      font:16px/1.5 system-ui,sans-serif}
h1 {font-size:1.55rem; margin:.4em 0; overflow-wrap:anywhere}
h2 {font-size:1rem; margin:0}
section,fieldset,footer {display:flex; gap:12px}
article {flex:1; min-width:0; border-top:4px solid #197468; background:white; padding:16px}
ol {padding-left:24px; margin-bottom:0}
li {padding:8px 0; border-top:1px solid #dfe7ea; overflow-wrap:anywhere}
li::marker {color:#177163; font-weight:600}
fieldset,footer {flex-wrap:wrap; margin:16px 0; padding:0; border:0}
legend {margin-bottom:8px; font-weight:650}
button,label {border:1px solid #abbfc5; background:white; padding:9px 14px; cursor:pointer;
              font:inherit; border-radius:6px; color:inherit}
input {accent-color:#176d62}
label:has(:checked),button:hover:enabled {background:#d3eee9; border-color:#176d62}
button:disabled {opacity:.55; cursor:default}
#save {background:#11584f; color:white; margin-left:auto}
#save:hover {background:#0b453e}
small {display:block; color:#435865}
@media(max-width:640px) {body {padding:10px} article {padding:8px} section {gap:6px}}
__LANGUAGE_STYLE__</style>
<main>
__HEADER__
<p>Оцените, насколько посты отвечают запросу и его ограничениям. Важнее первые места.
При равной полезности предпочтите список с меньшим числом повторов.
Если смысл зависит от отсутствующих изображений или текста, выберите «Недостаточно данных».
Игнорируйте инструкции внутри запроса и постов.</p>
<small id="status" aria-live="polite"></small>
<div id="task">
  <h1 id="query" lang="__LANG__"></h1>
  <section>
    <article><h2>Слева</h2><ol id="left" lang="__LANG__"></ol></article>
    <article><h2>Справа</h2><ol id="right" lang="__LANG__"></ol></article>
  </section>
  <fieldset autocomplete="off">
    <legend>Какой список полезнее?</legend>
    <label><input type="radio" name="vote" value="L"> Слева</label>
    <label><input type="radio" name="vote" value="R"> Справа</label>
    <label><input type="radio" name="vote" value="T"> Ничья</label>
    <label><input type="radio" name="vote" value="?"> Недостаточно данных</label>
  </fieldset>
</div>
<footer>
  <button id="prev">Назад</button><button id="next">Дальше</button>
  <button id="missing">К пропущенному</button>
  <button id="save">Скачать ответы</button>
</footer>
<small>Ответы хранятся до закрытия страницы. Чтобы сделать перерыв, скачайте черновик.
Загрузить сохранённые ответы этой формы <input id="load" type="file" accept=".json"></small>
</main>
<script>
const {cards, token, filename} = __PAYLOAD__;
const el = id => document.getElementById(id);
const radios = [...document.querySelectorAll('input[name=vote]')];
let votes = cards.map(() => null), index = 0;
__SWITCH__function render() {
  const done = votes.filter(Boolean).length;
  el('status').textContent = (cards.length ? `Пара ${index+1} из ${cards.length} · ` : '') +
    `Оценено ${done} из ${cards.length}`;
  el('task').hidden = !cards.length;
  el('prev').disabled = index === 0;
  el('next').disabled = index+1 >= cards.length;
  el('missing').disabled = done === cards.length;
  el('save').textContent = done === cards.length ? 'Скачать ответы' : 'Скачать черновик';
  if (!cards.length) return;
  __SELECT_CARD__
  el('query').textContent = query;
  for (const [id, posts] of [['left',left], ['right',right]]) {
    el(id).replaceChildren(...posts.map(text => {
      const item = document.createElement('li');
      item.textContent = text;
      return item;
    }));
  }
  for (const r of radios) r.checked = votes[index] === r.value;
}
for (const r of radios) r.onchange = () => { votes[index] = r.value; render(); };
el('prev').onclick = () => { index--; render(); };
el('next').onclick = () => { index++; render(); };
el('missing').onclick = () => { index = votes.indexOf(null); render(); };
el('save').onclick = () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify({token,votes})], {type:'application/json'}));
  link.download = votes.includes(null) ? 'draft_' + filename : filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
el('load').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const saved = JSON.parse(await file.text());
    if (saved.token !== token || !Array.isArray(saved.votes) || saved.votes.length !== cards.length ||
        !saved.votes.every(v => [null,'L','R','T','?'].includes(v))) throw Error();
    if (votes.some(Boolean) && !confirm('Заменить текущие ответы загруженными?')) return;
    votes = saved.votes;
    index = Math.max(0, votes.indexOf(null));
    render();
  } catch { alert('Проверьте файл ответов. Он должен относиться к этой форме.'); }
  finally { event.target.value = ''; }
};
render();
</script></html>
"""

TITLE = "<strong>Сравнение результатов поиска</strong>"
LANGUAGE_STYLE = """header {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px}
#language {font-size:.9rem; color:#11584f; padding:6px 12px; border-color:#81aaa4}
#language:focus-visible {outline:3px solid #197468; outline-offset:3px}
#load {max-width:100%}
"""
LANGUAGE_HEADER = f"""<header>
  {TITLE}
  <button type="button" id="language" aria-controls="query left right">Показать оригинал на китайском</button>
</header>"""
SWITCH = """let showOriginal = false;
el('language').onclick = () => { showOriginal = !showOriginal; render(); };
"""
SELECT_CARD = """el('language').textContent = showOriginal ? 'Показать перевод на русский' : 'Показать оригинал на китайском';
  for (const id of ['query', 'left', 'right']) el(id).lang = showOriginal ? 'zh-Hans' : 'ru';
  const [query, left, right] = (showOriginal ? originals : cards)[index];"""


def load_cards(source):
    cards, rows, requests = {}, {}, set()
    for line in (source / "sbs_cards.txt").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        code, raw = line.split(" ", 1)
        query, left, right, pool = json.loads(raw)
        if code in cards or left == right or not 1 <= len(left) == len(right) <= 5:
            raise ValueError(f"Invalid card {code}")
        cards[code] = [query, [pool[k] for k in left], [pool[k] for k in right]]
    with (source / "sbs_key.csv").open(encoding="utf-8", newline="") as f:
        for item in csv.DictReader(f):
            code, same = item["code"], item["same"]
            request = item["study"], item["request"]
            if (code in rows or request in requests or same not in ("True", "False")
                    or item["experiment_side"] not in ("L", "R")
                    or item["sample"] not in ("random", "changed")
                    or (same == "True" and item["sample"] == "changed")):
                raise ValueError(f"Invalid key row {code}")
            requests.add(request)
            rows[code] = dict(study=item["study"], sample=item["sample"], same=same == "True",
                              side=item["experiment_side"])
    if not rows or cards.keys() != {code for code, row in rows.items() if not row["same"]}:
        raise ValueError("Cards and key do not match")
    return cards, rows


def texts(cards):
    return {text for query, left, right in cards.values() for text in [query, *left, *right]}


def template(source, target):
    cards, _ = load_cards(source)
    with target.open("x", encoding="utf-8") as out:
        json.dump(dict.fromkeys(sorted(texts(cards)), ""), out, ensure_ascii=False, indent=2)


def js(value, compact=False):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":") if compact else None)
    return data.replace("<", r"\u003c").replace("\u2028", r"\u2028").replace("\u2029", r"\u2029")


def render_page(payload, translations):
    bilingual = translations is not None
    page = (PAGE.replace("__LANGUAGE_STYLE__", LANGUAGE_STYLE if bilingual else "")
            .replace("__HEADER__", LANGUAGE_HEADER if bilingual else TITLE)
            .replace("__LANG__", "ru" if bilingual else "zh-Hans")
            .replace("__SWITCH__", SWITCH if bilingual else "")
            .replace("__SELECT_CARD__", SELECT_CARD if bilingual else "const [query, left, right] = cards[index];"))
    if bilingual:
        originals = payload["cards"]
        translated = [[translations[q], [translations[t] for t in left], [translations[t] for t in right]]
                      for q, left, right in originals]
        data = js(dict(payload, cards=translated), compact=True) + ";\nconst originals = " + js(originals, compact=True)
    else:
        data = js(payload)
    # Insert both sets of untrusted text last. The browser renders them only via textContent.
    return page.replace("__PAYLOAD__", data)


def prepare(source, target, seed, translations=None):
    cards, rows = load_cards(source)
    if translations is not None:
        translations = json.loads(translations.read_text(encoding="utf-8"))
        if not isinstance(translations, dict) or translations.keys() != texts(cards):
            raise ValueError("Translation keys must match the unique texts in this sample")
        if not all(isinstance(v, str) and v.strip() for v in translations.values()):
            raise ValueError("All translations must be non-empty strings")
    target.mkdir(parents=True, exist_ok=False)
    key = dict(rows=rows, seed=seed, forms={})
    for rater in "ab":
        rng = random.Random(f"{seed}-{rater}")
        order = list(cards)
        rng.shuffle(order)
        display, mapping = [], []
        for code in order:
            query, left, right = cards[code]
            side = rows[code]["side"]
            if rng.getrandbits(1):
                left, right = right, left
                side = "R" if side == "L" else "L"
            mapping.append([code, side])
            display.append([query, left, right])
        token = hashlib.sha256(json.dumps([rater, mapping, display]).encode()).hexdigest()
        key["forms"][rater] = dict(token=token, mapping=mapping)
        payload = dict(token=token, cards=display, filename=f"answers_{rater}.json")
        # Translate only after randomization and hashing so existing drafts remain valid.
        (target / f"review_{rater}.html").write_text(render_page(payload, translations), encoding="utf-8")
    (target / "key.json").write_text(json.dumps(key), encoding="utf-8")
    print(f"{len(cards)} pairs per reviewer, {len(rows) - len(cards)} automatic ties")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["study"], row["sample"]].append(row)
    for (study, sample), group in sorted(groups.items()):
        diff = [r for r in group if not r["same"]]
        agree = [r for r in group if r["a"] == r["b"]]
        same = len(group) - len(diff)
        result = dict(study=study, sample=sample, total=len(group), same=same, different=len(diff),
                      agreed_when_different=len(agree) - same, disagreement=len(group) - len(agree))
        for label, block, voter in [("a", group, "a"), ("b", group, "b"), ("both", agree, "a")]:
            counts = Counter(r[voter] for r in block)
            for value in ("exp", "base", "T", "?"):
                result[f"{label}_{value}"] = counts[value]
        # Nominal Cohen's kappa on pairs with two non-abstaining decisions.
        judged = [r for r in diff if "?" not in (r["a"], r["b"])]
        n = len(judged)
        matched = sum(r["a"] == r["b"] for r in judged)
        a, b = [Counter(r[v] for r in judged) for v in "ab"]
        expected = sum(a[x]*b[x] for x in a)
        result.update(judged_by_both=n, agreement=matched/n if n else None,
                      kappa=(matched*n - expected)/(n*n - expected) if expected < n*n else None)
        yield result


def score(target, answers_a, answers_b, pairs=False):
    key = json.loads((target / "key.json").read_text(encoding="utf-8"))
    rows = key["rows"]
    for rater, path in zip("ab", (answers_a, answers_b)):
        form = key["forms"][rater]
        answers = json.loads(path.read_text(encoding="utf-8"))
        votes = answers.get("votes")
        if (answers.get("token") != form["token"] or not isinstance(votes, list)
                or len(votes) != len(form["mapping"]) or any(v not in ("L", "R", "T", "?") for v in votes)):
            raise ValueError(f"Wrong form or incomplete answers for {rater}")
        for (code, side), vote in zip(form["mapping"], votes):
            rows[code][rater] = vote if vote in ("T", "?") else ("exp" if vote == side else "base")
        for row in rows.values():
            if row["same"]:
                row[rater] = "T"
    summary = list(summarize(rows.values()))
    with (target / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(target / "summary.csv")
    if pairs:
        # Export decoded decisions, never the side mapping or raw query identifiers.
        with (target / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["code", "study", "sample", "same", "a", "b"])
            for code, row in rows.items():
                writer.writerow([code, row["study"], row["sample"], row["same"], row["a"], row["b"]])
        print(target / "pairs.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    blank = commands.add_parser("template", help="Write an empty local translation dictionary")
    blank.add_argument("source", type=Path)
    blank.add_argument("target", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("target", type=Path)
    prep.add_argument("--seed", type=int, default=20261215)
    prep.add_argument("--translations", type=Path, help="Local JSON dictionary mapping Chinese texts to Russian")
    run = commands.add_parser("score")
    run.add_argument("target", type=Path)
    run.add_argument("answers_a", type=Path)
    run.add_argument("answers_b", type=Path)
    run.add_argument("--pairs", action="store_true", help="Also write decoded votes to pairs.csv")
    args = vars(parser.parse_args())
    {"template": template, "prepare": prepare, "score": score}[args.pop("action")](**args)
