"""Local fixtures and a cross-check on the published, anonymized SBS votes."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from sbs_review import prepare, score, summarize, template


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.target = self.source / "review"
        self.key = self.source / "sbs_key.csv"
        self.key.write_text(
            "code,study,sample,request,experiment_side,same\n"
            "s001,H1,random,secret1,L,True\n"
            "s002,H1,random,secret2,L,False\n"
            "s003,H1,changed,secret3,R,False\n"
            "s004,H2,random,secret2,R,False\n", encoding="utf-8")
        (self.source / "sbs_cards.txt").write_text(
            's002 ["甲", "AB","BA",{"A":"优","B":"劣"}]\n'
            's003 ["乙", "B","A",{"A":"优","B":"劣"}]\n'
            's004 ["</script><script>alert()", "B","A",{"A":"优","B":"劣"}]\n', encoding="utf-8")

    def form(self, rater):
        page = (self.target / f"review_{rater}.html").read_text(encoding="utf-8")
        for secret in ("secret", "s002", "H1", "H2", "changed", "mapping", "</script><script>"):
            self.assertNotIn(secret, page)
        start = page.split("const {cards, token, filename} = ")[1]
        return json.JSONDecoder().raw_decode(start)[0]

    def test_roundtrip(self):
        prepare(self.source, self.target, 42)
        paths = []
        for rater in "ab":
            payload = self.form(rater)
            self.assertEqual(len(payload["cards"]), 3)
            votes = []
            for query, left, right in payload["cards"]:
                if query == "乙":
                    votes.append("?" if rater == "a" else "T")
                elif query == "甲":
                    votes.append("L" if left[0] == "优" else "R")
                else:
                    votes.append("L" if left[0] == "劣" else "R")
            path = self.target / payload["filename"]
            path.write_text(json.dumps(dict(token=payload["token"], votes=votes)), encoding="utf-8")
            paths.append(path)
        with self.assertRaises(ValueError):
            score(self.target, *paths[::-1])
        score(self.target, *paths)
        self.assertFalse((self.target / "pairs.csv").exists())
        score(self.target, *paths, pairs=True)
        pairs = read_csv(self.target / "pairs.csv")
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs[0], dict(code="s001", study="H1", sample="random", same="True", a="T", b="T"))
        self.assertEqual((pairs[2]["a"], pairs[2]["b"]), ("?", "T"))
        self.assertNotIn("secret", (self.target / "pairs.csv").read_text(encoding="utf-8"))
        changed, random, h2 = read_csv(self.target / "summary.csv")
        self.assertEqual((changed["disagreement"], changed["a_?"], changed["agreement"]), ("1", "1", ""))
        self.assertEqual((random["both_exp"], random["both_T"], random["same"]), ("1", "1", "1"))
        self.assertEqual((random["judged_by_both"], random["kappa"]), ("1", ""))
        self.assertEqual(h2["both_base"], "1")

    def test_refuse_bad_answers(self):
        prepare(self.source, self.target, 1)
        payload = self.form("a")
        path = self.target / "draft.json"
        for votes in (["T", None, "?"], ["R"]*2, ["R", "R", "x"]):
            path.write_text(json.dumps(dict(token=payload["token"], votes=votes)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete answers for a"):
                score(self.target, path, path)
        self.assertFalse((self.target / "summary.csv").exists())

    def test_translation_keeps_token_order_sides_and_originals(self):
        source_form = self.source / "original"
        prepare(self.source, source_form, 42)
        path = self.source / "translations.json"
        template(self.source, path)
        blank = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(blank), 5)
        self.assertEqual(set(blank.values()), {""})
        translations = {text: f"Перевод {i}" for i, text in enumerate(blank)}
        translations["甲"] = "</script>\u2028__LANG__\u2029"
        path.write_text(json.dumps(translations), encoding="utf-8")
        with self.assertRaises(FileExistsError):
            template(self.source, path)
        prepare(self.source, self.target, 42, translations=path)
        self.assertEqual((self.target / "key.json").read_bytes(), (source_form / "key.json").read_bytes())
        for rater in "ab":
            name = f"review_{rater}.html"
            old_page = (source_form / name).read_text(encoding="utf-8")
            self.assertNotIn('id="language"', old_page)
            original = json.JSONDecoder().raw_decode(old_page.split("const {cards, token, filename} = ")[1])[0]
            new_page = (self.target / name).read_text(encoding="utf-8")
            self.assertIn('id="language"', new_page)
            self.assertEqual(new_page.count("</script>"), 1)
            self.assertNotIn("\u2028", new_page)
            payload = self.form(rater)
            cards = json.JSONDecoder().raw_decode(new_page.split("const originals = ")[1])[0]
            self.assertEqual(dict(payload, cards=cards), original)
            for (query, left, right), result in zip(cards, payload["cards"], strict=True):
                self.assertEqual(result, [translations[query], list(map(translations.get, left)),
                                          list(map(translations.get, right))])

    def test_invalid_translations_leave_no_partial_output(self):
        path = self.source / "translations.json"
        template(self.source, path)
        blank = json.loads(path.read_text(encoding="utf-8"))
        for data in ([], {}, blank, dict.fromkeys(blank, "  "), dict.fromkeys(blank, 2)):
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare(self.source, self.target, 42, translations=path)
            self.assertFalse(self.target.exists())

    def test_overlap_with_changed_sample_rejected(self):
        self.key.write_text(self.key.read_text().replace("secret3", "secret2"))
        with self.assertRaises(ValueError):
            prepare(self.source, self.target, 42)

    def test_agreement_and_abstention(self):
        pairs = [("exp", "exp"), ("base", "base"), ("T", "exp"), ("T", "T"), ("?", "?"), ("T", "?")]
        rows = [dict(study="H1", sample="random", same=False, a=a, b=b) for a, b in pairs]
        result, = summarize(rows)
        self.assertEqual(result["agreed_when_different"], 4)
        self.assertEqual(result["judged_by_both"], 4)
        self.assertEqual(result["both_?"], 1)
        self.assertEqual(result["agreement"], .75)
        self.assertAlmostEqual(result["kappa"], 7/11)

    def test_automatic_summary_matches_votes_and_original_sample(self):
        root = Path(__file__).resolve().parents[2] / "results"
        rows = read_csv(root / "sbs_automatic" / "pairs.csv")
        original = read_csv(root / "blind_sbs.csv")
        self.assertEqual(len(rows), 140)
        for row, prior in zip(rows, original, strict=True):
            for key in ("code", "study", "sample", "same"):
                self.assertEqual(row[key], prior[key])
            row["same"] = row["same"] == "True"
            for key in ("a", "b"):
                self.assertIn(row[key], {"T"} if row["same"] else {"T", "?", "base", "exp"})
        expected = read_csv(root / "sbs_automatic" / "summary.csv")
        self.assertEqual(len(expected), 4)
        for actual, ref in zip(summarize(rows), expected, strict=True):
            self.assertEqual({k: str(v) if v is not None else "" for k, v in actual.items()}, ref)

    def test_matches_published_summary(self):
        results = Path(__file__).resolve().parents[2] / "results"
        rows = read_csv(results / "blind_sbs.csv")
        for row in rows:
            row["same"] = row["same"] == "True"
        summary = list(summarize(rows))
        expected = read_csv(results / "sbs.csv")
        self.assertEqual(len(summary), len(expected))
        for actual, reference in zip(summary, expected):
            self.assertEqual({k: str(actual[k]) for k in reference}, reference)


if __name__ == "__main__":
    unittest.main()
