"""Train the tool-vs-RAG router (scikit-learn, no LLM).

    python scripts/train_router.py            # train + evaluate + save
    python scripts/train_router.py --eval     # evaluate only, nothing saved

Data = app/router/data/seed.csv (hand-written, edit freely)
     + template sentences generated below for every programme.

Improving it: when the bot routes a real question wrongly, add that question
to seed.csv with the right label (tool / rag) and run this script again.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.router.intent_router import MODEL_PATH, build_pipeline, normalize  # noqa: E402

SEED = ROOT / "app" / "router" / "data" / "seed.csv"
DATASET = ROOT / "app" / "router" / "data" / "router_dataset.csv"

PROGRAMS = [
    "cse", "CSE", "bsc cse", "B.Sc in CSE", "computer science", "bba", "BBA", "llb", "LLB", "eee", "EEE",
    "civil", "civil engineering", "pharmacy", "B.Pharm", "english", "B.A in English", "sociology",
    "economics", "political science", "microbiology", "biochemistry", "development studies",
    "কম্পিউটার সাইন্স", "textile", "nutrition", "সিএসই", "বিবিএ", "ফার্মেসি", "এলএলবি", "ইংরেজি", "ইইই",
]

# A fee/scholarship word in many spellings -> the calculator.
TOOL_TERMS_BN = ["fee", "fees", "fi", "tuition", "tution", "cost", "total cost", "khoroch", "khoros",
                 "scholarship", "scolarship", "waiver", "waver", "discount", "admission fee",
                 "semester fee", "ফি", "খরচ", "টাকা", "স্কলারশিপ", "ওয়েভার", "টিউশন ফি", "মোট খরচ"]
TOOL_TEMPLATES = [
    "{p} er {t} koto", "{p} er {t} koto?", "{p} te {t} koto", "{p} er {t} ta bolen", "{p} {t}",
    "{p} porte koto taka lagbe", "{p} porte total koto lage", "{p} e vorti hote koto lagbe",
    "{p} er jonno koto taka lagbe", "{p} er {t} koto hobe amar", "ami {p} te porte chai {t} koto",
    "{p} te scholarship koto pabo", "ssc 5 hsc 4.5 {p} te scholarship koto",
    "{p} এর {t} কত", "{p} পড়তে কত টাকা লাগবে", "{p} তে ভর্তি হতে কত খরচ", "{p} এ স্কলারশিপ কত পাবো",
    "what is the {t} for {p}", "how much is {p} {t}", "how much does {p} cost",
    "how much scholarship for {p}", "{p} total cost please",
    "{p} পড়তে কত লাগে", "{p} পড়তে কত খরচ", "{p} তে কত দিতে হবে", "{p} porte koto lage",
]
TOOL_TERMS_EN = ["fee", "tuition fee", "cost", "total cost", "scholarship", "waiver", "admission fee"]

# The same programmes without money intent -> RAG.
RAG_TEMPLATES = [
    "{p}", "{p}?", "what about {p}?", "{p} somporke jante chai", "{p} kemon", "{p} er job kemon",
    "{p} te ki ki porano hoy", "{p} er syllabus", "{p} koto bochorer", "{p} te koto credit",
    "{p} er faculty kemon", "{p} er lab kemon", "{p} te admission nite ki ki dorkar",
    "{p} te vorti hote ki lagbe", "{p} porte ki requirement", "{p} er class kobe shuru",
    "{p} er career opportunity", "arts theke {p} pora jabe?", "{p} সম্পর্কে জানতে চাই",
    "{p} তে কি কি পড়ানো হয়", "{p} এর চাকরির সুযোগ", "{p} তে ভর্তির যোগ্যতা কী",
    "tell me about {p}", "is {p} good here", "what subjects are in {p}", "{p} admission requirements",
    "{p} er scholarship er types ki", "{p} er scholarship policy ki",
    "{p} porte chai", "ami {p} porte chai", "{p} e vorti hote chai", "{p} te admission nite chai",
    "{p} পড়তে চাই", "আমি {p} তে ভর্তি হতে চাই", "i want to study {p}", "i want admission in {p}",
]


# Money words that are NOT about tuition: other services, counts, payment
# method and scholarship rules -> RAG. Without these, "koto" alone would
# look like a fee question.
SERVICES = ["hostel", "transport", "bus", "library", "canteen", "cafeteria", "হোস্টেল", "বাস", "ট্রান্সপোর্ট"]
SERVICE_TEMPLATES = ["{s} e thakte koto lage", "{s} fee koto", "{s} e koto taka lage", "{s} er vara koto",
                     "{s} er khoroch koto", "{s} ase?", "{s} er facility kemon", "{s} এ কত টাকা লাগে",
                     "{s} ফি কত", "how much is the {s} fee", "is there a {s}"]
COUNT_QUESTIONS = [
    "koto semester", "koto credit", "koto bochor lagbe", "koto jon student", "ranking koto", "koto din por class",
    "class e koto jon", "koto ta subject", "koto ghonta class", "koto number lagbe admission test e",
    "কত সেমিস্টার", "কত ক্রেডিট", "র‍্যাংকিং কত", "how many semesters", "how many credits",
    "what is the ranking", "how many students", "when does the semester start", "kobe semester start",
    "syllabus ta bolen", "result kobe dibe", "ki ki lagbe", "ki ki document lagbe",
]
PAY_METHODS = ["bkash", "nagad", "rocket", "bank", "card", "online", "বিকাশ", "নগদ", "ব্যাংক"]
PAY_TEMPLATES = ["{m} e fee dewa jay?", "{m} diye payment kora jay?", "fee ki {m} e deya jabe",
                 "{m} এ ফি দেওয়া যায়?", "can i pay fees through {m}"]
PAY_OTHER = ["fee kivabe pay korbo", "fee kothay joma dibo", "installment e fee dewa jay?", "kisti te dewa jay?",
             "payment er last date kobe", "late fee hoy?", "fee jomar niyom ki", "refund pabo?",
             "ফি কিভাবে জমা দেব", "কিস্তিতে দেওয়া যায়?", "how do i pay the fee", "can i pay in installments"]
SPECIAL_POLICY = ["sibling scholarship ase?", "bhai bon eksathe porle waiver ase?", "muktijoddha quota ase?",
                  "freedom fighter quota scholarship ase?", "do you give scholarships for siblings",
                  "is there a freedom fighter quota", "ভাইবোন একসাথে পড়লে ছাড় আছে?", "মুক্তিযোদ্ধা কোটা আছে?",
                  "fee kombe?", "fee ki barbe?", "will the fee increase"]
# A bare result or a count is an answer to a follow-up, not a money question;
# the history rules in scholarship_flow handle those. Prices of things other
# than tuition (form, book) are in the knowledge base.
RESULTS_AND_COUNTS = ["hsc 4.8", "ssc 5", "ssc 4.5", "hsc 5.00", "amar gpa 4.5", "ssc te 4.5 hsc te 5",
                      "gpa 3.5", "diploma 3.2", "এসএসসি ৫", "এইচএসসি ৪.৮", "amar ssc te 4.5, cse porte parbo?",
                      "amar point 2. amiki admission nite parbo?", "gpa 3 hole ki chance ase", "2025", "2024 e pass",
                      "amar 2 ta question ache", "ar ekta question", "3 ta program er kotha bolben",
                      "amar 2 jon bondhu o vorti hobe", "ami 2024 e hsc diyechi"]
OTHER_PRICES = ["admission form er dam koto?", "form er dam koto", "admission form ar boi er dam koto?",
                "boi er dam koto", "prospectus er dam koto", "ভর্তি ফরমের দাম কত?", "ফরমের দাম কত",
                "বইয়ের দাম কত", "how much is the admission form", "price of the prospectus"]
POLICY_TERMS = ["scholarship", "waiver", "স্কলারশিপ", "ওয়েভার"]
POLICY_TEMPLATES = ["{w} er niyom ki", "{w} er rules ki", "{w} er types ki ki", "{w} policy ki",
                    "{w} pete ki document lagbe", "{w} apply kivabe", "{w} dhore rakhte koto cgpa lagbe",
                    "{w} ki kete jay", "{w} er condition ki", "{w} এর নিয়ম কী", "{w} পেতে কি কাগজ লাগে",
                    "{w} এর ধরন কী কী", "what is the {w} policy", "what are the {w} rules",
                    "what documents are needed for {w}"]
EXTRA_TOOL = ["meyeder jonno koto chhar", "মেয়েদের জন্য কত ছাড়", "ছেলেদের জন্য কত ছাড়", "amar jonno koto chhar",
              "budget {b} lakh, {p} pora jabe?", "{b} lakh e {p} pora sesh hobe?", "shob kichu miliye koto",
              "sob kichui", "shob kichui", "সব মিলিয়ে কত", "পুরো কোর্সে কত টাকা",
              "how much money do i need", "how much do i have to pay in total", "টোটাল কস্ট", "সেমিস্টার ফি কত",
              "eto taka dite parbo na", "eto taka to ami dite parbo na {b}000 er moddhe hobe?",
              "kom takay pora jay emon kichu ase", "amar budget kom", "{b}000 takar moddhe hobe?",
              "এত টাকা দিতে পারবো না", "কম টাকায় পড়া যাবে?", "i cannot pay that much", "it is too expensive"]


def generated(rng: random.Random) -> list[tuple[str, str]]:
    rows = []
    for s in SERVICES:
        rows += [(t.format(s=s), "rag") for t in SERVICE_TEMPLATES]
    rows += [(q, "rag") for q in COUNT_QUESTIONS + PAY_OTHER + SPECIAL_POLICY + RESULTS_AND_COUNTS + OTHER_PRICES]
    for m in PAY_METHODS:
        rows += [(t.format(m=m), "rag") for t in PAY_TEMPLATES]
    for w in POLICY_TERMS:
        rows += [(t.format(w=w), "rag") for t in POLICY_TEMPLATES]
    for t in TOOL_TERMS_BN:
        rows += [(f"{t} koto", "tool"), (f"{t} কত", "tool"), (f"amar {t} koto hobe", "tool")]
    for t in TOOL_TERMS_EN:
        rows += [(f"how much is the {t}", "tool"), (f"what will my {t} be", "tool")]
    for t in EXTRA_TOOL:
        rows += [(t.format(b=rng.choice([2, 3, 4, 5]), p=rng.choice(PROGRAMS)), "tool") for _ in range(2)]
    for p in PROGRAMS:
        for tpl in TOOL_TEMPLATES:
            terms = TOOL_TERMS_EN if tpl[:1].isascii() and tpl.startswith(("what", "how")) else TOOL_TERMS_BN
            rows.append((tpl.format(p=p, t=rng.choice(terms)), "tool"))
        for tpl in RAG_TEMPLATES:
            rows.append((tpl.format(p=p), "rag"))
    return rows


def seed_rows() -> list[tuple[str, str]]:
    with SEED.open(encoding="utf-8") as f:
        return [(r["text"], r["label"].strip()) for r in csv.DictReader(f) if r["text"].strip()]


def build_dataset() -> list[tuple[str, str, str]]:
    """seed + templates, de-duplicated, as (text, label, source)."""
    rng = random.Random(42)
    rows, seen = [], set()
    for source, items in (("seed", seed_rows()), ("generated", generated(rng))):
        for text, label in items:
            key = (normalize(text), label)
            if key not in seen:
                seen.add(key)
                rows.append((text, label, source))
    return rows


def export_dataset() -> None:
    rows = build_dataset()
    with DATASET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label", "source"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {DATASET.relative_to(ROOT)}")


def load_dataset() -> list[tuple[str, str, str]]:
    """The dataset file is the source of truth once it exists."""
    if not DATASET.exists():
        return build_dataset()
    with DATASET.open(encoding="utf-8-sig") as f:
        return [(r["text"], r["label"].strip(), r.get("source") or "seed")
                for r in csv.DictReader(f) if r["text"].strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="evaluate only, do not save")
    parser.add_argument("--export", action="store_true",
                        help="rebuild router_dataset.csv from seed.csv + templates, then exit")
    args = parser.parse_args()
    if args.export:
        export_dataset()
        return

    from sklearn.metrics import classification_report
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    rows = load_dataset()
    # Hand-written rows first, so the CV below can score exactly those.
    rows.sort(key=lambda r: r[2] != "seed")
    seed = [(t, l) for t, l, src in rows if src == "seed"]
    data = [(t, l) for t, l, _ in rows]
    X = [normalize(t) for t, _ in data]
    y = [label for _, label in data]
    print(f"dataset: {DATASET.name if DATASET.exists() else 'built in memory'}")
    print(f"examples: {len(data)}  (hand-written {len(seed)}, generated {len(data) - len(seed)})")
    print(f"tool={y.count('tool')}  rag={y.count('rag')}")

    # Honest check: score the hand-written seed rows with models that never saw
    # them (templates alone are too easy to score on).
    n = len(seed)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    seed_pred = [None] * n
    for train_idx, test_idx in folds.split(X[:n], y[:n]):
        keep = set(train_idx) | set(range(n, len(X)))
        model = build_pipeline().fit([X[i] for i in keep], [y[i] for i in keep])
        for i, pred in zip(test_idx, model.predict([X[i] for i in test_idx])):
            seed_pred[i] = pred
    print("\n5-fold CV on hand-written seed rows:")
    print(classification_report(y[:n], seed_pred, digits=3))
    wrong = [(seed[i][0], y[i], seed_pred[i]) for i in range(n) if seed_pred[i] != y[i]]
    for text, want, got in wrong:
        print(f"  MISS want={want:<4} got={got:<4} {text}")

    if args.eval:
        return
    import joblib

    model = build_pipeline().fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"\nsaved -> {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
