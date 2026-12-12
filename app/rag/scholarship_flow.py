"""Deterministic routing and follow-up collection for DIU fee calculations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
import re

from app.config import settings
from app.rag.program_catalog import (
    MAX_PROGRAMS,
    Program,
    ProgramMatch,
    ambiguous_duration,
    course_id,
    find_program,
    find_programs,
    programs_named,
)

_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_NUMBER = r"(\d{1,2}(?:\.\d{1,2})?)"
_GENERAL_POLICY = re.compile(
    r"\b(?:types?|kinds?|documents?|papers?|rules?|policy|process|criteria|"
    r"requirements?|how to apply)\b|ধরন|কাগজ|নিয়ম|নীতি|প্রক্রিয়া|যোগ্যতা",
    re.I,
)
_FEE_TERMS = re.compile(
    r"\b(?:fee|fees|tuition|cost|admission fee|total fee|total cost|khoroch|taka)\b|"
    r"ফি|খরচ|টাকা|কস্ট",
    re.I,
)
_SCHOLARSHIP_TERMS = re.compile(
    r"\b(?:scholarship|waiver|discount|merit)\b|স্কলারশিপ|বৃত্তি|ওয়েভার|ছাড়",
    re.I,
)
_UNRELATED_TOPICS = re.compile(
    r"\b(?:hostel|transport|job|career|library|cafeteria|visa|documents?)\b|"
    r"হোস্টেল|পরিবহন|চাকরি|লাইব্রেরি|ক্যান্টিন",
    re.I,
)
_SSC = re.compile(r"\bs\.?\s?s\.?\s?c\b|এসএসসি", re.I)
_HSC = re.compile(r"\bh\.?\s?s\.?\s?c\b|উচ্চ\s*মাধ্যমিক|এইচএসসি", re.I)
_DIPLOMA = re.compile(r"\bdiploma\b|ডিপ্লোমা", re.I)
_MALE = re.compile(r"\b(?:male|man|boy|chele|cele)\b|পুরুষ|ছেলে", re.I)
_FEMALE = re.compile(r"\b(?:female|woman|girl|meye|meyee|mey)\b|মহিলা|নারী|মে(?:\u09df|\u09af\u09bc)ে", re.I)
_WEEKEND = re.compile(r"\b(?:friday|saturday|fri\s*[-/]\s*sat|weekend)\b|শুক্র|শনি", re.I)
_WEEKDAY = re.compile(r"\b(?:weekday|weekdays|non[- ]?friday|other days)\b|অন্যান্য দিন", re.I)
_PASSING_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
# "this year" / "গতবার" instead of a number. Groups, in match priority:
# "N years ago", two years back, one year back, the current batch.
# The Bangla lookahead keeps বার from matching বার্তা, বারো or বারান্দা.
_END = r"(?:ও|ই)?(?![ঀ-৿])"
_BOCHOR = rf"(?:(?:বছর|সাল|বার|ইয়ার|ইয়ার)(?:ে|ের)?{_END}|(?:bochor|bosor|bochhor|year|sale?|bar(?:er?)?)\b)"
_AGO_UNIT = r"(?:বছর|সাল|(?:bochor|bosor|bochhor|saal|years?|yrs?)\b)"
_RELATIVE_YEAR = re.compile(
    rf"(?:(?<![\d.])(?P<n>[1-5])|(?P<word>দুই|\bdui\b|তিন|\btin\b))\s*{_AGO_UNIT}\s*(?:আগে|(?:age|ago|back)\b)"
    rf"|(?P<two>(?:(?:গত\s*(?:বার|বছর)ের|তার)ও?\s*আগের|\bgoto\s*(?:bar|bochor|bosor)(?:er|r)\s*ager)\s*{_BOCHOR}"
    r"|\byear\s+before\s+last\b)"
    rf"|(?P<one>(?:(?:এই\s*বছরের|এর)\s*)?(?<![ঀ-৿])আগের\s*{_BOCHOR}"
    rf"|(?:গত|গেল|লাস্ট|প্রিভিয়াস|প্রিভিয়াস)\s*{_BOCHOR}"
    r"|\b(?:last|previous|prev)\s*(?:year|yr)\b|\b(?:goto?|gotto|gata|gelo|ager)\s*(?:bar(?:er?)?|bochor|bosor|year|sale?)\b)"
    rf"|(?P<now>(?<![ঀ-৿])(?:(?:এবার|এইবার)(?:ে|ের)?{_END}|(?:এই|এ|চলতি)\s*{_BOCHOR}|রিসেন্ট(?:লি)?)"
    r"|\b(?:(?:this|current)\s*(?:year|yr)|recent(?:ly)?|(?:ei|ai|e)\s*(?:bar(?:er?)?|bochor|bosor|year|sale?))\b)",
    re.I,
)
# "ebar vorti hobo" and "এবার বলুন" are not about when the HSC was passed.
_NOT_PASSING = re.compile(
    r"\S*\s*(?:\S+\s+)?(?:ভর্তি|vorti|bhorti|admission|পড়তে|পড়তে|porte|বল|bol|জানা|janan|janaben)", re.I
)
# Statements that the exam was taken: not "pass korle", "pass mark" or "dibo".
_PASSED = re.compile(
    r"\bpass(?:ed)?\b(?!\s*(?:mark|korle))|(?:পাস|পাশ)(?!\s*(?:করলে|মার্ক))"
    r"|\b(?:completed|complete\s+kor\w+|sesh\s+kor\w+|dis[ie]|diyech\w*|dilam|dicchi|dissi)\b"
    r"|দি(?:য়|য়)েছ[িে](?!ল)|দিচ্ছি|দিছি|দিলাম|কমপ্লিট\s*কর|শেষ\s*কর",
    re.I,
)
_FAILED = re.compile(r"\bfail|ফেল", re.I)
# A batch reply that is only the year phrase and words like these.
_YEAR_FILLER = re.compile(
    r"\b(?:hsc|inter|diploma|sir|vai|ji|e|a|ami|i|in|it|was|disi|korsi|korechi)\b"
    r"|এইচএসসি|ইন্টার|ডিপ্লোমা|স্যার|ভাই|জি|আমি|করেছি|করছি|সালে|[\W_]",
    re.I,
)
_SECONDARY_NAMED = re.compile(rf"{_HSC.pattern}|{_DIPLOMA.pattern}|\binter\b|ইন্টার(?!ন)", re.I)
# Another exam's year, unless HSC or the results are in the same message.
_OTHER_EXAM = re.compile(r"ssc|এসএসসি|dakhil|দাখিল|master|মাস্টার", re.I)
# HSC results come out around October; before that, "this year" is last year's batch.
_HSC_RESULT_MONTH = 10
_PHONE_NUMBER = re.compile(
    r"(?<!\d)(?:(?:\+?880[\s-]?1[3-9])|01[3-9])(?:[\s().-]*\d){8}(?!\d)"
)
_POSTGRAD = re.compile(
    r"(?<!\w)(?:ll\.?\s?m|e?mba|m\.?\s?sc|mss|masters?|m\.?\s?pharm|"
    r"m\.?\s?[as](?=\s+in\s)|post[\s-]?graduat(?:e|ion|uate)?)(?!\w)|"
    r"এলএলএম|এমবিএ|এমএসসি|এমএসএস|মাস্টার্স|মাস্টার|স্নাতকোত্তর|পোস্ট[\s-]?গ্র্যাজুয়েট",
    re.I,
)


@dataclass(frozen=True)
class Score:
    value: Decimal
    scale: int | None


@dataclass(frozen=True)
class ApplicantFacts:
    program_match: ProgramMatch
    program: Program | None
    diploma: bool | None
    diploma_batch: str | None
    ssc: Score | None
    secondary: Score | None
    gender: str | None
    passing_year: int | None = None
    phone_number: str | None = None
    pending_secondary: Score | None = None
    duration_choices: tuple[str, ...] = ()
    unsupported_path: bool = False


# "SSC and HSC: 5 and 4.5", "SSC/HSC 5/4.5", "এসএসসি ও এইচএসসি তে ৫ ও ৪.৫":
# both labels first, then both results. Rewritten to "SSC 5 HSC 4.5" so each
# label owns its own number instead of both grabbing the first one.
_SEP = r"\s*(?:and|ও|&|/|,|r|o)?\s*"
_PAIRED = re.compile(
    rf"(?P<a>{_SSC.pattern}){_SEP}(?P<b>{_HSC.pattern}|{_DIPLOMA.pattern})"
    rf"(?P<gap>[^\d]{{0,18}}?)(?<!\d)(?P<x>\d{{1,2}}(?:\.\d{{1,2}})?)(?![\d])"
    rf"(?:\s*/\s*[45](?![\d.]))?{_SEP}(?<![\d])(?P<y>\d{{1,2}}(?:\.\d{{1,2}})?)(?![\d])",
    re.I,
)


def _clean(text: str) -> str:
    text = text.translate(_DIGITS)
    return _PAIRED.sub(lambda m: f"{m['a']} {m['x']} {m['b']} {m['y']}", text)


def is_calculator_question(text: str) -> bool:
    """Personal/specific amounts go to the calculator; general policy stays RAG.

    The hard rules below always win. Between them, the scikit-learn router
    (app/router) decides -- no LLM call. When it is unsure, or has not been
    trained, the old keyword match decides, so nothing breaks without it.
    """
    if _GENERAL_POLICY.search(text) or _UNRELATED_TOPICS.search(text):
        return False
    keyword = bool(_FEE_TERMS.search(text) or _SCHOLARSHIP_TERMS.search(text))
    if not settings.INTENT_ROUTER_ENABLED:
        return keyword
    from app.router.intent_router import route

    decision = route(text, high=settings.INTENT_ROUTER_HIGH, low=settings.INTENT_ROUTER_LOW)
    return keyword if decision is None else decision == "tool"


# What may sit between a label and its number: "SSC te 4.5", "HSC result: 5".
# Not a comma, another label or a verb: in "diploma korsi, 4.2 r 3.5" the 4.2
# is the SSC, not the Diploma result.
_LABEL_GAP = (
    r"(?:(?![,;।]|\b(?:kor|kori|korsi|korechi|korlam|porsi|porechi|pass|passed)\b|কর|পাস)"
    r"[^\d০-৯]){0,18}"
)


def _labelled_score(text: str, label: re.Pattern[str]) -> Score | None:
    score_text = (
        re.sub(r"\bonly\s+for\s+hsc\s+25\b", "", text, flags=re.I)
        if label is _HSC
        else text
    )
    match = re.search(
        rf"(?:{label.pattern}){_LABEL_GAP}{_NUMBER}(?![\d০-৯])", score_text, re.I
    )
    if match:
        number_match = re.search(_NUMBER, match.group())
    else:
        number_match = None
        for candidate in re.finditer(_NUMBER, score_text):
            prefix = score_text[
                max(0, candidate.start() - 16):candidate.start()
            ]
            if re.search(r"(?:out\s+of|/|scale\s*(?:of)?)\s*$", prefix, re.I):
                continue
            suffix = score_text[
                candidate.end():min(len(score_text), candidate.end() + 16)
            ]
            if re.match(rf"[\s,;:()\-]{{0,8}}(?:{label.pattern})", suffix, re.I):
                number_match = candidate
                break
    if number_match is None:
        return None
    try:
        value = Decimal(number_match.group(1))
    except InvalidOperation:
        return None
    scale = 4 if label is _DIPLOMA else 5
    return Score(value, scale)


def _explicit_track(text: str) -> bool | None:
    has_diploma = bool(_DIPLOMA.search(text))
    has_hsc = bool(_HSC.search(text))
    if has_diploma != has_hsc:
        return has_diploma
    if has_diploma and has_hsc:
        # A labeled result identifies the user's actual path; merely listing
        # "HSC or Diploma" as alternatives does not.
        if re.search(rf"(?:{_DIPLOMA.pattern})[^\d]{{0,12}}{_NUMBER}", text, re.I):
            return True
        if re.search(rf"(?:{_HSC.pattern})[^\d]{{0,12}}{_NUMBER}", text, re.I):
            return False
    return None


def _plain_number(text: str) -> Score | None:
    value_text = _clean(text).strip()
    match = re.fullmatch(r"(?:gpa|cgpa|result)?\s*[:=]?\s*(\d{1,2}(?:\.\d{1,2})?)\s*(?:/([45]))?", value_text, re.I)
    if not match:
        return None
    value = Decimal(match.group(1))
    scale = int(match.group(2)) if match.group(2) else (5 if value > 4 else None)
    return Score(value, scale)


# The one message that asks for every missing calculator input at once.
_BATCH_HEAD = {
    "Bangla": "মোট খরচ সম্পর্কে জানতে, অনুগ্রহ করে নিচের তথ্যগুলো প্রদান করুন:",
    "English": "To know the total cost, please share the following:",
}
_BATCH_FOOT = {
    "Bangla": "আমরা GPA-এর ভিত্তিতে স্কলারশিপ প্রদান করে থাকি।",
    "English": "We offer scholarships based on GPA.",
}
_BATCH_SLOTS = {"program", "ssc", "education_result", "secondary", "gender", "passing_year"}
_LABELS = rf"(?:{_SSC.pattern}|{_HSC.pattern}|{_DIPLOMA.pattern})"


_OUT_OF_RANGE = (
    "আপনার ফলটি ক্যালকুলেটরের GPA স্কেলের বাইরে। ফল ও স্কেল যাচাই করে জানান।",
    "That result is outside the scale shown by the calculator. Please check the value and its scale.",
)


_QUESTION = re.compile(
    r"\?|\b(?:koto|kobe|keno|kivabe|kibhabe|kothay|kon|ki|how|what|when|why|where|which)\b|"
    r"কত|কবে|কেন|কিভাবে|কীভাবে|কোথায়|কোন|কি\b|কী",
    re.I,
)


def _is_question(text: str) -> bool:
    """A side question asked mid-flow, not an answer to the batch."""
    return bool(_QUESTION.search(text))


def _is_batch_prompt(text: str) -> bool:
    """The batch question, or the out-of-range warning that can follow it:
    both are answered with one or more results in one message."""
    return (
        any(head in text for head in _BATCH_HEAD.values())
        or text in _OUT_OF_RANGE
        or any(text.endswith(ask) for ask in PHONE_ASK.values())
    )


def _out_of_range(score: "Score | None") -> bool:
    return score is not None and (score.value < 0 or score.value > (score.scale or 5))


def _gpa_candidates(text: str) -> list[Decimal]:
    """Unlabeled results in a reply to the batch prompt, in the order typed.

    Labeled results, "/5" scales, phone numbers, years and "2 year" durations
    are removed first, so "4.5/5 5, 2024, 01711111111" yields [4.5, 5].
    """
    text = re.sub(rf"{_LABELS}{_LABEL_GAP}{_NUMBER}(?!\d)", " ", text, flags=re.I)
    text = re.sub(rf"{_NUMBER}[\s,;:()\-]{{0,8}}{_LABELS}", " ", text, flags=re.I)
    text = re.sub(r"(?:/|out\s+of)\s*[45](?:\.0+)?(?![\d.])", " ", text, flags=re.I)
    text = _PHONE_NUMBER.sub(" ", text)
    text = re.sub(r"\b[12]\s*(?:years?|yrs?)\b", " ", text, flags=re.I)
    # "2 ta question", "3 jon", "২টা": a count, not a result
    text = re.sub(
        r"\d+\s*(?:ta|ti|jon|bar|din|mash|bochor|bosor|bochhor|saal|years?|yrs?|semesters?|sem|credits?|"
        r"installments?|kisti|months?|টা|টি|জন|বার|দিন|মাস|বছর|সেমিস্টার|ক্রেডিট|কিস্তি)\b",
        " ", text, flags=re.I,
    )
    text = re.sub(r"\d\s*সাল(?=\s*আগে)", " ", text)
    return [Decimal(m) for m in re.findall(r"(?<![\w.])(\d(?:\.\d{1,2})?)(?![\w.])", text)]


def _is_gender(text: str) -> str | None:
    if _MALE.search(text) and not _FEMALE.search(text):
        return "male"
    if _FEMALE.search(text) and not _MALE.search(text):
        return "female"
    return None


def _track_batch(text: str) -> str | None:
    if _WEEKEND.search(text):
        return "weekend"
    if _WEEKDAY.search(text):
        return "weekday"
    return None


def _is_passing_year_prompt(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "passing year",
            "pass year",
            "what year did you pass",
            "পাসের সাল",
            "পাশের সাল",
            "পাসিং ইয়ার",
            "পাসিং ইয়ার",
            "কত সালে পাস",
            "পাস করার বছর",
        )
    )


def _is_phone_prompt(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in ("phone number", "mobile number", "phone", "mobile", "ফোন", "মোবাইল")
    )


def _latest_result_year(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= _HSC_RESULT_MONTH else today.year - 1


def _relative_year(text: str, *, prompted: bool) -> int | None:
    """The HSC year meant by "this year" / "গতবার", if the message dates the HSC."""
    if _FAILED.search(text) or (
        _OTHER_EXAM.search(text) and not (_SECONDARY_NAMED.search(text) or _gpa_candidates(text))
    ):
        return None
    matches = [m for m in _RELATIVE_YEAR.finditer(text) if not _NOT_PASSING.match(text, m.end())]
    if not matches or not (
        _PASSED.search(text) and (prompted or _SECONDARY_NAMED.search(text))
        # Answering our question: along with other answers, or on its own.
        or prompted and (
            _is_gender(text) or _gpa_candidates(text)
            or not _YEAR_FILLER.sub("", _RELATIVE_YEAR.sub("", text))
        )
    ):
        return None
    match = matches[-1]
    if match["n"]:
        back = int(match["n"])
    elif match["word"]:
        back = 3 if match["word"].lower() in ("তিন", "tin") else 2
    else:
        back = 2 if match["two"] else 1 if match["one"] else 0
    return _latest_result_year() - back


def _passing_year(text: str, *, prompted: bool = False) -> int | None:
    cleaned = _clean(text)
    matches = list(_PASSING_YEAR.finditer(cleaned))
    if not matches:
        return _relative_year(cleaned, prompted=prompted)
    # A typed year always wins over "this year" in the same message.
    if not prompted and not re.search(
        r"\b(?:pass(?:ed|ing)?\s+year|passed\s+in)\b|পাসের সাল|পাশের সাল|পাসিং ইয়ার|পাসিং ইয়ার",
        cleaned,
        re.I,
    ):
        return None
    return int(matches[-1].group())


def _phone_number(text: str) -> str | None:
    cleaned = _clean(text)
    for match in _PHONE_NUMBER.finditer(cleaned):
        digits = re.sub(r"\D", "", match.group())
        if digits.startswith("880"):
            digits = "0" + digits[3:]
        if re.fullmatch(r"01[3-9]\d{8}", digits):
            return digits
    return None


def redact_phone_numbers(text: str) -> str:
    """Keep phone numbers out of trace logs."""
    return _PHONE_NUMBER.sub("[PHONE REDACTED]", _clean(text))


def _is_program_prompt(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "which diu program",
            "which program option",
            "কোন diu প্রোগ্রামের",
            "কোন প্রোগ্রামের",
            "কোন অপশনটি",
            "পছন্দের বিষয়",
            "preferred honours subject",
        )
    )


def _looks_like_course_name(text: str) -> bool:
    """A bare reply to "which program?" that names no known course.

    No digits: "S.S.C 4.78 H.S.C 3.42" is a results reply, not a course name.
    """
    return bool(re.fullmatch(r"[a-z][a-z& .'-]{1,44}", text.strip(), re.I))


def _is_cost_choice_prompt(text: str) -> bool:
    """The old "which cost?" question; saved chats may still end on it."""
    return "অ্যাডমিশন ফি, সেমিস্টার ফি" in text or "admission fee, semester fee" in text


def _last_assistant_prompt(history: Sequence[tuple[str, str]]) -> str:
    return next(
        (text for role, text in reversed(history) if role == "assistant"),
        "",
    )


_DURATION_PROMPT = ("কোন অপশনটি", "which program option")


def _resolve_duration(text: str, before: Sequence[tuple[str, str]]) -> str:
    """'1 year' answering "MBA 1 year or MBA 2 years?" becomes "MBA 1 year"."""
    last = _last_assistant_prompt(before).lower()
    duration = re.search(r"\b([12])\s*(?:years?|yrs?)\b", _clean(text), re.I)
    if not duration or not any(p in last for p in _DURATION_PROMPT) or find_program([text]).program:
        return text
    earlier = [t for role, t in before if role == "user"]
    chosen = [c for c in ambiguous_duration(earlier) if c.split()[-2] == duration.group(1)]
    return chosen[0] if len(chosen) == 1 else text


def _with_durations_resolved(history: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    resolved: list[tuple[str, str]] = []
    for role, text in history:
        resolved.append((role, _resolve_duration(text, resolved) if role == "user" else text))
    return resolved


def collect_facts(
    question: str, history: Sequence[tuple[str, str]]
) -> ApplicantFacts:
    """Extract calculator inputs only from user turns, never assistant text."""
    history = _with_durations_resolved(history)
    question = _resolve_duration(question, history)
    history_users = [text for role, text in history if role == "user"]
    user_turns = history_users + [question]
    current_program = find_program([question])
    program_texts = (
        [question]
        if current_program.program is not None or current_program.unknown_name
        else user_turns
    )
    program_match = find_program(program_texts)
    if (
        program_match.program is None
        and program_match.unknown_name is None
        and _is_program_prompt(_last_assistant_prompt(history))
        and _looks_like_course_name(question)
        and _is_gender(question) is None
        and _explicit_track(question) is None
    ):
        program_match = ProgramMatch(None, unknown_name=question.strip())
    ambiguous = ambiguous_duration(program_texts)
    program = program_match.program
    diploma: bool | None = None
    diploma_batch: str | None = None
    ssc: Score | None = None
    secondary: Score | None = None
    pending_secondary: Score | None = None
    gender: str | None = None
    passing_year: int | None = None
    phone_number: str | None = None
    assistant_prompt = ""

    for role, text in [*history, ("user", question)]:
        if role == "assistant":
            assistant_prompt = text
            continue
        cleaned = _clean(text)
        if _is_question(text) and _is_batch_prompt(assistant_prompt):
            # A side question mid-flow ("2025 er admission kobe?") answers nothing.
            assistant_prompt = ""
        year = _passing_year(
            cleaned,
            prompted=_is_passing_year_prompt(assistant_prompt),
        )
        if year is not None:
            passing_year = year
        phone = _phone_number(cleaned)
        if phone is not None:
            phone_number = phone
        track = _explicit_track(cleaned)
        if track is not None:
            diploma = track
            if pending_secondary is not None and secondary is None:
                secondary = Score(pending_secondary.value, 4 if diploma else 5)
                pending_secondary = None
        batch = _track_batch(cleaned)
        if batch is not None:
            diploma_batch = batch
        gender_value = _is_gender(cleaned)
        if gender_value is not None:
            gender = gender_value

        labeled_ssc = _labelled_score(cleaned, _SSC)
        if labeled_ssc is not None:
            ssc = labeled_ssc
        labeled_hsc = _labelled_score(cleaned, _DIPLOMA if diploma else _HSC)
        if labeled_hsc is not None:
            secondary = labeled_hsc
            if diploma is None:
                diploma = bool(_DIPLOMA.search(cleaned))

        if _is_batch_prompt(assistant_prompt):
            # The batch asked for SSC and HSC, in that order, so unlabeled
            # results fill SSC then HSC (Diploma only when the user said so).
            values = _gpa_candidates(cleaned)
            if len(values) >= 2:
                # Both results: they replace whatever was there.
                if diploma is None:
                    diploma = False
                ssc = Score(values[0], 5)
                secondary = Score(values[1], 4 if diploma else 5)
            elif values:
                if ssc is None or _out_of_range(ssc):
                    ssc = Score(values[0], 5)
                elif secondary is None or _out_of_range(secondary):
                    if diploma is None:
                        diploma = False
                    secondary = Score(values[0], 4 if diploma else 5)
            assistant_prompt = ""
            continue

        number = _plain_number(cleaned)
        if number is not None:
            if ssc is None:
                ssc = Score(number.value, 5)
            elif secondary is None:
                secondary = (
                    Score(number.value, 4 if diploma else 5)
                    if diploma is not None
                    else None
                )
                if diploma is None:
                    pending_secondary = number
        assistant_prompt = ""

    if program is not None and diploma is True:
        selected_id = course_id(program, diploma=True, batch=diploma_batch)
        if selected_id is None and program.diploma_weekend_id is None:
            unsupported_path = True
        else:
            unsupported_path = False
    else:
        unsupported_path = False

    return ApplicantFacts(
        program_match=program_match,
        program=program,
        diploma=diploma,
        diploma_batch=diploma_batch,
        ssc=ssc,
        secondary=secondary,
        gender=gender,
        passing_year=passing_year,
        phone_number=phone_number,
        pending_secondary=pending_secondary,
        duration_choices=ambiguous,
        unsupported_path=unsupported_path,
    )


def named_programs(question: str, history: Sequence[tuple[str, str]]) -> tuple[Program, ...]:
    """The 2-3 programs of the latest user turn naming any; () otherwise."""
    for text in [question, *(t for role, t in reversed(history) if role == "user")]:
        named = find_programs(text)
        if named:
            return named if 1 < len(named) <= MAX_PROGRAMS else ()
    return ()


def per_program_facts(
    facts: ApplicantFacts, question: str, history: Sequence[tuple[str, str]]
) -> list[ApplicantFacts]:
    """One copy of the applicant's facts per program named together; [facts] otherwise."""
    named = () if facts.program_match.unknown_name else named_programs(question, history)
    tied = facts.program_match.ambiguous
    # The same turns collect_facts resolved the tie from.
    users = [question] if find_program([question]).program else [
        *(t for role, t in history if role == "user"), question
    ]
    if (
        not named
        and facts.program is None
        and not facts.duration_choices
        and 1 < len(tied) <= MAX_PROGRAMS
        and set(tied) == set(programs_named(" \n".join(users)))
    ):
        # Equally long names ("CSE ... BBA") used to ask "কোন অপশনটি: ?" with no options.
        named = tied
    if not named:
        return [facts]
    return [
        replace(
            facts,
            program_match=ProgramMatch(program),
            program=program,
            unsupported_path=facts.diploma is True
            and course_id(program, diploma=True, batch=facts.diploma_batch) is None
            and program.diploma_weekend_id is None,
        )
        for program in named
    ]


def course_id_for(facts: ApplicantFacts) -> int | None:
    if facts.program is None:
        return None
    return course_id(
        facts.program,
        diploma=facts.diploma is True,
        batch=facts.diploma_batch,
    )


# Every result ends asking for the number; the reply to that is thanked, not
# recalculated. A number that is not a Bangladesh mobile gets PHONE_RETRY.
PHONE_ASK = {
    "Bangla": "📲 নতুন অফার সংক্রান্ত সর্বশেষ আপডেট, পরবর্তী যোগাযোগ এবং স্কলারশিপের বিষয়ে "
    "সবার আগে তথ্য পেতে, অনুগ্রহ করে আপনার মোবাইল নম্বরটি প্রদান করুন।",
    "English": "📲 To get the latest updates on new offers, next steps and scholarships "
    "before anyone else, please share your mobile number.",
}
THANKS = {
    "Bangla": "ধন্যবাদ নাম্বার দেওয়ার জন্য। আমরা আপনার সাথেই আছি। খুব শীঘ্রই আপনার সাথে আমরা যোগাযোগ করব।",
    "English": "Thank you for sharing your number. We are with you and will contact you very soon.",
}
PHONE_RETRY = {
    "Bangla": "আপনার বাংলাদেশি মোবাইল নম্বরটি দিন।",
    "English": "What is your Bangladesh mobile number?",
}


def _after_result(history: Sequence[tuple[str, str]]) -> bool:
    """The bot's last word was a result (or the phone retry that followed one)."""
    for role, text in reversed(history):
        if role != "assistant" or text in PHONE_RETRY.values():
            continue
        return any(text.endswith(ask) for ask in PHONE_ASK.values())
    return False


def phone_reply(question: str, history: Sequence[tuple[str, str]], language: str) -> str | None:
    """THANKS or PHONE_RETRY for a number sent after a result; None otherwise."""
    if not _after_result(history):
        return None
    if _phone_number(question) is not None:
        return THANKS[language]
    cleaned = _clean(question).strip()
    if (
        re.fullmatch(r"[+\d\s().-]{1,24}", cleaned)
        and not re.search(r"\d\.\d", cleaned)  # "5.00 4.83 2023" is results
        and len(re.sub(r"\D", "", cleaned)) >= 7
    ):
        return PHONE_RETRY[language]
    return None


# A bare "taka" is not a calculator request when the talk is about these.
_SIDE_TOPICS = re.compile(
    r"\b(?:hostel|transport|bus|library|cafeteria|canteen)\b|হোস্টেল|পরিবহন|বাস|লাইব্রেরি|ক্যান্টিন",
    re.I,
)
_EXPLICIT_CALC = re.compile(
    r"\b(?:tuition|total\s+(?:fee|cost)|admission\s+fee)\b|টিউশন|ভর্তি\s*ফি", re.I
)


def _side_topic_active(question: str, history: Sequence[tuple[str, str]]) -> bool:
    """Fee words in a follow-up about hostel/transport are about that topic."""
    if _SCHOLARSHIP_TERMS.search(question) or _EXPLICIT_CALC.search(question):
        return False
    if find_program([question]).program:
        return False
    recent = [text for role, text in history if role == "user"][-3:]
    return any(_SIDE_TOPICS.search(text) for text in recent)


def requested_calculation(question: str, history: Sequence[tuple[str, str]]) -> bool:
    """Match fresh fee requests or answers to one of this flow's follow-ups."""
    if postgraduate_requested(question, history):
        return False
    if is_calculator_question(question):
        return not _side_topic_active(question, history)
    if _UNRELATED_TOPICS.search(question):
        return False
    if _is_cost_choice_prompt(_last_assistant_prompt(history)):
        # "shob kichui", "scholarship", "total": every option is calculator output.
        return True
    if not any(role == "assistant" and _is_our_followup(text) for role, text in history):
        return False
    last_prompt = _last_assistant_prompt(history)
    if _is_batch_prompt(last_prompt):
        cleaned = _clean(question)
        if _is_question(question):
            return any(_labelled_score(cleaned, label) for label in (_SSC, _HSC, _DIPLOMA)) or bool(
                _is_gender(question) and _gpa_candidates(cleaned)
            )
        short_answer = len(question.split()) <= 3 and "?" not in question
        return bool(
            _gpa_candidates(cleaned)
            or any(_labelled_score(cleaned, label) for label in (_SSC, _HSC, _DIPLOMA))
            or _is_gender(question)
            or _explicit_track(question) is not None
            or _passing_year(cleaned, prompted=_is_passing_year_prompt(last_prompt))
            or (short_answer and _is_program_prompt(last_prompt))
        )
    if _is_passing_year_prompt(last_prompt):
        return _passing_year(question, prompted=True) is not None or bool(
            re.fullmatch(r"\d{1,4}", _clean(question).strip())
        )
    if _is_phone_prompt(last_prompt) and not _after_result(history):
        return _phone_number(question) is not None or bool(
            re.fullmatch(r"[+\d\s().-]{1,24}", _clean(question).strip())
        )
    if _is_program_prompt(last_prompt) and (
        _looks_like_course_name(question) or find_program([question]).program
    ):
        return True
    return bool(
        _plain_number(_clean(question))
        or _labelled_score(_clean(question), _SSC)
        or _labelled_score(_clean(question), _HSC)
        or _labelled_score(_clean(question), _DIPLOMA)
        or _is_gender(question)
        or _explicit_track(question) is not None
        or _track_batch(question) is not None
        or bool(re.search(r"\b(?:1|2)\s*(?:years?|yrs?)\b", question, re.I))
    )


def postgraduate_requested(question: str, history: Sequence[tuple[str, str]]) -> bool:
    """Whether the latest named programme is postgraduate, which bypasses GPA calc."""
    user_turns = [t for role, t in reversed(history) if role == "user"]
    if not _POSTGRAD.search(question) and not any(_POSTGRAD.search(t) for t in user_turns):
        return False
    for text in [question] + user_turns:
        program = find_program([text]).program
        # A fixed fee needs no GPA, so the calculator still answers it.
        if program and program.fixed_fee and not find_programs(text)[1:]:
            return False
        if _POSTGRAD.search(text):
            return True
        if program:
            return False
    return False


def _is_our_followup(text: str) -> bool:
    return any(
        phrase in text.lower()
        for phrase in (
            "কোন প্রোগ্রামের",
            "ssc gpa কত",
            "ssc result কত",
            "hsc নাকি diploma",
            "hsc gpa কত",
            "diploma cgpa কত",
            "৪-এর মধ্যে, নাকি ৫-এর মধ্যে",
            "male or female",
            "শুক্রবার-শনিবার",
            "which program",
            "what is your ssc",
            "hsc or diploma",
            "male or female",
            "male নাকি female",
            "কোন diu প্রোগ্রামের",
            "কোন অপশনটি",
            "which program option",
            "hsc ফল কত",
            "diploma ফল কত",
            "hsc-এর, নাকি diploma",
            "এই ফলটি hsc",
            "which diploma batch",
            "friday-saturday",
            "passing year",
            "what year did you pass",
            "পাসের সাল",
            "পাশের সাল",
            "কত সালে পাস",
            "phone number",
            "mobile number",
            "ফোন নম্বর",
            "মোবাইল নম্বর",
            "নিচের তথ্যগুলো",
            "please share the following",
        )
    )


def missing_input(facts: ApplicantFacts) -> str | None:
    if facts.program_match.unknown_name:
        return "unknown_program"
    if facts.duration_choices:
        return "program_duration"
    if facts.program is None:
        if facts.program_match.ambiguous:
            return "program_duration"
        return "program"
    if facts.unsupported_path:
        return "unsupported_path"
    if facts.program.fixed_fee:
        return None
    if facts.ssc is None:
        return "ssc"
    if facts.ssc.value < 0 or facts.ssc.value > (facts.ssc.scale or 5):
        return "invalid_score"
    if facts.diploma is None:
        if facts.secondary is not None or facts.pending_secondary is not None:
            return "education_path"
        return "education_result"
    if facts.secondary is None:
        if facts.pending_secondary is not None:
            return "education_path"
        return "secondary"
    if facts.secondary.value < 0 or facts.secondary.value > (facts.secondary.scale or 5):
        return "invalid_score"
    if facts.gender is None:
        return "gender"
    if (
        facts.program.diploma_weekend_id
        and facts.program.diploma_weekday_id
        and facts.diploma is True
        and not facts.diploma_batch
    ):
        return "diploma_batch"
    if facts.passing_year is None:
        return "passing_year"
    return None


def _batch_text(facts: ApplicantFacts, language: str) -> str:
    bangla = language != "English"
    need_ssc = facts.ssc is None
    need_secondary = facts.secondary is None and facts.pending_secondary is None
    if bangla:
        second = "ডিপ্লোমা (Diploma)" if facts.diploma else "এইচএসসি (HSC)"
        results = (
            f"এসএসসি (SSC) ও {second} পরীক্ষার ফলাফল" if need_ssc and need_secondary
            else "এসএসসি (SSC) পরীক্ষার ফলাফল" if need_ssc
            else f"{second} পরীক্ষার ফলাফল"
        )
        lines = [
            (need_ssc or need_secondary, results),
            (facts.passing_year is None, "পাস করার বছর"),
            (facts.program is None, "অনার্স (Honors)-এর জন্য পছন্দের বিষয়"),
            (facts.gender is None, "শিক্ষার্থী কি ছেলে নাকি মেয়ে?"),
        ]
    else:
        second = "Diploma" if facts.diploma else "HSC"
        results = (
            f"SSC and {second} results" if need_ssc and need_secondary
            else "SSC result" if need_ssc
            else f"{second} result"
        )
        lines = [
            (need_ssc or need_secondary, results),
            (facts.passing_year is None, "Passing year"),
            (facts.program is None, "Preferred Honours subject"),
            (facts.gender is None, "Is the student male or female?"),
        ]
    key = "Bangla" if bangla else "English"
    return (
        _BATCH_HEAD[key] + "\n"
        + "\n".join(f"🔰 {text}" for wanted, text in lines if wanted)
        + "\n\n" + _BATCH_FOOT[key]
    )


def followup_text(slot: str, language: str, facts: ApplicantFacts) -> str:
    if slot in _BATCH_SLOTS:
        return _batch_text(facts, language)
    if language == "English":
        if slot == "program_duration":
            return f"Which program option do you mean: {' or '.join(facts.duration_choices)}?"
        if slot == "education_path":
            return "Was that result for HSC or Diploma?"
        if slot == "diploma_batch":
            return "Which Diploma batch: Friday-Saturday or the other days?"
        if slot == "unsupported_path":
            return f"The calculator does not list a Diploma option for {facts.program.name}. Are you applying through HSC?"
    else:
        if slot == "program_duration":
            return f"কোন অপশনটি: {' নাকি '.join(facts.duration_choices)}?"
        if slot == "education_path":
            return "এই ফলটি HSC-এর, নাকি Diploma-এর?"
        if slot == "diploma_batch":
            return "Diploma-র কোন ব্যাচ: শুক্রবার-শনিবার, নাকি অন্যান্য দিন?"
        if slot == "unsupported_path":
            return f"{facts.program.name}-এর জন্য ক্যালকুলেটরে Diploma অপশন নেই। আপনি কি HSC দিয়ে আবেদন করবেন?"
    if slot == "unknown_program":
        if language == "English":
            return "DIU does not offer that program. Please contact the admission office."
        return "এই কোর্সটি DIU-তে অফার করা হয় না। দয়া করে অ্যাডমিশন অফিসে যোগাযোগ করুন।"
    if slot == "invalid_score":
        return _OUT_OF_RANGE[1] if language == "English" else _OUT_OF_RANGE[0]
    return ""
