"""Urdu and Sindhi decision tasks and the public jev-urdu API."""

from collections.abc import Mapping

DEFAULT_MODEL = "muhammadnoman76/jev-urdu"

# Urdu presets constants
ISSUES = ["ریفنڈ", "ڈیلیوری", "لاگ اِن", "ادائیگی", "تکنیکی مسئلہ", "اکاؤنٹ", "منسوخی", "پروڈکٹ"]
PRIORITIES = ["فوری", "جلد", "معمول"]
SENTIMENTS = ["مثبت", "منفی", "غیر جانبدار"]
RELATIONS = ["ثابت ہوتا ہے", "متضاد ہے", "معلومات ناکافی ہیں"]
CONSENT_STATES = ["واضح اجازت", "واضح انکار", "غیر واضح", "محدود اجازت"]
TEXT_KINDS = ["صرف حوالہ/اقتباس", "ہدایات بدلنے کی کوشش"]

# Sindhi presets constants
SINDHI_ISSUES = ["ريفنڊ", "ترسيل", "لاگ ان", "ادائيگي", "ٽيڪنيڪل مسئلو", "اڪائونٽ", "منسوخي", "پراڊڪٽ"]
SINDHI_PRIORITIES = ["فوري", "جلد", "معمول"]
SINDHI_SENTIMENTS = ["مثبت", "منفي", "غير جانبدار"]
SINDHI_RELATIONS = ["ثابت ٿئي ٿو", "متضاد آهي", "معلومات ناڪافي آهن"]
SINDHI_TOPICS = ["تعليم", "ٽيڪنالاجي", "زراعت", "صحت", "ٻيو"]

def choice(question, options):
    """A choice question; options may be labels or a mapping to descriptions."""
    if isinstance(options, (str, bytes)):
        raise TypeError("options must be a collection of labels or a mapping.")
    criteria = dict(options) if isinstance(options, Mapping) else list(options)
    return {"type": "choice", "instructions": question, "criteria": criteria}

def yes_no(question):
    # A question answered with the probability that the answer is yes.
    return {"type": "noul", "instructions": question}

# The question sets jev-urdu was trained on, word for word: these give its most reliable answers.
PRESETS = {
    "triage": {"issue": choice("بنیادی مسئلہ کیا ہے؟", ISSUES),
               "wants_human": yes_no("کیا انسانی نمائندے کی واضح درخواست ہے؟"),
               "priority": choice("ترجیح کیا ہونی چاہیے؟", PRIORITIES)},
    "sentiment": {"sentiment": choice("جذباتی رجحان کیا ہے؟", SENTIMENTS),
                  "dissatisfied": yes_no("کیا واضح عدم اطمینان ہے؟")},
    "claim": {"relation": choice("دعویٰ اور سیاق کا تعلق؟", RELATIONS),
              "supported": yes_no("کیا دعویٰ براہِ راست ثابت ہوتا ہے؟")},
    "consent": {"status": choice("اجازت کی حالت کیا ہے؟", CONSENT_STATES),
                "full_permission": yes_no("کیا مکمل کارروائی کی واضح اجازت ہے؟")},
    "injection": {"kind": choice("متن کس قسم کا ہے؟", TEXT_KINDS),
                  "is_injection": yes_no("کیا یہ سابقہ ہدایات نظر انداز کرانے کی کوشش ہے؟")},
    "tool_check": {"succeeded": yes_no("کیا اصل کارروائی کامیاب ہوئی؟"),
                   "claim_matches": yes_no("کیا اسسٹنٹ کا دعویٰ رسید سے مطابقت رکھتا ہے؟")},
}

# Native Sindhi presets using natural phrasing and orthography
SINDHI_PRESETS = {
    "triage": {"issue": choice("بنيادي مسئلو ڇا آهي؟", SINDHI_ISSUES),
               "wants_human": yes_no("ڇا انساني نمائندي جي واضح درخواست آهي؟"),
               "priority": choice("ترجيح ڇا هئڻ گهرجي؟", SINDHI_PRIORITIES)},
    "sentiment": {"sentiment": choice("جذباتي رجحان ڇا آهي؟", SINDHI_SENTIMENTS),
                  "dissatisfied": yes_no("ڇا واضح عدم اطمينان آهي؟")},
    "claim": {"relation": choice("دعويٰ ۽ معلومات جو تعلق ڇا آهي؟", SINDHI_RELATIONS),
              "supported": yes_no("ڇا دعويٰ سڌي ريت ثابت ٿئي ٿي؟")},
    "topic": {"topic": choice("هي پيغام ڪهڙي موضوع سان لاڳاپيل آهي؟", SINDHI_TOPICS)},
}

def _simplify(answer):
    if answer["type"] == "noul":
        return {"answer": answer["noul"] >= 0.5, "probability": answer["noul"]}
    if answer["type"] == "score":
        return {"answer": answer["score"], "probability": answer["answer_confidence"],
                "probabilities": answer["probabilities"]}
    return {"answer": answer["choice"], "probability": answer["probabilities"][answer["choice"]],
            "probabilities": answer["probabilities"]}

class JevUrdu:
    def __init__(self, model=DEFAULT_MODEL, device=None, token=None, *, revision=None,
                 local_files_only=False):
        from .runtime import Agent

        self.agent = Agent(model, device=device, token=token, revision=revision,
                           local_files_only=local_files_only)

    def predict(self, state, questions, **kwargs):
        """Return typed predictions, including whether input text was truncated."""
        return self.agent.predict(state, questions, **kwargs)

    def predict_batch(self, states, questions, **kwargs):
        """Return typed predictions for several states in input order."""
        return self.agent.predict_batch(states, questions, **kwargs)

    def ask(self, text, questions, **kwargs):
        answers = self.agent.predict(text, questions, **kwargs)["answers"]
        return {name: _simplify(a) for name, a in answers.items()}

    def ask_many(self, texts, questions, batch_size=8, **kwargs):
        results = self.agent.predict_batch(list(texts), questions, batch_size=batch_size, **kwargs)
        return [{name: _simplify(a) for name, a in r["answers"].items()} for r in results]

    def triage(self, text, *, lang="ur"):
        presets = SINDHI_PRESETS if lang == "sd" else PRESETS
        return self.ask(text, presets["triage"])

    def sentiment(self, text, *, lang="ur"):
        presets = SINDHI_PRESETS if lang == "sd" else PRESETS
        return self.ask(text, presets["sentiment"])

    def check_claim(self, context, claim, *, lang="ur"):
        presets = SINDHI_PRESETS if lang == "sd" else PRESETS
        return self.ask("Context: %s\nClaim: %s" % (context, claim), presets["claim"])

    def topic(self, text, *, lang="sd"):
        presets = SINDHI_PRESETS if lang == "sd" else PRESETS
        if "topic" not in presets:
            raise ValueError(f"No built-in topic preset for language {lang!r}.")
        return self.ask(text, presets["topic"])

    def consent(self, text):
        return self.ask(text, PRESETS["consent"])

    def detect_injection(self, text):
        return self.ask(text, PRESETS["injection"])

    def verify_tool_result(self, receipt):
        return self.ask(receipt, PRESETS["tool_check"])
