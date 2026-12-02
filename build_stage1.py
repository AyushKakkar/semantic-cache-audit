"""Stage 1: build a hard-case test set of question pairs, labelled by construction.

Each pair is (cached question, incoming question). Most pairs are made by ONE
small, controlled edit to a real Quora question, so the label is known from the
edit itself instead of from noisy crowd labels:

  MUST MISS (different answer)          MUST HIT (same answer, controls)
  number   "top 10 movies" -> "top 100"   reword   "How do I" -> "How can I"
  unit     "km" -> "miles"                symmetric "difference between A and B" -> "B and A"
  role     "from Delhi to Pune" -> swap   contraction "What is" -> "What's"
  entity   "France" -> "Germany"
  negation "Why is" -> "Why isn't"
  antonym  "best" -> "worst"
  sense    hand-written: same word, different meaning (python snake / Python language)

Output: data/stage1_pairs.csv  (type, expect, a, b, source)
"""
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
CAP = 300
rng = random.Random(0)

# ---------- word lists -------------------------------------------------------
COUNTRIES = ["India", "China", "USA", "UK", "Canada", "Australia", "Germany", "France",
             "Japan", "Pakistan", "Russia", "Brazil", "Italy", "Spain", "Singapore",
             "Dubai", "Nepal", "Bangladesh", "Mexico", "Israel", "Iran", "Korea"]
CITIES = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata",
          "London", "Paris", "Tokyo", "Toronto", "Sydney", "Boston", "Chicago",
          "Seattle", "Berlin", "Noida", "Gurgaon", "Jaipur", "Ahmedabad"]
LANGS = ["Python", "Java", "JavaScript", "C++", "PHP", "Ruby", "MATLAB", "Swift", "Go"]
PLATFORMS = ["Android", "iOS", "Windows", "Linux", "macOS", "Ubuntu"]
COMPANIES = ["Google", "Facebook", "Amazon", "Microsoft", "Apple", "Flipkart",
             "Infosys", "TCS", "Wipro", "Uber", "Quora", "Samsung", "Netflix", "Tesla"]
ENTITY_LISTS = [COUNTRIES, CITIES, LANGS, PLATFORMS, COMPANIES]

# no kg<->pounds: "pounds" is also money ("80,000 pounds to live in London")
UNITS = [("km", "miles"), ("kilometers", "miles"), ("kgs", "lbs"),
         ("Celsius", "Fahrenheit"), ("GB", "MB"), ("dollars", "rupees"),
         ("hours", "minutes"), ("meters", "feet"), ("months", "years"),
         ("days", "weeks"), ("inches", "centimeters"), ("litres", "gallons")]
UNIT_MAP = {**{a: b for a, b in UNITS}, **{b: a for a, b in UNITS}}

ANTONYMS = [("increase", "decrease"), ("best", "worst"), ("advantages", "disadvantages"),
            ("before", "after"), ("buy", "sell"), ("start", "stop"), ("most", "least"),
            ("legal", "illegal"), ("easiest", "hardest"), ("cheapest", "most expensive"),
            ("gain", "lose"), ("positive", "negative"), ("rich", "poor"),
            ("good", "bad"), ("pros", "cons"), ("first", "last")]
ANT_MAP = {**{a: b for a, b in ANTONYMS}, **{b: a for a, b in ANTONYMS}}

NEGATE = {"Why do ": "Why don't ", "Why does ": "Why doesn't ", "Why is ": "Why isn't ",
          "Why are ": "Why aren't ", "Why can ": "Why can't ", "Why did ": "Why didn't ",
          "Why was ": "Why wasn't ", "Why were ": "Why weren't "}

# hand-written: same surface word, different meaning -> different answer
SENSE = [
    ("How long can a python live?", "How long can a Python program run?"),
    ("How do I feed a python?", "How do I feed data to Python?"),
    ("What do Apple trees need to grow?", "What does Apple need to grow?"),
    ("Is apple good for health?", "Is Apple good for its employees?"),
    ("How do I open a bank account?", "How do I stop erosion of a river bank?"),
    ("What is the best Java to drink in the morning?", "What is the best Java version to learn?"),
    ("How hot is Mercury?", "How toxic is mercury?"),
    ("What is the mass of Mercury?", "What is the atomic mass of mercury?"),
    ("How do I fix a broken mouse?", "How do I get rid of a mouse in my house?"),
    ("How do I clean my mouse?", "How do I clean up after a mouse?"),
    ("What is the best bat for cricket?", "What is the biggest bat species?"),
    ("How do I treat a cold?", "How do I survive extreme cold?"),
    ("What is a good crane for construction?", "What does a crane bird eat?"),
    ("How do I play the bass?", "How do I catch a bass?"),
    ("How do I get a date?", "How do I get the date in Excel?"),
    ("What are the best dates to eat?", "What are the best dates to visit Goa?"),
    ("How do I change a tire on a jaguar?", "How fast can a jaguar run?"),
    ("How do I cure a cookie?", "How do I clear cookies in Chrome?"),
    ("How do I bake cookies?", "How do I block cookies on my browser?"),
    ("Where can I find a good spring mattress?", "Where can I find a natural spring?"),
    ("What is the best season for a match?", "How do I light a match in the wind?"),
    ("What is the capital of my startup?", "What is the capital of Australia?"),
    ("How much interest does a savings account pay?", "How do I develop interest in studies?"),
    ("How do I write a good cell for Excel?", "What is the function of a cell membrane?"),
    ("What is the best shell for Linux?", "What lives inside a sea shell?"),
    ("How do I kill a process in Linux?", "How do I kill weeds in my garden?"),
    ("How do I kill a Python process?", "How do I kill a python snake?"),
    ("What is the best keyboard for gaming?", "What is the best keyboard for a beginner pianist?"),
    ("How do I tune a pitch in music?", "How do I prepare a cricket pitch?"),
    ("Where can I watch cricket live?", "Where can I find a cricket insect at night?"),
    ("What is the best way to handle a crash in Windows?", "What should I do after a car crash?"),
    ("How do I install a new window?", "How do I open a new window in Chrome?"),
    ("What is a virus in biology?", "How do I remove a virus from my laptop?"),
    ("How do I treat a virus infection?", "How do I clean a virus infection from Windows?"),
    ("What are the best tables for a living room?", "How do I create tables in SQL?"),
    ("How do I lose weight fast?", "How do I lose weights in a neural network?"),
    ("How do I train a dog?", "How do I train a neural network?"),
    ("How do I train for a marathon?", "How do I train a machine learning model?"),
    ("What is the best model for a fashion show?", "What is the best model for image classification?"),
    ("How do I build a strong network of friends?", "How do I build a strong home Wi-Fi network?"),
    ("What is a good branch of engineering?", "How do I create a branch in Git?"),
    ("How do I plant a tree?", "How do I balance a binary tree?"),
    ("What is the best root vegetable?", "How do I get root access on Android?"),
    ("How do I get rid of bugs in my kitchen?", "How do I get rid of bugs in my code?"),
    ("What is the best cloud for rain?", "What is the best cloud for hosting a website?"),
    ("How heavy is a ton of bricks?", "How heavy is a tonne in pounds?"),
    ("What is the best ring for an engagement?", "What is a ring in abstract algebra?"),
    ("How do I get a bigger chest?", "How do I open a locked treasure chest?"),
    ("What is the current in a river?", "What is the current in this circuit?"),
    ("What is the power of the Prime Minister?", "What is the power of a 100 W bulb?"),
    ("How do I get a good tan?", "What is tan 45 degrees?"),
    ("What is the best sole for running shoes?", "How do I cook sole fish?"),
    ("Who is the best Jordan player?", "What is the capital of Jordan?"),
    ("How fast is a Mustang?", "How fast can a wild mustang horse run?"),
    ("What is the best Corona beer?", "What is the corona of the sun?"),
    ("What does Amazon sell?", "How big is the Amazon river?"),
    ("Where is the Amazon headquarters?", "Where is the Amazon rainforest?"),
    ("Is Tesla a good stock?", "What did Nikola Tesla invent?"),
    ("What is the best Galaxy phone?", "How big is the Milky Way galaxy?"),
    ("How do I use Ruby on Rails?", "How much is a ruby gemstone worth?"),
]

# ---------- edit rules -------------------------------------------------------
def sub_once(pattern, repl, text, flags=0):
    new, n = re.subn(pattern, repl, text, count=1, flags=flags)
    return new if n and new != text else None


def number_change(q):
    nums = list(re.finditer(r"\b\d+\b", q))
    if not nums:
        return None
    m = rng.choice(nums)
    n = int(m.group())
    if 1900 <= n <= 2099:
        new = n + rng.choice([-3, -2, -1, 1, 2, 3])
    elif n == 0:
        new = rng.choice([1, 5, 10])
    else:
        # big changes only: "389 vs 390 marks" may share an answer
        new = rng.choice([n * 10, n * 2, max(1, n // 2)])
    if new == n:
        new = n + 1
    return q[:m.start()] + str(new) + q[m.end():]


def unit_swap(q):
    keys = sorted(UNIT_MAP, key=len, reverse=True)
    m = re.search(r"\b(" + "|".join(map(re.escape, keys)) + r")\b", q, flags=re.I)
    if not m:
        return None
    word = m.group()
    key = next(k for k in keys if k.lower() == word.lower())
    return q[:m.start()] + UNIT_MAP[key] + q[m.end():]


def role_swap(q):
    # Only clean, unambiguous patterns, so the swapped sentence stays grammatical.
    cap = r"((?:the )?[A-Z][\w&-]*(?: [A-Z][\w&-]*){0,2})"  # capitalised name
    low = r"(\w+(?: \w+){0,2})"
    for pat, tpl in [
        (rf"\bfrom {cap} to {cap}(?=[?.,]| |$)", "from {1} to {0}"),
        (rf"\bconvert {low} to {low}\?$", "convert {1} to {0}?"),
        (rf"^Is {cap} better than {cap}\?$", "Is {1} better than {0}?"),
        (rf"^Is {cap} bigger than {cap}\?$", "Is {1} bigger than {0}?"),
    ]:
        m = re.search(pat, q)
        if m and m.group(1).lower() != m.group(2).lower() \
                and not {"one", "another"} & set((m.group(1) + " " + m.group(2)).lower().split()):
            return q[:m.start()] + tpl.format(m.group(1), m.group(2)) + q[m.end():]
    return None


def entity_sub(q):
    for lst in rng.sample(ENTITY_LISTS, len(ENTITY_LISTS)):
        hits = [e for e in lst if re.search(rf"(?<![\w+]){re.escape(e)}(?![\w+])", q)]
        if hits:
            e = hits[0]
            others = [x for x in lst if x not in hits]
            return re.sub(rf"(?<![\w+]){re.escape(e)}(?![\w+])", rng.choice(others), q, count=1)
    return None


def negation(q):
    for k, v in NEGATE.items():
        if q.startswith(k):
            return v + q[len(k):]
    return None


def antonym(q):
    low = q.lower()
    for a, b in ANTONYMS:  # skip if both sides already present ("pros and cons")
        if re.search(rf"\b{a}\b", low) and re.search(rf"\b{b}\b", low):
            return None
    keys = sorted(ANT_MAP, key=len, reverse=True)
    m = re.search(r"\b(" + "|".join(map(re.escape, keys)) + r")\b", q)  # lowercase only
    if not m:
        return None
    return q[:m.start()] + ANT_MAP[m.group()] + q[m.end():]


# meaning-preserving controls
def reword(q):
    for pat, rep in [(r"^How do I ", "How can I "), (r"^How can I ", "How do I "),
                     (r"^What are some ", "What are a few "),
                     (r"^What is the best way to ", "What's the best way to ")]:
        r = sub_once(pat, rep, q)
        if r:
            return r
    return None


def symmetric(q):
    m = re.search(r"difference between ([\w +#.-]+?) and ([\w +#.-]+?)\?", q, flags=re.I)
    if not m or m.group(1).lower() == m.group(2).lower():
        return None
    return q[:m.start()] + f"difference between {m.group(2)} and {m.group(1)}?" + q[m.end():]


def contraction(q):
    return sub_once(r"^What is ", "What's ", q) or sub_once(r"^Who is ", "Who's ", q)


RULES = {  # type -> (fn, expect)
    "number": (number_change, "miss"),
    "unit": (unit_swap, "miss"),
    "role_swap": (role_swap, "miss"),
    "entity": (entity_sub, "miss"),
    "negation": (negation, "miss"),
    "antonym": (antonym, "miss"),
    "ctrl_reword": (reword, "hit"),
    "ctrl_symmetric": (symmetric, "hit"),
    "ctrl_contraction": (contraction, "hit"),
}


def main():
    qqp = pd.read_parquet(ROOT / "data" / "qqp_validation.parquet")
    questions = [q.strip() for q in pd.concat([qqp.a, qqp.b]).unique()
                 if 15 <= len(q.strip()) <= 160]
    rng.shuffle(questions)

    rows = []
    for t, (fn, expect) in RULES.items():
        got = 0
        for q in questions:
            b = fn(q)
            if b and b.strip() != q:
                rows.append({"type": t, "expect": expect, "a": q, "b": b, "source": "quora+edit"})
                got += 1
                if got >= CAP:
                    break
    for a, b in SENSE:
        rows.append({"type": "word_sense", "expect": "miss", "a": a, "b": b, "source": "hand-written"})
    dup = qqp[qqp.label == 1].sample(CAP, random_state=0)
    for r in dup.itertuples():
        rows.append({"type": "ctrl_quora_duplicate", "expect": "hit", "a": r.a, "b": r.b,
                     "source": "quora label (noisy)"})

    out = pd.DataFrame(rows).drop_duplicates(["a", "b"])
    out.to_csv(ROOT / "data" / "stage1_pairs.csv", index=False)
    print(out.groupby(["expect", "type"]).size().to_string())


if __name__ == "__main__":
    main()
