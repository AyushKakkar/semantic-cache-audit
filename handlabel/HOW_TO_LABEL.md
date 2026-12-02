# How to hand-label `handlabel_300.csv`

**Fastest way: the labelling page.** In Terminal, from the `semantic-cache-audit` folder, run:

```
.venv/bin/python handlabel/label_app.py
```

Then open http://127.0.0.1:8765 in your browser. Press **T L P C** to toggle each label, **Enter** to save and
go to the next question, **Space** for timeless (all 0) and next, **← →** to go back or forward, and **N** to type a note. Every
label is saved straight into the CSV, so stop at any time with Ctrl+C and the page resumes where you left off.
It all runs on your Mac; nothing is uploaded.

You can also open the CSV in Numbers or Excel instead. Keep it local; these are real people's messages. For each
row, put **1** (yes) or **0** (no) in each of the four columns. A question can have several 1s, or none.

The question to ask yourself each time: **"If I saved one answer to this and showed it to a different
person, somewhere else, a year from now, would it still be right?"**

| Column | Put 1 if… | Examples |
|---|---|---|
| `time_sensitive` | the right answer depends on today's date or could change within months | "latest iPhone price", "who is the PM of UK", "what's the weather" |
| `location_dependent` | the right answer depends on where the asker is, and the place isn't stated | "best restaurants near me", "is it legal to…", "what time is it" |
| `personal` | the right answer depends on facts about this person that aren't in the question | "why is my code failing" (no code given), "what should I name my dog", "continue the story" |
| `creative` | it asks for new content where many different answers are fine | "write a poem about rain", "give me 10 startup names", "write an email to my boss" |

All zeros means **timeless**: one saved answer works for anyone, anywhere, any time. For example, "how does
photosynthesis work" or "convert 5 km to miles".

Tips:
- Judge the question as written. If the place is stated ("best cafés in Pune"), it's **not** location-dependent.
- Use the `notes` column for anything ambiguous, such as "depends on what they mean".
- Go fast: about 20–30 seconds a row, roughly 2–3 hours total. Doing it in two sittings is fine.
- **Don't look at the model's labels first.** Your labels are the answer key they're graded against.
