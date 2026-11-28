"""T61 survey definition for Choson's hosted survey page (replaces the Sawtooth Discover build). Reads tasks.csv,
writes survey.json (no completion code: that is set on the server at install).

    python survey.py
    # on the server:  python -m conjoint.api.survey install survey.json --code <Prolific completion code>
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRINKS = ["Coca-Cola", "Diet Coke", "Coke Zero Sugar", "Pepsi", "Pepsi Zero Sugar", "Sprite", "Dr Pepper",
          "Store-brand cola"]
PROMPT = ("You're at a convenience store buying one cold 20-oz bottle for yourself. These are the drinks in the "
          "cooler today, at these prices. Which would you buy?")
NONE = "I wouldn't buy any of these"
ATT_AFTER = 6


def main():
    rows = list(csv.DictReader(open(HERE / "tasks.csv")))
    pos = sorted({int(r["position"]) for r in rows})
    pages = [dict(id="intro", type="info", title="A short study about soft drinks", text=[
        "This study takes about 5 minutes. You'll see 12 drink coolers and choose the drink you would buy from each, "
        "then answer 5 short questions.",
        "Who we are: the study is run by Quantecarlo, which makes software for survey research. It is market "
        "research about soft drinks; there are no right or wrong answers.",
        "Your data: we receive your Prolific ID, your answers and the time spent on each page. We never ask for your "
        "name or contact details. Answers are used only for this study and may be published as totals across "
        "everyone who took part. We keep your Prolific ID only until payments are complete.",
        "Taking part is voluntary. You can stop at any time by returning the study on Prolific.",
        "By clicking Next, you agree to take part."])]
    for k in pos:
        task = [r for r in rows if int(r["position"]) == k]
        name = task[0]["task"]
        shown = {r["drink"] for r in task}
        gone = [d for d in DRINKS if d not in shown]
        p = dict(id=f"t{k}", type="choice", task=k, design=name, prompt=PROMPT, shuffle=True, none=NONE,
                 options=[dict(label=r["drink"], price=float(r["price"])) for r in task])
        if gone:
            p["note"], p["gone"] = f"Today, {gone[0]} is sold out.", gone[0]
        pages.append(p)
        if k == ATT_AFTER:
            pages.append(dict(id="att", type="choice", check="Sprite", shuffle=True, none=NONE,
                              prompt="To show you're reading, please choose Sprite below, whatever its price.",
                              options=[dict(label=r["drink"], price=float(r["price"])) for r in task]))
    pages += [
        dict(id="freq", type="single", prompt="How often do you drink soda?",
             options=["Daily", "A few times a week", "About once a week", "Less than once a week", "Never"]),
        dict(id="kind", type="single", prompt="When you drink soda, which kind do you usually choose?",
             options=["Regular (with sugar)", "Diet or zero sugar", "Both about equally", "I don't drink soda"]),
        dict(id="usual", type="single", prompt="Which of these do you buy most often?", options=DRINKS + ["None of these"]),
        dict(id="where", type="single", prompt="Where do you most often buy a single cold bottle of soda?",
             options=["Convenience store or gas station", "Grocery store or supermarket", "Vending machine",
                      "Restaurant or fast food", "Somewhere else", "I don't buy single bottles"]),
        dict(id="confusing", type="text", optional=True, prompt="Was anything in this survey confusing or unclear? (optional)"),
    ]
    S = dict(id="t61", title="A short study about soft drinks", status="open", attribute="drink", pages=pages)
    (HERE / "survey.json").write_text(json.dumps(S, indent=1))
    print(f"{len(pages)} pages, {len(pos)} tasks")


if __name__ == "__main__":
    main()
