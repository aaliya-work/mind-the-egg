"""Phase 4: words -> numbers, and typed command -> simple instruction.

1. ADVERBS: each word changes some of the robot's settings (force, speed, ...).
   Stiffness is not chosen by hand: K = force / PRESS_DEPTH (from Phase 3, push = K x gap).
2. parse_command(): turns "gently put the egg in the bowl" into
      {"action": "place", "object": "egg", "target": "bowl", "relation": "in", "adverbs": ["gently"], "settings": {...}}
   Two ways to do it:
     backend="rules"   simple word matching, no internet, no cost (default)
     backend="ollama"  a free local LLM (install from ollama.com, then: ollama pull llama3.2)
"""
import json
import re
import urllib.request

import numpy as np

PRESS_DEPTH = 0.02   # m, how far past the touch point the target goes (Phase 3)

# Normal settings, used when no adverb is given.
DEFAULT = {
    "force": 6.0,             # N, how hard to push/place once touching
    "approach_speed": 0.01,   # m/s, speed for the last 2 cm before touching
    "move_speed": 0.20,       # m/s, speed when moving through free space
    "touch_force": 0.5,       # N, force that counts as "I touched something"
    "grip": 5.0,              # N per finger when holding something
}

# What each word changes. Words not listed are ignored.
ADVERBS = {
    # how hard
    "gently":    {"force": 2.0, "approach_speed": 0.005, "grip": 2.0},
    "carefully": {"force": 2.0, "approach_speed": 0.005, "move_speed": 0.10, "grip": 2.0},
    "softly":    {"force": 2.0, "approach_speed": 0.005, "grip": 2.0},
    "lightly":   {"force": 2.0, "grip": 2.0},
    "firmly":    {"force": 20.0, "grip": 15.0},
    "hard":      {"force": 20.0, "approach_speed": 0.02, "grip": 15.0},
    "roughly":   {"force": 20.0, "approach_speed": 0.08, "move_speed": 0.40, "grip": 15.0},   # careless fast hit
    # how fast
    "slowly":    {"move_speed": 0.08, "approach_speed": 0.005},
    "quickly":   {"move_speed": 0.40, "approach_speed": 0.03},
}


# Safety: near fragile things the robot never approaches faster than this, whatever the adverb says.
FRAGILE = {"egg": {"approach_speed": 0.005, "move_speed": 0.15}}


def settings_for(adverbs, obj=None, safety=True):
    """Start from DEFAULT, apply each adverb in order, apply fragile-object limits, then work out stiffness."""
    s = dict(DEFAULT)
    for word in adverbs:
        s.update(ADVERBS.get(word, {}))
    s["note"] = ""
    if safety and obj in FRAGILE:
        slowed = [k for k, v in FRAGILE[obj].items() if s[k] > v]
        for k in slowed:
            s[k] = FRAGILE[obj][k]
        if slowed:
            s["note"] = f"slowing down: {obj} is fragile"
    s["stiffness"] = s["force"] / PRESS_DEPTH          # N/m, so the steady push equals "force"
    return s


# ---------------------------------------------------------------- rule-based parser
ACTIONS = {
    "push":  ["push", "slide", "shove", "nudge", "bump"],
    "place": ["put", "place", "drop", "set", "move", "stack", "transfer"],
    "pick":  ["pick", "grab", "lift", "take", "get", "fetch"],
    "press": ["press", "squeeze", "poke", "tap"],
    "wipe":  ["wipe", "clean", "rub", "scrub"],
}
RELATIONS = {"in": ["in", "into", "inside"], "on": ["on", "onto", "on top of"],
             "next to": ["next to", "near", "beside", "towards", "toward", "by", "against"]}


# Other words people use for the same thing. Applied before parsing.
SYNONYMS = {
    r"\b(tray|dish|container|cup|pot)\b": "bowl",
    r"\b(cube|brick)\b": "block",
    r"\b(very )?(fastly|fast|rapidly|hurriedly|speedily)\b": "quickly",
    r"\b(delicately|tenderly)\b": "gently",
    r"\b(strongly|forcefully)\b": "firmly",
    r"\bvery\b ": "",
    r"\bteh\b": "the",
}


def normalize(text):
    t = text.lower().strip()
    for pattern, word in SYNONYMS.items():
        t = re.sub(pattern, word, t)
    return t


def split_steps(text):
    """'put the sponge in the bowl and then the egg in the bowl' -> two commands.
    A step without its own verb borrows the verb of the step before it."""
    parts = [p.strip(" ,.!?") for p in re.split(r",?\s*\b(?:and then|then|after that|and also)\b\s*|;", text) if p.strip(" ,.!?")]
    out, last_verb = [], None
    for p in parts:
        verb = next((v for verbs in ACTIONS.values() for v in verbs if re.search(rf"\b{v}\b", p.lower())), None)
        if verb is None and last_verb:
            p = f"{last_verb} {p}"
        out.append(p)
        last_verb = verb or last_verb
    return out


def find_objects(text, graph):
    """Objects mentioned in the text, in the order they appear. Matches 'egg', 'red block', 'block_red'..."""
    found = []
    for o in graph["objects"]:
        name = o["name"]
        words = name.split("_")
        patterns = [name.replace("_", " "), name]
        if len(words) == 2:                                   # block_red -> "red block"
            patterns.append(f"{words[1]} {words[0]}")
        patterns.append(f"{o['color']} {words[0]}")           # "orange box", "white egg"
        for p in patterns:
            m = re.search(rf"\b{re.escape(p)}\b", text)
            if m:
                found.append((m.start(), name))
                break
    if "table" in text:
        found.append((text.index("table"), "table"))
    return [n for _, n in sorted(found)]


def resolve_vague(t, graph, obj, target):
    """'any other block' / 'another block' / 'some block': pick the nearest one of that kind that isn't the object."""
    m = re.search(r"\b(?:any|another|some|a|one)(?: other)? (block|object|thing)\b", t)
    if target or not m or obj is None:
        return target
    kind = m.group(1)
    me = next((o for o in graph["objects"] if o["name"] == obj), None)
    cands = [o for o in graph["objects"] if o["name"] != obj and (kind != "block" or o["name"].startswith("block"))]
    if not me or not cands:
        return target
    return min(cands, key=lambda o: np.linalg.norm(np.subtract(o["center"][:2], me["center"][:2])))["name"]


def parse_rules(text, graph, previous_object=None):
    t = normalize(text)
    action = next((a for a, verbs in ACTIONS.items() if any(re.search(rf"\b{v}\b", t) for v in verbs)), None)
    adverbs = [w for w in re.findall(r"[a-z]+", t) if w in ADVERBS]
    # "wipe the table with the sponge": for wiping, the thing after "with" is what the robot holds.
    # (For other verbs, "with" just describes: "the box with the egg on it".)
    held, t_main = None, t
    m = re.search(r"\bwith\b(.*)", t)
    if m and action == "wipe":
        tool = find_objects(m.group(1), graph)
        held = tool[0] if tool else None
        t_main = t[:m.start()]
    elif m:
        t_main = t[:m.start()] + re.sub(r"\bwith\b.*?(?=\b(?:in|into|on|onto|next to)\b(?!.*\b(?:in|into|on|onto|next to)\b)|$)", "", t[m.start():])

    # Where do the "in / on / next to ..." phrases start?
    rel_words = sorted({w for words in RELATIONS.values() for w in words}, key=len, reverse=True)
    rel_pos = [mm.start() for w in rel_words for mm in re.finditer(rf"\b{re.escape(w)}\b", t_main)]
    first_rel = min(rel_pos) if rel_pos else len(t_main)

    # The object: the first thing named before any "in/on/next to" phrase; or "it" = the last step's object.
    before = find_objects(t_main[:first_rel], graph)
    pronoun = re.search(r"\b(it|that|them)\b", t_main[:first_rel])
    if held:
        obj = held
    elif before:
        obj = before[0]
    elif pronoun and previous_object:
        obj = previous_object
    else:
        objs = find_objects(t_main, graph)
        obj = objs[0] if objs else None

    # Every "in/on/next to <thing>" phrase. "the egg on the table into the bowl": the first phrase only
    # says where the egg is now, so we take the LAST phrase, and prefer one that isn't just "the table".
    phrases = []
    for rel, words in RELATIONS.items():
        for w in words:
            for mm in re.finditer(rf"\b{re.escape(w)}\b", t_main):
                after = [o for o in find_objects(t_main[mm.end():], graph) if o != obj]
                if after:
                    phrases.append((mm.start(), rel, after[0]))
                # "on top of any other block", "next to some block": pick the nearest one of that kind
                vague = re.match(r"\s+(?:top of\s+)?(?:any|another|some|a|one)(?: other)? (block|object|thing)\b",
                                 t_main[mm.end():])
                if vague:
                    phrases.append((mm.start(), rel, resolve_vague(t_main[mm.end():], graph, obj, None)))
    phrases = [p for p in phrases if p[2]]
    phrases.sort()
    relation, target = None, None
    if phrases:
        best = [p for p in phrases if p[2] != "table"] or phrases
        _, relation, target = best[-1]
    elif held:
        rest = [o for o in find_objects(t_main, graph) if o != obj]
        target = rest[0] if rest else None
    if action == "pick" and target is None:
        relation = None
    # words after "the" that match nothing we know, e.g. "the banana": report them instead of guessing
    known = {"table"} | {w for o in graph["objects"] for w in o["name"].split("_") + o["color"].split()}
    # "the big box": an unknown word followed by a known one is just a description, not a missing object
    unknown = [w1 for w1, w2 in re.findall(r"\bthe (\w+)(?: (\w+))?", t) if w1 not in known and w2 not in known]
    return {"action": action, "object": obj, "target": target, "relation": relation, "adverbs": adverbs,
            "unknown": unknown}


# ---------------------------------------------------------------- local LLM parser (optional)
LLM_PROMPT = """You turn a robot command into JSON. Reply with JSON only.
Objects on the table: {objects}
Allowed actions: place, pick, push, press, wipe
Allowed adverbs: {adverbs}
JSON keys: "action", "object" (one of the objects), "target" (an object, "table", or null),
"relation" ("in", "on", "next to", or null), "adverbs" (list, only allowed adverbs that appear in the command).
Command: "{command}"
"""


def parse_ollama(text, graph, model="llama3.2"):
    prompt = LLM_PROMPT.format(objects=", ".join(o["name"] for o in graph["objects"]),
                               adverbs=", ".join(ADVERBS), command=normalize(text))
    body = json.dumps({"model": model, "prompt": prompt, "format": "json", "stream": False,
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    reply = json.loads(urllib.request.urlopen(req, timeout=60).read())["response"]
    return json.loads(reply)


# ---------------------------------------------------------------- shared
def check(cmd, graph):
    """Catch mistakes before the robot moves: unknown objects or actions are reported, not guessed."""
    names = {o["name"] for o in graph["objects"]} | {"table"}
    problems = []
    if cmd.get("action") not in ACTIONS:
        problems.append(f"don't know the action '{cmd.get('action')}'")
    if cmd.get("object") not in names:
        problems.append(f"can't find object '{cmd.get('object')}' on the table")
    if cmd.get("target") not in names | {None}:
        problems.append(f"can't find target '{cmd.get('target')}'")
    for w in cmd.get("unknown", []):
        problems.append(f"don't see any '{w}'")
    if cmd.get("relation") == "in" and cmd.get("target") not in (None, "bowl"):
        problems.append(f"can't put things inside the {cmd.get('target')}, only inside the bowl")
    cmd["adverbs"] = [a for a in cmd.get("adverbs", []) if a in ADVERBS]
    return problems


def parse_command(text, graph, backend="rules", previous_object=None):
    """backend: "rules" (word matching), "ollama" (local LLM), or "auto" (rules first; LLM only if the rules
    can't make sense of it). The result says which one was used in cmd["parser"]."""
    if backend == "ollama":
        cmd, used = parse_ollama(text, graph), "ollama"
    else:
        cmd, used = parse_rules(text, graph, previous_object), "rules"
    cmd["problems"] = check(cmd, graph)
    if backend == "auto" and cmd["problems"]:
        try:
            llm = parse_ollama(text, graph)
            llm["problems"] = check(llm, graph)
            if len(llm["problems"]) < len(cmd["problems"]):
                cmd, used = llm, "ollama (rules couldn't parse it)"
        except Exception as e:                       # ollama not running: keep the rules result
            used = f"rules (ollama unavailable: {type(e).__name__})"
    cmd["parser"] = used
    cmd["settings"] = settings_for(cmd.get("adverbs", []), cmd.get("object"))
    return cmd
