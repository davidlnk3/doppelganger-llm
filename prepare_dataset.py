"""Build a multi-turn chat dataset from WhatsApp chat exports.

Usage:
    python prepare_dataset.py --me "Your Name As It Appears In The Export"

Reads every chats/*.zip (WhatsApp "Export chat" files, iPhone format) and writes
train.jsonl and eval.jsonl in the "messages" format (system / user / assistant).
Your messages become the "assistant" turns; everyone else is the "user".
"""
import argparse
import json
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

SEP = "\n<|msg|>\n"             # joins several consecutive messages into one turn
CONV_GAP = timedelta(hours=24)  # a silence this long starts a new conversation
MAX_CHARS = 6000                # max characters per example (~1,500-2,000 tokens)
MAX_TURN_CHARS = 3000           # longer "user" turns keep only their last messages (big group chats)
EVAL_FRAC = 0.05                # the most recent 5 % of each chat goes to eval
GROUP_NAMES = True              # in group chats, prefix other people's messages with "Name: "

# One line per message: "[d/m/yy, H:MM:SS] Name: text" (optionally with AM/PM).
# WhatsApp marks media and system lines with an invisible U+200E character.
LINE_RE = re.compile(
    r"^‎?\[(\d{1,2})/(\d{1,2})/(\d{2,4}), (\d{1,2}):(\d{2})(?::(\d{2}))?[\s ]?([AaPp]\.?\s?[Mm]\.?)?\] ([^:]+): ?(.*)$"
)

# Media markers -> placeholder the model can see. Spanish and English exports.
MEDIA = {
    "audio omitido": "[audio]", "audio omitted": "[audio]",
    "imagen omitida": "[photo]", "image omitted": "[photo]",
    "sticker omitido": "[sticker]", "sticker omitted": "[sticker]",
    "Video omitido": "[video]", "video omitted": "[video]",
    "GIF omitido": "[gif]", "GIF omitted": "[gif]",
    "se omitió la nota de video": "[video note]", "video note omitted": "[video note]",
    "Tarjeta de contacto omitida": "[contact]", "Contact card omitted": "[contact]",
}
MEDIA_RE = re.compile("‎(" + "|".join(map(re.escape, MEDIA)) + ")")
EDITED_RE = re.compile("‎<(Se editó este mensaje|This message was edited)\\.?>")
DOCUMENT_RE = re.compile("‎(documento omitido|document omitted)")
LOCATION_RE = re.compile("^‎(Ubicación|Location):")
CALL_RE = re.compile("^‎(Llamada|Videollamada|Error en la llamada|Missed voice call|Missed video call|Voice call|Video call)")


def parse(text, date_order):
    """[(datetime, sender, text)], joining multi-line messages."""
    msgs = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            if msgs:  # continuation of a multi-line message
                msgs[-1][2] += "\n" + line
            continue
        a, b, year, hour, minute, sec, ampm, who, body = m.groups()
        day, month = (a, b) if date_order == "dmy" else (b, a)
        year, hour = int(year), int(hour)
        if year < 100:
            year += 2000
        if ampm:
            pm = ampm.lower().startswith("p")
            hour = hour % 12 + (12 if pm else 0)
        ts = datetime(year, int(month), int(day), hour, int(minute), int(sec or 0))
        msgs.append([ts, who.strip(), body])
    return msgs


def clean(body):
    """Message text with media placeholders, or "" if it should be dropped."""
    body = EDITED_RE.sub("", body).replace("⁨", "").replace("⁩", "")
    if DOCUMENT_RE.search(body):
        return "[document]"
    if LOCATION_RE.match(body):
        return "[location]"
    if CALL_RE.match(body):
        return "[call]"
    body = MEDIA_RE.sub(lambda m: MEDIA[m.group(1)], body)
    body = re.sub("@‎", "@", body)  # "@everyone"-style mentions
    if "‎" in body:
        return ""  # deleted messages, system notices, polls...
    return body.strip()


def to_turns(conv):
    """Group consecutive messages from the same side into user/assistant turns."""
    turns = []
    for _, mine, text in conv:
        role = "assistant" if mine else "user"
        if turns and turns[-1][0] == role:
            turns[-1][1].append(text)
        else:
            turns.append((role, [text]))
    out = []
    for role, texts in turns:
        if role == "user":
            # keep the last messages (the ones right before your reply) that fit
            kept, size = [], 0
            for t in reversed(texts):
                if kept and size + len(t) > MAX_TURN_CHARS:
                    break
                kept.insert(0, t)
                size += len(t)
            texts = kept
        out.append({"role": role, "content": SEP.join(texts)})
    return out


def trim(turns):
    """Start with a user turn and end with an assistant turn."""
    while turns and turns[0]["role"] != "user":
        turns = turns[1:]
    while turns and turns[-1]["role"] != "assistant":
        turns = turns[:-1]
    return turns


def build_examples(msgs, me, system):
    msgs = [(ts, who, c) for ts, who, body in msgs if (c := clean(body))]
    is_group = len({who for _, who, _ in msgs if who != me}) > 1
    msgs = [(ts, who == me, f"{who}: {c}" if GROUP_NAMES and is_group and who != me else c) for ts, who, c in msgs]

    convs, cur = [], []
    for m in msgs:
        if cur and m[0] - cur[-1][0] >= CONV_GAP:
            convs.append(cur)
            cur = []
        cur.append(m)
    if cur:
        convs.append(cur)

    examples = []
    for conv in convs:
        turns = trim(to_turns(conv))
        # long conversations: consecutive chunks of at most MAX_CHARS characters
        chunks, cur, size = [], [], len(system)
        for t in turns:
            if cur and size + len(t["content"]) > MAX_CHARS:
                # if we cut right before one of your replies, the message it answers moves to the new chunk
                carry = [cur.pop()] if t["role"] == "assistant" and len(cur) > 1 else []
                chunks.append(cur)
                cur, size = carry, len(system) + sum(len(x["content"]) for x in carry)
            cur.append(t)
            size += len(t["content"])
        chunks.append(cur)
        for chunk in map(trim, chunks):
            if len(chunk) >= 2:
                examples.append({"messages": [{"role": "system", "content": system}] + chunk})
    return examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--me", required=True, help="your name exactly as it appears in the exports")
    ap.add_argument("--system", help="system prompt (default: 'You are <me>. ...'). Use the same one when training and chatting")
    ap.add_argument("--chats", default="chats", help="folder with the exported .zip files (default: chats)")
    ap.add_argument("--out", default=".", help="output folder (default: current folder)")
    ap.add_argument("--date-order", choices=["dmy", "mdy"], default="dmy",
                    help="date format of your export: dmy = 31/12/24 (most of the world), mdy = 12/31/24 (US)")
    args = ap.parse_args()
    system = args.system or f"You are {args.me}. You reply to WhatsApp messages the way {args.me} would."

    zips = sorted(Path(args.chats).glob("*.zip"))
    if not zips:
        raise SystemExit(f"No .zip files found in {args.chats}/")
    train, evals = [], []
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            text = z.read("_chat.txt").decode("utf-8")
        msgs = parse(text, args.date_order)
        if not any(who == args.me for _, who, _ in msgs):
            print(f"warning: '{args.me}' never writes in {zp.name}; check --me")
        ex = build_examples(msgs, args.me, system)  # already in chronological order
        n_eval = round(len(ex) * EVAL_FRAC)
        train += ex[:len(ex) - n_eval]
        evals += ex[len(ex) - n_eval:]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evals)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(zips)} chats -> {len(train)} train / {len(evals)} eval conversations")
    print(f"System prompt: {system}")


if __name__ == "__main__":
    main()
