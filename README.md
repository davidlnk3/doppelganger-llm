# Doppelganger LLM: fine-tune an LLM on your WhatsApp chats and talk to yourself

Turn your exported WhatsApp chats into a training dataset, fine-tune Llama 3.1 8B with QLoRA on a free Google Colab GPU, and chat with your clone locally in a messenger-style web page powered by [Ollama](https://ollama.com).

```
WhatsApp exports (.zip) ──► prepare_dataset.py ──► train.jsonl / eval.jsonl
        ──► train_colab.ipynb (Unsloth, QLoRA) ──► GGUF model
        ──► Ollama (Modelfile) ──► chat_web/ (local chat page)
```

> Not affiliated with WhatsApp or Meta. Everything runs on your machine, except the training step on Google Colab.

## ⚠️ Privacy first

Your chats contain **other people's messages**. Treat everything this project produces as private:

- Never commit `chats/`, the `.jsonl` files or the trained model. The `.gitignore` already excludes them.
- Don't publish the model: it can reproduce real messages, names and details from your chats.
- If you show results publicly (e.g. in a video), blur names and messages from other people.
- The files you upload to Colab stay on Google's servers until the session ends.

## Requirements

- Your WhatsApp chats exported from an **iPhone** (`Chat → Export chat → Without media`). Each export is a `.zip` with a `_chat.txt` inside. Android exports use a different format and would need changes to the parser.
- Python 3.8+ (no extra packages needed for the dataset script).
- A Google account for Colab (the free T4 GPU is enough for the 8B model).
- [Ollama](https://ollama.com) to run the model locally. At least 8 GB of RAM and about 10 GB of free disk space for the 8B model.

## 1. Export your chats

Put every exported `.zip` in a `chats/` folder next to these files. Don't unzip them.

## 2. Build the dataset

```bash
python3 prepare_dataset.py --me "Your Name"
```

`--me` must be your name **exactly** as it appears in the exports (the script warns you if it never finds it). If your export uses US dates (`12/31/24`), add `--date-order mdy`.

It writes `train.jsonl` and `eval.jsonl`, one conversation per line:

```json
{"messages": [
  {"role": "system", "content": "You are Your Name. You reply to WhatsApp messages the way Your Name would."},
  {"role": "user", "content": "I'm a Nigerian prince 👑\n<|msg|>\n[audio]"},
  {"role": "assistant", "content": "What a coincidence, I'm a king\n<|msg|>\nSend me 100 € and I'll make you a duke"}
]}
```

What it does:

| Step | Details |
|---|---|
| Parse | Reads each `_chat.txt` and joins multi-line messages. |
| Clean | Drops system notices, deleted messages and polls. Replaces media with placeholders (`[audio]`, `[photo]`, `[sticker]`, `[video]`, `[gif]`, `[video note]`, `[contact]`, `[document]`, `[location]`, `[call]`) so the model knows something was sent. Removes the "edited" marks. |
| Roles | Your messages are `assistant`, everyone else's are `user`. Consecutive messages from the same side are joined into one turn with `<\|msg\|>`, so the model learns to reply with several messages. In group chats, other people's messages are prefixed with their name. |
| Conversations | A silence of 24 h or more starts a new conversation. Each example starts with someone else's message and ends with your reply. Long conversations are split into chunks of at most 6,000 characters. |
| Split | The most recent 5 % of each chat goes to `eval.jsonl`, so you test on conversations the model has never seen. |

Media markers are matched for Spanish and English exports. If your phone uses another language, add its strings to `MEDIA` and the other patterns at the top of the script (look at your `_chat.txt` to see them).

## 3. Train on Google Colab

1. Open `train_colab.ipynb` in [Google Colab](https://colab.research.google.com) (`File → Upload notebook`).
2. `Runtime → Change runtime type → T4 GPU`.
3. In the **Settings** cell, set `SYSTEM` to the exact system prompt printed by `prepare_dataset.py`.
4. Run the cells in order and upload `train.jsonl` and `eval.jsonl` when asked.
5. At the end, the last cell exports a `Q4_K_M` GGUF (about 5 GB). Download it.

**Tips**

- **`LORA_ALPHA` is not the learning rate.** Putting `2e-4` there makes the adapter do almost nothing and the loss stays flat around 5.5. Keep alpha equal to `r` (16).
- The notebook only computes the loss on your replies (`train_on_responses_only`), and stops early when the eval loss stops improving, keeping the best checkpoint.
- Use the 8B model. A 3B model learns your style but often replies with things that don't make sense.
- A final loss around 2 is normal for chat data: casual messages are hard to predict. Watch the eval loss. If training loss keeps dropping while eval loss rises, the model is memorizing.

## 4. Run it locally with Ollama

```bash
mkdir -p models
mv ~/Downloads/your-model.Q4_K_M.gguf models/
```

Edit `Modelfile`: point `FROM` to your file and set `SYSTEM` to the same system prompt as the dataset. Then:

```bash
ollama create clone -f Modelfile
ollama run clone "hey, what are you up to?"
```

## 5. Chat with your clone

With Ollama running:

```bash
./run_chat.sh
```

It opens `http://localhost:8000`. The page:

- waits 2 seconds after your last message, so you can send several in a row like in a real chat;
- splits the model's reply on `<|msg|>` and shows each part as a separate message with a "typing..." delay;
- shows placeholders as media (`[sticker]` as an emoji, `[audio]` as a voice message);
- keeps the history in your browser (🗑 clears it) and sends only the current conversation (since the last 24 h gap), formatted the same way as the training data.

To use another model name, change `MODEL` at the top of the script in `chat_web/index.html`.

## Files

| File | What it is |
|---|---|
| `prepare_dataset.py` | WhatsApp exports → `train.jsonl` / `eval.jsonl` |
| `train_colab.ipynb` | QLoRA fine-tuning with Unsloth on Colab, evaluation, test chat and GGUF export |
| `Modelfile` | Ollama model definition (chat template, system prompt, sampling) |
| `chat_web/` | Local chat page that talks to Ollama |
| `run_chat.sh` | Serves `chat_web/` on localhost and opens it |

## Troubleshooting

| Problem | Fix |
|---|---|
| `warning: 'X' never writes in ...` | `--me` doesn't match your name in the export. Open a `_chat.txt` and copy it exactly. |
| Very few conversations | Check `--date-order`. If lines aren't recognized, your export format differs from `[d/m/yy, H:MM:SS] Name: text`. |
| Loss stuck around 5.5 | `LORA_ALPHA` is wrong (see tips). |
| The sanity check cell prints nothing | `INSTRUCTION_PART` / `RESPONSE_PART` don't match the model's chat template. |
| Out of memory on Colab | `BATCH_SIZE = 1`, `GRAD_ACCUM = 8`, or lower `MAX_SEQ_LENGTH`. |
| Chat page says it can't reach the model | Open Ollama, check `ollama list` shows `clone`, and open the page through `run_chat.sh` (not by double-clicking the HTML file). |
| `ollama create` fails with "no space left on device" | It needs about the size of the GGUF free again. Free some disk space. |
