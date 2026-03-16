# telegram_gemini_group_bot.py
# One-file Telegram group bot using Google Gen AI (Gemini) + python-telegram-bot (async).
# Reply on mention or replies-to-bot; optionally see group chat for context (Privacy OFF/admin).
# Deps:
#   pip install --upgrade python-telegram-bot google-genai
# Notes:
#   - Disable Privacy in @BotFather (/setprivacy → Disable) and re-add the bot to the group
#     if you want it to read normal group messages for context. (Or make it admin.)
#   - SDK docs (google-genai): https://googleapis.github.io/python-genai/
#   - Telegram Bot API docs: https://core.telegram.org/bots/api

import asyncio
import time
import traceback
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, List, Tuple, TypeVar

from telegram import Update, MessageEntity
from telegram.constants import ChatAction
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes, filters
)

from google import genai
from google.genai import types  # keep for GenerateContentConfig etc.

# ========= PASTE YOUR KEYS/TOKENS =========
TELEGRAM_BOT_TOKEN = "8730972219:AAG_1tCx2nTrq6VKb2Q7SNw_ek6CsEJMeCM"
GEMINI_API_KEY     = "AIzaSyDg-peMiV9TftnlCjyuH5LZ2IxIvNBIUFc"   # from Google AI Studio
MODEL_ID           = "gemini-2.5-flash"            # or "gemini-2.5-pro"
# ==========================================

# In groups: True = reply only when @mentioned or replied-to; False = reply to all text
REQUIRE_MENTION = True

# Initialize Gemini client
genai_client = genai.Client(api_key=GEMINI_API_KEY.strip())

# In-memory context per chat (last N user messages)
ChatHistory = Dict[int, Deque[Tuple[str, str]]]
history: ChatHistory = defaultdict(lambda: deque(maxlen=20))

# Bot identity cache
BOT_META = {"id": None, "username": None}

# ---------- Retry helper ----------
T = TypeVar("T")

def retry_with_backoff(fn: Callable[[], T], *, retries: int = 3, base_delay: float = 0.5) -> T:
    """
    Retry transient errors (429/5xx) with exponential backoff + jitter.
    Raises the last exception if all retries fail.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status not in (429, 500, 502, 503, 504):
                # Non-transient → re-raise immediately
                raise
            attempt += 1
            if attempt > retries:
                raise
            delay = (base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * (time.time() % 1))
            print(f"[RETRY] Transient LLM error (status={status}). Attempt {attempt}/{retries} in {delay:.2f}s")
            time.sleep(delay)

# ---------- Utilities ----------
def _is_mention_of_bot(text: str, entities: List[MessageEntity], bot_username: str) -> bool:
    """
    Detect mention via entity metadata OR plain-text '@username' fallback
    (some clients send plain text without MessageEntity).
    """
    if not (text and bot_username):
        return False
    target = f"@{bot_username.lower()}"

    # 1) Entity-based detection
    if entities:
        for ent in entities:
            if ent.type == MessageEntity.MENTION:
                piece = text[ent.offset: ent.offset + ent.length].lower()
                if piece == target:
                    return True

    # 2) Fallback: substring search
    return target in text.lower()

async def _should_reply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    msg = update.effective_message
    if not msg or not msg.text:
        return False

    # Always reply in private chats
    if update.effective_chat and update.effective_chat.type == "private":
        return True

    # Group logic
    bot_id = BOT_META["id"]
    bot_username = BOT_META["username"]

    mentioned = _is_mention_of_bot(msg.text, msg.entities or [], bot_username)
    replied_to_bot = bool(
        msg.reply_to_message and
        msg.reply_to_message.from_user and
        msg.reply_to_message.from_user.id == bot_id
    )

    if REQUIRE_MENTION:
        return mentioned or replied_to_bot
    else:
        return True

def _build_context_prompt(chat_id: int) -> str:
    """Create a compact context block from recent group messages."""
    if chat_id not in history or not history[chat_id]:
        return ""
    lines = []
    for sender, text in list(history[chat_id])[-12:]:  # last 12 lines to keep prompt small
        text = text.replace("\n", " ").strip()
        if text:
            lines.append(f"{sender}: {text}")
    return ("Recent group context:\n" + "\n".join(lines) + "\n---\n") if lines else ""

def _extract_text(resp) -> str:
    """Robustly extract text from Google GenAI response."""
    if getattr(resp, "text", None):
        return resp.text
    for cand in getattr(resp, "candidates", []) or []:
        content = getattr(cand, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            if getattr(part, "text", None):
                return part.text
    return ""

def _generate_with_gemini_sync(prompt: str) -> str:
    """
    Blocking Gemini call with:
    - retries on transient errors
    - rich logging on failure (status/body/traceback)
    - FIX: pass contents as dict/string (no positional arg to Part.from_text)
    """
    def _do_request():
        return genai_client.models.generate_content(
            model=MODEL_ID,
            # ✅ Fix: pass as dict (or could be contents=prompt)
            contents={"text": prompt},  # per google-genai docs, both dict and plain string are valid
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=512,
            ),
        )

    try:
        resp = retry_with_backoff(_do_request, retries=3, base_delay=0.5)
        out = _extract_text(resp).strip()
        return out or "I'm here!"
    except Exception as e:
        # Log as much as we can
        print("=== LLM EXCEPTION ===")
        print("Type:", type(e).__name__)
        print("Error:", e)
        resp = getattr(e, "response", None)
        if resp is not None:
            try:
                print("HTTP status:", getattr(resp, "status_code", None))
                print("Headers:", getattr(resp, "headers", None))
                data = getattr(resp, "text", None) or getattr(resp, "content", None)
                if isinstance(data, (bytes, str)):
                    print("Body:", data[:1000])
                else:
                    print("Body:", data)
            except Exception:
                pass
        traceback.print_exc()
        raise

# ---------- Commands ----------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(
        "Hi! Add me to a group and @mention me (or reply to my message) to chat.\n"
        "Admins: disable Privacy Mode in @BotFather (/setprivacy → Disable) or make me admin "
        "if you want me to see normal group messages for context."
    )

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "How I work:\n"
        "• I reply when you @mention me or reply to my message in a group.\n"
        "• In DMs, just talk to me.\n"
        "• For context-aware answers in groups, disable Privacy Mode or make me admin.\n\n"
        "Commands:\n"
        "/mode mention — reply only when tagged/replied (default)\n"
        "/mode all — reply to all text in groups (careful: can be noisy)\n"
        "/summary [N] — summarize the last N messages I could see (default 30)\n"
        "/llmtest — quick Gemini connectivity test\n"
        "/debug — show bot info"
    )
    await update.effective_message.reply_text(text)

async def mode_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global REQUIRE_MENTION
    choice = (context.args[0].lower() if context.args else "").strip()
    if choice in {"mention", "mentions", "tag"}:
        REQUIRE_MENTION = True
        await update.effective_message.reply_text("Mode set to: mentions/replies only.")
    elif choice in {"all", "auto"}:
        REQUIRE_MENTION = False
        await update.effective_message.reply_text(
            "Mode set to: reply to all text messages. Tip: keep Privacy OFF or make me admin so I can see messages."
        )
    else:
        await update.effective_message.reply_text("Usage: /mode mention | all")

async def summary_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Summarize recent group context using Gemini (only works on messages I can see)."""
    chat = update.effective_chat
    if not chat:
        return

    try:
        n = int(context.args[0]) if context.args else 30
    except Exception:
        n = 30
    n = max(5, min(n, 200))

    msgs = list(history.get(chat.id, []))[-n:]
    if not msgs:
        await update.effective_message.reply_text("I don't have enough recent messages to summarize.")
        return

    lines = [f"{s}: {t.replace('\n', ' ').strip()}" for (s, t) in msgs if t.strip()]
    transcript = "\n".join(lines)

    prompt = (
        "Summarize the following group conversation in 5-8 bullet points. "
        "Be neutral and concise. Include any decisions or action items.\n\n"
        f"{transcript}"
    )

    await update.effective_message.chat.send_action(ChatAction.TYPING)
    try:
        summary = await asyncio.to_thread(_generate_with_gemini_sync, prompt)
        out = summary[:3900] + ("…" if len(summary) > 3900 else "")
        await update.effective_message.reply_text(out)
    except Exception as e:
        print("LLM summary error:", repr(e))
        await update.effective_message.reply_text("Couldn't generate summary right now.")

async def debug_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    me_id = BOT_META.get("id")
    me_user = BOT_META.get("username")
    await update.effective_message.reply_text(
        f"Bot debug:\n"
        f"- Username: @{me_user}\n"
        f"- ID: {me_id}\n"
        f"- Chat type: {update.effective_chat.type}\n"
        f"Tip: In groups, @mention me or reply to my message.\n"
        f"For context-aware replies, disable Privacy in @BotFather (/setprivacy → Disable) and re-add me, or promote me to admin."
    )

async def llmtest_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.chat.send_action(ChatAction.TYPING)
    try:
        out = await asyncio.to_thread(_generate_with_gemini_sync, "Reply with the word PONG only.")
        await update.effective_message.reply_text(f"LLM test: {out}")
    except Exception:
        await update.effective_message.reply_text(
            "LLM test failed. Check server console for the detailed error."
        )

# ---------- Message handler ----------
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Collect context + respond when triggered."""
    msg = update.effective_message
    chat = update.effective_chat
    user = update.effective_user

    # Log every text update (helps diagnose whether updates reach the bot & entities are present)
    print(
        f"[UPDATE] chat={chat.id if chat else None} type={chat.type if chat else None} "
        f"user={'BOT' if (user and user.is_bot) else (user.username or user.first_name)} "
        f"text={repr(msg.text)} entities={[ (e.type, e.offset, e.length) for e in (msg.entities or []) ]}"
    )

    # 1) Store context if we can see messages (Privacy OFF/admin)
    if chat and msg and msg.text:
        sender = user.first_name if user and user.first_name else (user.username or "User")
        if not (user and user.is_bot):
            history[chat.id].append((sender, msg.text))

    # 2) Decide if we should reply
    if not await _should_reply(update, context):
        return

    # 3) Build prompt: recent context + the user's latest message (strip any @mention)
    bot_username = BOT_META["username"] or ""
    cleaned = msg.text.replace(f"@{bot_username}", "").strip()

    context_block = _build_context_prompt(chat.id)
    system_style = (
        "You are a friendly, concise assistant in a Telegram group chat. "
        "Use the recent context only when helpful and keep replies short."
    )
    final_prompt = f"{system_style}\n\n{context_block}User: {cleaned}\nAssistant:"

    # 4) Generate
    await msg.chat.send_action(ChatAction.TYPING)
    try:
        reply = await asyncio.to_thread(_generate_with_gemini_sync, final_prompt)
        if len(reply) > 3900:
            reply = reply[:3900] + "…"
        await msg.reply_text(reply)
    except Exception as e:
        print("LLM error:", repr(e))
        # Slightly richer user-facing fallback (admins get a hint to check logs)
        is_admin = (user and user.id in {a.user.id for a in await chat.get_administrators()}) if chat.type != "private" else True
        notice = "I’m having trouble replying right now. Please try again."
        if is_admin:
            notice += " (Admins: see server console for LLM error details.)"
        await msg.reply_text(notice)

# ---------- App bootstrap ----------
async def on_startup(app: Application):
    me = await app.bot.get_me()
    BOT_META["id"] = me.id
    BOT_META["username"] = me.username
    print(f"✅ Logged in as @{me.username} (id={me.id})")

def main():
    app = (
        Application
        .builder()
        .token(TELEGRAM_BOT_TOKEN)
        .post_init(on_startup)
        .build()
    )

    # Commands
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("mode", mode_cmd))
    app.add_handler(CommandHandler("summary", summary_cmd))
    app.add_handler(CommandHandler("llmtest", llmtest_cmd))
    app.add_handler(CommandHandler("debug", debug_cmd))

    # All non-command text
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    print("Bot is starting…")
    app.run_polling(close_loop=False)  # long-polling; switch to webhooks later if desired

if __name__ == "__main__":
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN.startswith("PASTE_"):
        raise SystemExit("Paste your Telegram bot token into TELEGRAM_BOT_TOKEN.")
    if not GEMINI_API_KEY or GEMINI_API_KEY.startswith("PASTE_"):
        raise SystemExit("Paste your Gemini API key into GEMINI_API_KEY.")
    main()
