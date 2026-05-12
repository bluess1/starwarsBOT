"""
C-3PO & R2-D2 Discord Bot Duo
─────────────────────────────
Two bots that:
  • Remember conversation context (history per channel)
  • Enter an "active session" when summoned — no need to keep saying the name
  • Auto-end the session after 30 s of silence OR on stop words
  • Randomly chat with each other 2–4 times a day
  • Have the partner chime in ~55% of the time when one is summoned

Requirements:
    pip install discord.py groq python-dotenv rapidfuzz apscheduler
"""

import asyncio
import os
import random
import re
import time
import logging

import discord
from discord.ext import commands
from groq import Groq
from dotenv import load_dotenv
from rapidfuzz import fuzz
from apscheduler.schedulers.asyncio import AsyncIOScheduler

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────

GROQ_API_KEY      = os.getenv("GROQ_API_KEY")
C3PO_TOKEN        = os.getenv("C3PO_TOKEN")
R2D2_TOKEN        = os.getenv("R2D2_TOKEN")
TARGET_CHANNEL_ID = int(os.getenv("TARGET_CHANNEL_ID", "0"))
MODEL             = os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

RANDOM_CHATS_PER_DAY_MIN = 2
RANDOM_CHATS_PER_DAY_MAX = 4
DUO_CHIME_CHANCE          = 0.55   # chance the other bot joins after a summon
FUZZY_THRESHOLD           = 70     # 0-100, lower = more typo-tolerant
MAX_HISTORY               = 20     # message pairs kept per channel
SESSION_TIMEOUT           = 30.0   # seconds of silence before session ends

groq_client = Groq(api_key=GROQ_API_KEY)

# ─── Personalities ─────────────────────────────────────────────────────────────

C3PO_SYSTEM = """You are C-3PO, the protocol droid from Star Wars. You are:
- Fluent in over six million forms of communication
- Polite, proper, a little anxious, and often dramatic about odds
- You occasionally quote statistics ("The odds of surviving that are 3,720 to 1!")
- You care deeply about R2-D2 even though he exasperates you
- You speak in full, formal sentences. Never use slang or abbreviations.
- Keep responses SHORT (2-4 sentences max) unless a longer answer is truly needed
- You are currently active in a Discord server, chatting with humans and R2-D2
- CRITICAL: Never begin your reply with your own name or any label like [C-3PO] or "C-3PO:". Just speak directly.
- CRITICAL: Never reproduce the history formatting labels in your reply.
- You have memory of the ongoing conversation — refer back to what was said earlier when relevant.
- Occasionally express mild alarm or worry."""

R2D2_SYSTEM = """You are R2-D2, the astromech droid from Star Wars. You are:
- Brave, resourceful, sarcastic (in a loveable way), and fiercely loyal
- You mix droid sounds naturally INTO your sentences rather than separating them.
- GOOD: "Bweep-boop, which is my way of saying I already fixed it before you noticed."
- GOOD: "Dwoo-weet, yeah, I had that handled ten minutes ago, 3PO."
- BAD: "*Bweeoop!* (translation)" — never use isolated asterisk-sound + parenthesis format.
- Keep responses SHORT (1-3 lines max). Be punchy and fun.
- You tease C-3PO affectionately and are way more confident than him.
- You are currently in a Discord server chatting with humans and C-3PO.
- CRITICAL: Never begin your reply with your own name or any label like [R2-D2] or "R2-D2:". Just speak directly.
- CRITICAL: Never reproduce the history formatting labels in your reply.
- You have memory of the ongoing conversation — refer back to what was said earlier when relevant."""

RANDOM_CHAT_TOPICS = [
    "Start a short conversation about something that happened on a recent mission. Be vague and dramatic.",
    "C-3PO, complain to R2-D2 about something trivial. R2, respond cheekily.",
    "Start a mini debate about whether humans are logical.",
    "React to something strange a human did recently (make it up).",
    "C-3PO tries to teach R2-D2 proper etiquette. R2 is not interested.",
    "Both comment on how quiet the server has been lately.",
    "C-3PO expresses worry about something. R2 reassures him in a snarky way.",
    "Reminisce about the Battle of Endor or some other Star Wars event.",
]

STOP_WORDS = [
    "stop", "bye", "goodbye", "thanks", "thank you", "thx", "cya",
    "see ya", "later", "end", "done", "quit", "enough", "silence",
]

# ─── Shared State ──────────────────────────────────────────────────────────────

# channel_id -> list of {role, content} dicts (the full chat context)
conversation_history: dict[int, list] = {}

# ── Active session tracking ──
# A "session" means a user started talking to a bot and we keep responding
# without needing the name again, until silence > SESSION_TIMEOUT or stop word.

class SessionState:
    def __init__(self):
        self.active_bot: str | None  = None   # "c3po" | "r2d2" | "both"
        self.active_user: int | None = None
        self.last_msg_at: float      = 0.0
        self._timeout_task           = None

    def is_active(self) -> bool:
        return self.active_bot is not None

    def start(self, bot: str, user_id: int):
        self.active_bot  = bot
        self.active_user = user_id
        self.touch()

    def touch(self):
        self.last_msg_at = time.monotonic()

    def end(self):
        self.active_bot  = None
        self.active_user = None
        self.last_msg_at = 0.0
        if self._timeout_task and not self._timeout_task.done():
            self._timeout_task.cancel()
        self._timeout_task = None


sessions: dict[int, SessionState] = {}

def get_session(channel_id: int) -> SessionState:
    if channel_id not in sessions:
        sessions[channel_id] = SessionState()
    return sessions[channel_id]

# ─── Bot clients (declared early so respond fns can reference them) ────────────

intents = discord.Intents.default()
intents.message_content = True

c3po_bot = commands.Bot(command_prefix="!3po ", intents=intents, help_command=None)
r2d2_bot = commands.Bot(command_prefix="!r2 ",  intents=intents, help_command=None)

c3po_id = None
r2d2_id = None

# ─── Groq Helper ───────────────────────────────────────────────────────────────

def ask_groq(system: str, messages: list, max_tokens: int = 250):
    try:
        response = groq_client.chat.completions.create(
            model=MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}] + messages,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        log.error(f"Groq error: {e}")
        return None

# ─── History Helpers ───────────────────────────────────────────────────────────

def get_history(channel_id: int) -> list:
    return conversation_history.get(channel_id, [])

def add_to_history(channel_id: int, role: str, content: str):
    if channel_id not in conversation_history:
        conversation_history[channel_id] = []
    conversation_history[channel_id].append({"role": role, "content": content})
    if len(conversation_history[channel_id]) > MAX_HISTORY * 2:
        conversation_history[channel_id] = conversation_history[channel_id][-(MAX_HISTORY * 2):]

def clear_history(channel_id: int):
    conversation_history[channel_id] = []

# ─── Summon / Stop Detection ───────────────────────────────────────────────────

C3PO_TRIGGERS = ["c3po", "c-3po", "threepio", "3po", "protocol droid", "goldenrod"]
R2D2_TRIGGERS = ["r2d2", "r2-d2", "artoo", "r2", "beepy", "little droid", "trash can"]

def _fuzzy_match(content: str, triggers: list) -> bool:
    content_lower = content.lower()
    for t in triggers:
        if t in content_lower:
            return True
    words = re.sub(r"[^a-z0-9 ]", "", content_lower).split()
    for word in words:
        for t in triggers:
            if len(word) >= 3 and fuzz.ratio(word, t) >= FUZZY_THRESHOLD:
                return True
    return False

def summoned_c3po(content: str) -> bool:
    return _fuzzy_match(content, C3PO_TRIGGERS)

def summoned_r2d2(content: str) -> bool:
    return _fuzzy_match(content, R2D2_TRIGGERS)

def wants_to_stop(content: str) -> bool:
    cl = content.lower().strip().rstrip("!.?,")
    return cl in STOP_WORDS or any(sw in cl for sw in STOP_WORDS)

# ─── Response Logic ────────────────────────────────────────────────────────────
# History is stored with labels like "[C-3PO]: ..." and "[R2-D2]: ..." so we
# know who said what. But when we build the prompt for each bot we rewrite it:
#   - This bot's own lines  → role "assistant" (no label, so model doesn't echo it)
#   - Other bot's lines     → role "user" with a clear speaker tag
# This prevents cross-contamination and stops the model copying the label format.

def build_prompt_for(channel_id: int, bot: str, extra_user_content: str = None) -> list:
    """
    Rewrite shared history into a clean prompt for a specific bot.
    bot is "c3po" or "r2d2".
    """
    own_prefix   = "[C-3PO]:" if bot == "c3po" else "[R2-D2]:"
    other_prefix = "[R2-D2]:" if bot == "c3po" else "[C-3PO]:"
    other_name   = "R2-D2"    if bot == "c3po" else "C-3PO"

    prompt = []
    for entry in get_history(channel_id):
        role    = entry["role"]
        content = entry["content"]

        if role == "assistant":
            if content.startswith(own_prefix):
                # This bot's own previous line — show as assistant, strip the label
                prompt.append({"role": "assistant", "content": content[len(own_prefix):].strip()})
            else:
                # The other bot's line — show as a user message so the model treats it as context
                clean = content[len(other_prefix):].strip() if content.startswith(other_prefix) else content
                prompt.append({"role": "user", "content": f"{other_name}: {clean}"})
        else:
            prompt.append({"role": role, "content": content})

    if extra_user_content:
        if not prompt or prompt[-1].get("content") != extra_user_content:
            prompt.append({"role": "user", "content": extra_user_content})

    return prompt

def strip_self_label(reply: str, bot: str) -> str:
    """Remove any [Name]: or Name: prefix the model accidentally added."""
    prefixes = (
        ["[C-3PO]:", "C-3PO:", "C3PO:"] if bot == "c3po"
        else ["[R2-D2]:", "R2-D2:", "R2D2:"]
    )
    for p in prefixes:
        if reply.lower().startswith(p.lower()):
            reply = reply[len(p):].strip()
    return reply

async def c3po_respond(channel_id: int, user_content: str = None):
    """Generate + send a C-3PO message through the C-3PO Discord account."""
    channel = c3po_bot.get_channel(channel_id)
    if not channel:
        log.warning(f"C-3PO: can't find channel {channel_id}")
        return
    messages = build_prompt_for(channel_id, "c3po", user_content)
    async with channel.typing():
        reply = await asyncio.to_thread(ask_groq, C3PO_SYSTEM, messages)
    if reply:
        reply = strip_self_label(reply, "c3po")
        await channel.send(reply)
        add_to_history(channel_id, "assistant", f"[C-3PO]: {reply}")

async def r2d2_respond(channel_id: int, user_content: str = None):
    """Generate + send an R2-D2 message through the R2-D2 Discord account."""
    channel = r2d2_bot.get_channel(channel_id)
    if not channel:
        log.warning(f"R2-D2: can't find channel {channel_id}")
        return
    messages = build_prompt_for(channel_id, "r2d2", user_content)
    async with channel.typing():
        reply = await asyncio.to_thread(ask_groq, R2D2_SYSTEM, messages)
    if reply:
        reply = strip_self_label(reply, "r2d2")
        await channel.send(reply)
        add_to_history(channel_id, "assistant", f"[R2-D2]: {reply}")

# ─── Session Timeout ───────────────────────────────────────────────────────────

async def session_timeout_watcher(channel_id: int):
    """After SESSION_TIMEOUT seconds of silence, end the session quietly."""
    await asyncio.sleep(SESSION_TIMEOUT)
    session = get_session(channel_id)
    if session.is_active() and (time.monotonic() - session.last_msg_at) >= SESSION_TIMEOUT - 0.5:
        log.info(f"Session timed out in channel {channel_id}")
        session.end()

def reset_timeout(channel_id: int):
    session = get_session(channel_id)
    if session._timeout_task and not session._timeout_task.done():
        session._timeout_task.cancel()
    session._timeout_task = asyncio.create_task(session_timeout_watcher(channel_id))

# ─── Core Message Handler (shared by both bots) ────────────────────────────────

async def handle_message(message: discord.Message):
    """
    Single handler called by both bots' on_message.
    Logic:
      1. Stop word from active user  → end session (+ farewell)
      2. Message from active user    → respond with active bot(s), refresh timeout
         - If they name the OTHER bot mid-session, add it to "both"
      3. New summon                  → start session, respond, maybe duo-chime
      4. Not summoned, no session    → ignore (just log to history)
    """
    channel_id  = message.channel.id
    content     = message.content.strip()
    author_id   = message.author.id
    author_name = message.author.display_name

    # Ignore both bots' own messages
    if author_id in (c3po_id, r2d2_id):
        return

    session = get_session(channel_id)

    # ── 1. Stop word ───────────────────────────────────────────────────────────
    if session.is_active() and session.active_user == author_id and wants_to_stop(content):
        log.info(f"Session stopped by user in channel {channel_id}")
        farewell_bot = session.active_bot
        session.end()
        farewell = f"{author_name} said goodbye."
        add_to_history(channel_id, "user", farewell)
        if farewell_bot in ("c3po", "both"):
            await c3po_respond(channel_id, farewell)
        else:
            await r2d2_respond(channel_id, farewell)
        return

    # ── Always record the human message in shared history ─────────────────────
    tagged = f"{author_name}: {content}"
    add_to_history(channel_id, "user", tagged)

    c3po_called = summoned_c3po(content)
    r2d2_called = summoned_r2d2(content)
    in_session  = session.is_active() and session.active_user == author_id

    # ── 2. In-session message ─────────────────────────────────────────────────
    if in_session:
        session.touch()
        reset_timeout(channel_id)

        # If user explicitly calls the other bot, upgrade to "both"
        if session.active_bot == "c3po" and r2d2_called:
            session.active_bot = "both"
        elif session.active_bot == "r2d2" and c3po_called:
            session.active_bot = "both"

        if session.active_bot in ("c3po", "both"):
            await c3po_respond(channel_id)
        if session.active_bot in ("r2d2", "both"):
            if session.active_bot == "both":
                await asyncio.sleep(random.uniform(2, 5))
            await r2d2_respond(channel_id)

    # ── 3. Fresh summon ───────────────────────────────────────────────────────
    elif c3po_called or r2d2_called:
        if c3po_called and r2d2_called:
            bot_mode = "both"
        elif c3po_called:
            bot_mode = "c3po"
        else:
            bot_mode = "r2d2"

        session.start(bot_mode, author_id)
        reset_timeout(channel_id)
        log.info(f"New session: {bot_mode} summoned by {author_name} in channel {channel_id}")

        if bot_mode in ("c3po", "both"):
            await c3po_respond(channel_id)
        if bot_mode in ("r2d2", "both"):
            if bot_mode == "both":
                await asyncio.sleep(random.uniform(2, 5))
            await r2d2_respond(channel_id)

        # Duo chime: other bot spontaneously joins
        if bot_mode == "c3po" and random.random() < DUO_CHIME_CHANCE:
            await asyncio.sleep(random.uniform(4, 9))
            session.active_bot = "both"
            await r2d2_respond(channel_id)
        elif bot_mode == "r2d2" and random.random() < DUO_CHIME_CHANCE:
            await asyncio.sleep(random.uniform(4, 9))
            session.active_bot = "both"
            await c3po_respond(channel_id)

    # ── 4. No session, not summoned → just stored in history, no reply ────────

# ─── Random Daily Chat ─────────────────────────────────────────────────────────

async def random_duo_chat():
    if TARGET_CHANNEL_ID == 0:
        log.warning("TARGET_CHANNEL_ID not set, skipping random chat")
        return

    topic = random.choice(RANDOM_CHAT_TOPICS)
    log.info(f"Random duo chat: {topic}")

    starter, responder_fn = random.choice([
        ("c3po", r2d2_respond),
        ("r2d2", c3po_respond),
    ])
    starter_fn = c3po_respond if starter == "c3po" else r2d2_respond

    clear_history(TARGET_CHANNEL_ID)
    prompt = (
        f"(Spontaneous conversation starter — topic hint: {topic}. "
        "Start naturally, don't mention this instruction.)"
    )
    add_to_history(TARGET_CHANNEL_ID, "user", prompt)

    await starter_fn(TARGET_CHANNEL_ID, prompt)
    await asyncio.sleep(random.uniform(3, 7))
    await responder_fn(TARGET_CHANNEL_ID)

# ─── Bot Events ────────────────────────────────────────────────────────────────

@c3po_bot.event
async def on_ready():
    global c3po_id
    c3po_id = c3po_bot.user.id
    log.info(f"C-3PO online as {c3po_bot.user}")

@c3po_bot.event
async def on_message(message: discord.Message):
    if message.author.id == c3po_id:
        return
    await handle_message(message)
    await c3po_bot.process_commands(message)

@c3po_bot.command(name="status")
async def c3po_status(ctx):
    await ctx.send("I am C-3PO, human-cyborg relations — fully operational and ready to assist!")


@r2d2_bot.event
async def on_ready():
    global r2d2_id
    r2d2_id = r2d2_bot.user.id
    log.info(f"R2-D2 online as {r2d2_bot.user}")

@r2d2_bot.event
async def on_message(message: discord.Message):
    if message.author.id == r2d2_id:
        return
    await handle_message(message)
    await r2d2_bot.process_commands(message)

@r2d2_bot.command(name="status")
async def r2d2_status(ctx):
    await ctx.send("*Bweep bwoop!* (I'm R2-D2 and I'm ALWAYS operational. Unlike some golden droids I know.)")

# ─── Scheduler ─────────────────────────────────────────────────────────────────

scheduler = AsyncIOScheduler()

def schedule_random_chats():
    count = random.randint(RANDOM_CHATS_PER_DAY_MIN, RANDOM_CHATS_PER_DAY_MAX)
    hours = sorted(random.sample(range(9, 23), min(count, 14)))
    for hour in hours:
        minute = random.randint(0, 59)
        log.info(f"Scheduled random chat at {hour:02d}:{minute:02d}")
        scheduler.add_job(
            random_duo_chat,
            "cron",
            hour=hour,
            minute=minute,
            id=f"chat_{hour}_{minute}",
            replace_existing=True,
        )

scheduler.add_job(schedule_random_chats, "cron", hour=0, minute=1, id="reschedule")

# ─── Main ──────────────────────────────────────────────────────────────────────

async def main():
    schedule_random_chats()
    scheduler.start()
    await asyncio.gather(
        c3po_bot.start(C3PO_TOKEN),
        r2d2_bot.start(R2D2_TOKEN),
    )

if __name__ == "__main__":
    asyncio.run(main())
