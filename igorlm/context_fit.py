"""Fit a request to the local engine's window by the engine's OWN token count.

Every IgorLM input budget turns tokens into chars at a fixed CHARS_PER_TOKEN (3.3, below).
Dense input tokenizes denser than that: on 2026-10-14 two `search` calls fed 513,421 chars of
ripgrep output (path prefixes repeated on every line ran at 1.44 chars/token, the whole window at
2.77 and 2.59) and the engine answered 400 — "request (185919 tokens) exceeds the available
context size (172032 tokens)" — which IgorLM reported as a generic error. The engine is the
only token oracle on the HTTP path (LM Studio has no tokenize endpoint), so instead of another
fixed ratio the server reads the engine's counts from that 400 and retries ONCE with the input
cut by the measured ratio, with 10% headroom: offline, both real failures then fit with 18,968+
tokens to spare (bug_search_context_overflow, E4).

This module is the pure part: recognise the overflow, compute the refit, word the announcements.
server.py owns the requests. Stdlib only, Python 3.11+: the tests run it on system python3.

It is also the ONE home of the window rule (feature_vram_tiers Task 1.3, FR-3): how many chars
of input a context of N tokens takes. server.py sizes every tool from input_chars() and
window_chars(); the VRAM tiers derive their input coverage and the smallest usable chat context
from the same functions, so the rule has one site. server.py's comments record three
stale-number incidents from copies of constants like these: never copy them, import them.
"""
import math
import re

# The window rule. MEASURED 2026-08-12: dense line-numbered code tokenizes at ~3.3 chars/token
# (a 532 KB glob passed the balancer's /4.2 admission but the engine 500'd), so every char
# budget uses 3.3.
CHARS_PER_TOKEN = 3.3
BUDGET_MARGIN_TOKENS = 15_000      # answer + framing + concurrency slack, kept out of the input
INPUT_FLOOR_TOKENS = 20_000        # the input is never sized below this many tokens
PROMPT_FRAMING = 4_000             # chars: question + system + template slack
DRAFT_ANSWER_TOKENS = 8_000        # draft's default answer, the largest default answer a tool asks
CONTEXT_STEP_TOKENS = 4_096        # chat contexts are whole multiples of this (32,768 = 8 steps)

REFIT_HEADROOM = 0.90       # the refit window ran 4-8% denser than the rejected one (E4)
MIN_REFIT_CHARS = 1_000     # a smaller refit leaves no input worth answering from
# overflow_error()'s opening words: the one wording a stored answer is recognised by (the tier
# approval's S-class ContextOverflow count, feature_vram_tiers T3)
OVERFLOW_HEAD = "IGORLM ERROR: input too large for the local model"

# A count has at most 9 digits: a longer run is not one, and the ledger facts stay small ints.
_COUNT = r"(\d{1,9})(?!\d)"
# llama.cpp's exceed_context_size_error message, as LM Studio and the balancer relay it.
_MESSAGE_RE = re.compile(r"request \(" + _COUNT + r" tokens\) exceeds the available context "
                         r"size \(" + _COUNT + r" tokens\)")
# Its fields, bare or inside a relayed JSON string (where each quote is escaped).
_PROMPT_FIELD_RE = re.compile(r'"n_prompt_tokens\\?"\s*:\s*' + _COUNT)
_CTX_FIELD_RE = re.compile(r'"n_ctx\\?"\s*:\s*' + _COUNT)


def input_chars(budget_tokens: int) -> int:
    """The input window in chars for a token budget (a context or the balancer's published
    input_budget): the budget less the margin, never below the floor, at CHARS_PER_TOKEN."""
    return int(max(INPUT_FLOOR_TOKENS, budget_tokens - BUDGET_MARGIN_TOKENS) * CHARS_PER_TOKEN)


def window_chars(context_tokens: int) -> int:
    """The chars a tool's content may take in a context of `context_tokens`: input_chars()
    less PROMPT_FRAMING (32,768 -> 62,000; 65,536 -> 162,768; 172,032 -> 514,205)."""
    return input_chars(context_tokens) - PROMPT_FRAMING


def min_chat_context(floor_tokens: int | None = None, answer_tokens: int | None = None) -> int:
    """The smallest chat context in which the floor input, its framing and the largest default
    answer fit, rounded up to the next CONTEXT_STEP_TOKENS (32,768 with today's constants).
    The defaults are the module's INPUT_FLOOR_TOKENS and DRAFT_ANSWER_TOKENS, read per call."""
    floor = INPUT_FLOOR_TOKENS if floor_tokens is None else floor_tokens
    answer = DRAFT_ANSWER_TOKENS if answer_tokens is None else answer_tokens
    need = floor + math.ceil(PROMPT_FRAMING / CHARS_PER_TOKEN) + answer
    return math.ceil(need / CONTEXT_STEP_TOKENS) * CONTEXT_STEP_TOKENS


def parse_overflow(body):
    """(n_prompt, n_ctx) when an engine error body says the prompt overflowed its window, else
    None. Reads the message form first (it survives the balancer's 500-char relay and a 300-char
    cut), then the n_prompt_tokens/n_ctx fields. `body` is text or bytes (decoded leniently);
    anything else, and any zero count, gives None."""
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8", "replace")
    if not isinstance(body, str) or not body:
        return None
    m = _MESSAGE_RE.search(body)
    if m:
        counts = (int(m.group(1)), int(m.group(2)))
    else:
        p, c = _PROMPT_FIELD_RE.search(body), _CTX_FIELD_RE.search(body)
        if not (p and c):
            return None
        counts = (int(p.group(1)), int(c.group(1)))
    return counts if all(counts) else None


def reserve_tokens(n_ctx, max_tokens, margin):
    """Tokens of the window kept free of input: the margin (capped at a quarter of a small
    window), or the answer budget actually sent when that is bigger (the smart policy sends
    max_tokens + THINK_BUDGET)."""
    return max(min(margin, n_ctx // 4), max_tokens or 0)


def _refit(prompt_chars, fixed_chars, n_prompt, n_ctx, max_tokens, margin):
    """(target tokens, refit chars) by FR-2's formula, in its evaluation order."""
    target = n_ctx - reserve_tokens(n_ctx, max_tokens, margin)
    return target, int(target * prompt_chars / n_prompt * REFIT_HEADROOM) - fixed_chars


def refit_chars(prompt_chars, fixed_chars, fed_chars, n_prompt, n_ctx, max_tokens, margin):
    """The chars the shrinkable input may keep so the retry fits, or None when no smaller
    request can (FR-2, FR-4): `prompt_chars` are all the message chars sent, `fixed_chars` the
    ones the tool cannot cut (system prompt, question, framing), `fed_chars` the ones it can,
    `n_prompt`/`n_ctx` the engine's counts and `max_tokens` the answer budget sent."""
    if n_prompt <= 0 or n_ctx <= 0:
        return None
    target, refit = _refit(prompt_chars, fixed_chars, n_prompt, n_ctx, max_tokens, margin)
    if target <= 0 or refit < MIN_REFIT_CHARS or refit >= fed_chars:
        return None
    return refit


def no_refit_reason(prompt_chars, fixed_chars, fed_chars, n_prompt, n_ctx, max_tokens, margin):
    """Why refit_chars gave None, worded for the caller's error (same arguments)."""
    if n_prompt <= 0 or n_ctx <= 0:
        return "the engine reported no usable token counts"
    target, refit = _refit(prompt_chars, fixed_chars, n_prompt, n_ctx, max_tokens, margin)
    if target <= 0:
        return (f"the answer reserve of {reserve_tokens(n_ctx, max_tokens, margin):,} tokens "
                f"fills the whole {n_ctx:,}-token window — lower max_answer_tokens or use "
                "model='fast'")
    if refit < MIN_REFIT_CHARS:
        room = refit + fixed_chars              # all the chars the window takes at this density
        if fixed_chars * 2 >= room:
            return (f"the question or instruction and its framing ({fixed_chars:,} chars) "
                    "leave no room for input — shorten them")
        return (f"the {n_ctx:,}-token window holds only about {room:,} chars of input this "
                f"dense ({prompt_chars / n_prompt:.2f} chars/token)")
    return "no smaller input would fit"


def chars_per_token(prompt_chars, n_prompt):
    """The measured ratio, or None when either side is unknown."""
    if not prompt_chars or not n_prompt or n_prompt <= 0:
        return None
    return prompt_chars / n_prompt


def refit_note(n_prompt, n_ctx, prompt_chars, kept, fed):
    """The one header line of an answer given from a refit window (FR-3). It starts with the
    INPUT TRUNCATED marker and says PARTIAL, the two flags the analyzer reads."""
    cpt = chars_per_token(prompt_chars, n_prompt) or 0.0
    return (f"⚠ INPUT TRUNCATED to fit the model's window: the engine rejected {n_prompt:,} "
            f"tokens against its {n_ctx:,}-token window ({cpt:.2f} chars/token measured), so "
            f"the input was cut to {kept:,} of the {fed:,} chars first fed — treat as PARTIAL "
            "coverage.\n")


def overflow_error(n_prompt, n_ctx, cpt=None, refit=None, why=""):
    """FR-4's actionable IGORLM ERROR. `cpt` is the measured chars/token when known, `refit`
    (refit chars, tokens) a retry the engine rejected too, `why` the reason no retry was sent."""
    ratio = f" ({cpt:.2f} chars/token measured)" if cpt else ""
    again = (f"; the input cut to {refit[0]:,} chars was rejected too, at {refit[1]:,} tokens"
             if refit else "")
    cause = f"; no smaller retry was sent: {why}" if why else ""
    return (f"{OVERFLOW_HEAD} — the engine rejected a "
            f"{n_prompt:,}-token request against its {n_ctx:,}-token window{ratio}{again}{cause}"
            ". To retry, narrow the paths or the pattern, or split the job by directory — or do "
            "the work yourself instead.")
