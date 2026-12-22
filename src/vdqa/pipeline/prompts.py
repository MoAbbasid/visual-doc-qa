"""Prompts and pipeline numbers. Copied from the notebook file qa.py with no change: these are the ones
that made the README scores. A change here makes a new pipeline version (see pipeline_version)."""
import hashlib

from vdqa import __version__
from vdqa.pins import EVIE_REVISION, QWEN_REVISION

TOP_K = 5
MAX_PAGE_TOKENS, RETRY_PAGE_TOKENS = 2000, 1280  # one page image; smaller retry after out-of-memory
MAX_TEXT_CHARS, RETRY_TEXT_CHARS = 8000, 4000
LABELS = "ABCDE"
READ_PROMPT = (
    "You are reading ONE page of a document to help answer a question.\n"
    "Document: {label}\n"
    "Question: {q}\n"
    "Copy from this page only the facts needed to answer the question: numbers exactly as printed, each with the "
    "row and column label or the sentence it belongs to. If the question names a specific date, period, place or "
    "item, use only facts about that one; if it names several, copy the facts for each one this page covers, even "
    "when the others are on other pages. Do not answer from memory and do not guess.\n"
    "Reply with the facts in at most 60 words. Reply with exactly NONE if this page does not contain the needed "
    "information, or if the table cell asked about is empty."
)
COMBINE_PROMPT = (
    "Answer the question using only the notes below. Each note was copied from one retrieved page; the document "
    "it comes from is shown in brackets.\n{notes}\n"
    "Question: {q}\n"
    "Rules:\n"
    "- Use only notes from the document, date or period the question asks about.\n"
    "- Answer every part of the question in one to three sentences. For a yes/no question start with Yes or No. "
    "Give numbers with their units. If a calculation is needed, do it and give the result.\n"
    "- \"short\" is the core answer only: one number without units or thousands separators if the question asks "
    "for a single number; Yes or No for a yes/no question; otherwise an empty string.\n"
    "- If the notes do not contain the answer, or say that the value asked for is empty, set answer and short "
    "to NOT_FOUND.\n"
    "Reply with JSON only: {{\"answer\": \"<answer>\", \"short\": \"<short>\", \"pages\": [\"<letter of each note used>\"]}}"
)

READ_MAX_NEW = 100
COMBINE_MAX_NEW = 250


def pipeline_version() -> str:
    """Package version, model revisions and a hash of the prompts and numbers."""
    parts = [READ_PROMPT, COMBINE_PROMPT, TOP_K, MAX_PAGE_TOKENS, RETRY_PAGE_TOKENS, MAX_TEXT_CHARS,
             RETRY_TEXT_CHARS, LABELS, READ_MAX_NEW, COMBINE_MAX_NEW]
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:8]
    return f"{__version__}|evie-{EVIE_REVISION[:7]}|qwen-{QWEN_REVISION[:7]}|prompts-{h}"
