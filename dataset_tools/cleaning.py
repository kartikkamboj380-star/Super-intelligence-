"""Conservative, opt-in rules for leading AI self-introductions.

These rules are intentionally narrow: they cannot infer intent or license rights.
"""

import re

# Built-ins match complete identity sentences, not capabilities, restrictions,
# provider names, or arbitrary sentences containing the words "AI assistant".
STANDARD_RULES = (
    ("ai_identity_sentence", re.compile(
        r"\s*(?:(?:hello|hi|hey)[,!][ \t]+)?(?:i['’]m|i am)[ \t]+"
        r"(?:an?[ \t]+)?(?:ai[ \t]+(?:language[ \t]+model|assistant|chatbot)|"
        r"artificial[ \t]+intelligence[ \t]+assistant|large[ \t]+language[ \t]+model|virtual[ \t]+assistant)[.!][ \t\r\n]+", re.IGNORECASE)),
    ("named_identity_sentence", re.compile(
        r"\s*(?:(?:hello|hi|hey)[,!][ \t]+)?(?:i['’]m|i am)[ \t]+"
        r"(?:chatgpt|claude|gemini|copilot|bard)"
        r"(?:,[ \t]+an?[ \t]+ai[ \t]+(?:assistant|language[ \t]+model|chatbot))?"
        r"[.!][ \t\r\n]+", re.IGNORECASE)),
    ("named_name_sentence", re.compile(
        r"\s*(?:(?:hello|hi|hey)[,!][ \t]+)?my[ \t]+name[ \t]+is[ \t]+"
        r"(?:chatgpt|claude|gemini|copilot|bard)[.!][ \t\r\n]+", re.IGNORECASE)),
    ("as_ai_clause", re.compile(
        r"\s*as[ \t]+an?[ \t]+ai[ \t]+(?:language[ \t]+model|assistant|chatbot),[ \t]+", re.IGNORECASE)),
    ("hindi_identity_sentence", re.compile(
        r"\s*(?:नमस्ते[,!][ \t]+)?मैं[ \t]+एक[ \t]+(?:एआई|ए॰आई॰|AI)[ \t]+(?:सहायक|भाषा[ \t]+मॉडल)[ \t]+हूँ[।.!][ \t\r\n]+", re.IGNORECASE)),
)

EXACT_PREFIXES = ("As an AI language model, ", "As an AI assistant, ")
MAX_INTROS = 8


def strip_introductions(text, mode, custom_prefixes, extra_rules=()):
    """Return (text, rule names). Never remove the entire nonblank value.

    Standard rules can remove up to MAX_INTROS consecutive matches. Custom
    prefixes are tried afterward and only one is removed, as in older versions.
    """
    rules_used = []
    if mode == "exact":
        for prefix in EXACT_PREFIXES:
            if text.startswith(prefix) and text[len(prefix):].strip():
                text = text[len(prefix):]
                rules_used.append("exact_intro")
                break
    elif mode == "standard":
        for _ in range(MAX_INTROS):
            for name, pattern in STANDARD_RULES + extra_rules:
                match = pattern.match(text)
                if match and text[match.end():].strip():
                    # Clauses such as "As an AI, I cannot..." are contextual,
                    # not reliably disposable boilerplate.
                    remainder = text[match.end():]
                    if name == "as_ai_clause" and re.match(r"(?:i\b|my\b|me\b)", remainder, re.IGNORECASE):
                        continue
                    text = text[match.end():]
                    rules_used.append(name)
                    break
            else:
                break
    # Preserve historical behavior: --strip-ai-intros and a custom prefix
    # used to be mutually exclusive for the same field.
    if not rules_used:
        for prefix in custom_prefixes:
            if text.startswith(prefix) and text[len(prefix):].strip():
                text = text[len(prefix):]
                rules_used.append("custom_prefix")
                break
    return text, rules_used


def custom_name_rules(names):
    """Build literal, user-provided name matchers (not arbitrary regex)."""
    rules = []
    for name in names:
        pattern = (r"\s*(?:(?:hello|hi|hey)[,!][ \t]+)?(?:i['’]m|i am)[ \t]+"
                   + re.escape(name)
                   + r"(?:,[ \t]+an?[ \t]+ai[ \t]+(?:assistant|language[ \t]+model|chatbot))?[.!][ \t\r\n]+")
        rules.append(("custom_name", re.compile(pattern, re.IGNORECASE)))
    return tuple(rules)
