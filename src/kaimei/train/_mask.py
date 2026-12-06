"""What never leaves the machine: secret-looking config values, command-line values and tokens in console text.

Config values under keys that name a secret (key, token, secret, password, credential and their spellings) are
replaced by ``***`` when they are text; numbers stay (``key_dim`` or ``max_tokens`` hold no secret). Text anywhere
is scrubbed of common token formats (Kaimei, OpenAI, Anthropic, GitHub, Hugging Face, AWS, Slack, Google, Stripe,
GitLab, npm, JWTs, bearer headers) and of passwords in URLs.
"""

from __future__ import annotations

import re
from typing import Any, List, Mapping, Sequence

MASK = "***"

_SECRET_WORDS = frozenset(
    {
        "key",
        "apikey",
        "token",
        "secret",
        "secrets",
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "credential",
        "credentials",
        "auth",
        "authorization",
        "cookie",
    }
)

_TOKENS = re.compile(
    "|".join(
        [
            r"km_(?:live|test)_[A-Za-z0-9_\-]{8,}",
            r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}",
            r"gh[pousr]_[A-Za-z0-9]{30,}",
            r"github_pat_[A-Za-z0-9_]{30,}",
            r"hf_[A-Za-z0-9]{30,}",
            r"(?:AKIA|ASIA)[0-9A-Z]{16}",
            r"xox[abprs]-[A-Za-z0-9\-]{10,}",
            r"AIza[0-9A-Za-z_\-]{35}",
            r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}",
            r"glpat-[A-Za-z0-9_\-]{20,}",
            r"npm_[A-Za-z0-9]{36}",
            r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",
        ]
    )
)
_BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]{8,}=*")
_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^/\s:@]+):([^/\s@]+)@")
_ASSIGNED = re.compile(
    r"(?i)\b([\w.\-]*(?:password|passwd|secret|token|api[_\-]?key|access[_\-]?key|private[_\-]?key|credential)s?)"
    r"(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;'\"]*[A-Za-z][^\s,;'\"]*)"
)
_SPECIAL_TOKEN = re.compile(r"^\s*[\[<].{0,40}[\]>]\s*$")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def key_words(name: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", _CAMEL.sub("_", str(name)).lower())


def is_secret_key(name: str) -> bool:
    """Whether a config key or command-line flag names a secret: ``api_key``, ``hubToken``, ``--password``."""
    words = key_words(name)
    if any(word in _SECRET_WORDS for word in words):
        return True
    joined = "".join(words)
    return joined.endswith(("apikey", "secretkey", "accesskey", "privatekey"))


def scrub_text(text: str) -> str:
    """``text`` with tokens, bearer values, URL passwords and ``password=...`` style values replaced by ``***``."""
    if not text:
        return text
    text = _TOKENS.sub(MASK, text)
    text = _BEARER.sub(lambda m: m.group(1) + MASK, text)
    text = _URL_CREDENTIALS.sub(lambda m: f"{m.group(1)}{m.group(2)}:{MASK}@", text)
    return _ASSIGNED.sub(lambda m: m.group(1) + m.group(2) + MASK, text)


def strip_url_credentials(url: str) -> str:
    """A remote URL without whatever stood before ``@`` (a user and token): ``https://github.com/org/repo.git``."""
    return re.sub(r"(?i)^([a-z][a-z0-9+.\-]*://)[^/@\s]+@", r"\1", url.strip())


def mask_config(value: Any, _secret: bool = False, _token: bool = False) -> Any:
    """A config with the text under secret-looking keys masked, recursively."""
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            words = key_words(str(key))
            secret = _secret or is_secret_key(str(key))
            out[str(key)] = mask_config(item, secret, _token or (secret and "token" in words))
        return out
    if isinstance(value, (list, tuple)):
        return [mask_config(item, _secret, _token) for item in value]
    if isinstance(value, str):
        if not _secret:
            return scrub_text(value)
        if not value or (_token and _SPECIAL_TOKEN.match(value)):
            # A tokenizer's special tokens ("[PAD]", "</s>") are vocabulary, not credentials.
            return value
        return MASK
    if isinstance(value, bytes):
        return MASK if _secret else value
    return value


def mask_argv(argv: Sequence[str]) -> List[str]:
    """A command line with the values of secret-looking flags (``--api-key X``, ``--token=X``, ``PASSWORD=X``)
    masked, and tokens scrubbed from every argument."""
    out: List[str] = []
    mask_next = False
    for raw in argv:
        arg = str(raw)
        if mask_next:
            mask_next = False
            if not arg.startswith("-"):
                out.append(MASK)
                continue
        flag = re.match(r"^(--?[\w.\-]+)=(.*)$", arg, re.S)
        if flag and is_secret_key(flag.group(1).lstrip("-")):
            out.append(f"{flag.group(1)}={MASK}")
            continue
        if arg.startswith("-") and len(arg) > 1 and is_secret_key(arg.lstrip("-")):
            out.append(arg)
            mask_next = True
            continue
        assigned = re.match(r"^([A-Za-z_][\w]*)=(.*)$", arg, re.S)
        if assigned and is_secret_key(assigned.group(1)):
            out.append(f"{assigned.group(1)}={MASK}")
            continue
        out.append(scrub_text(arg))
    return out


__all__ = ["MASK", "is_secret_key", "mask_argv", "mask_config", "scrub_text", "strip_url_credentials"]
