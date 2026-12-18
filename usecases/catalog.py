"""Use-case catalog: templates and teacher kinds, read from JSON next to this module.

A template (templates/*.json) says what a job bot is for, what the owner
provides, the bot's system prompt, the data recipe (a weighted mix of kinds)
and the evaluation rubric. A kind (prompts/kinds.json) is one way of asking the
teacher model for training rows. Adding a use case is adding a JSON file.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
BRIEF_TEXT_LIMIT = 2000


class TemplateError(ValueError):
    """A brief or template choice the owner has to fix; the message says how."""


@lru_cache(maxsize=1)
def kinds() -> dict:
    data = json.loads((HERE / "prompts" / "kinds.json").read_text("utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


@lru_cache(maxsize=1)
def templates() -> dict:
    out = {}
    for path in sorted((HERE / "templates").glob("*.json")):
        tpl = json.loads(path.read_text("utf-8"))
        unknown = set(tpl["recipe"]["kinds"]) - set(kinds())
        if unknown:
            raise RuntimeError(f"template {tpl['id']} uses unknown kinds {sorted(unknown)}")
        out[tpl["id"]] = tpl
    return out


def get(template_id: str) -> dict:
    tpl = templates().get(template_id or "")
    if not tpl:
        raise TemplateError(f"Unknown use case '{template_id}'. Choose one of: {', '.join(templates())}.")
    return tpl


def summaries() -> list[dict]:
    """What the app screen and agents need to pick a use case and fill its brief."""
    return [{k: t[k] for k in ("id", "name", "purpose", "provide", "fields", "eval_rubric")} | {
        "kinds": {k: {"weight": w, "label": kinds()[k]["label"]} for k, w in t["recipe"]["kinds"].items()},
        "defaults": {k: t["recipe"][k] for k in ("default_train_rows", "default_eval_rows", "context_mode", "verify_with_teacher")},
    } for t in templates().values()]


def fill(text: str, values: dict) -> str:
    """Replace {known_key} placeholders; anything else (JSON braces) stays as written."""
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text)


def resolve_brief(tpl: dict, raw: dict | None) -> dict:
    """Validated brief: required fields present, defaults filled (defaults may
    refer to other fields, e.g. {org_name}), text trimmed and bounded."""
    raw = raw if isinstance(raw, dict) else {}
    brief, missing = {}, []
    for field in tpl["fields"]:
        value = raw.get(field["key"])
        value = value.strip() if isinstance(value, str) else ""
        if not value and field.get("required"):
            missing.append(field["label"])
        brief[field["key"]] = value[:BRIEF_TEXT_LIMIT] or field.get("default", "")
    if missing:
        raise TemplateError("Please fill in: " + ", ".join(missing) + ".")
    for _ in range(2):  # defaults referring to defaults
        brief = {k: fill(v, brief) for k, v in brief.items()}
    brief.setdefault("scope", f"questions about {brief['org_name']}")
    brief["contact_line"] = brief.get("contact", "")
    for key in ("schema_fields", "routes"):
        if key in brief:
            brief[key + "_list"] = parse_field_lines(brief[key])
    if "routes" in brief and not brief["routes_list"]:
        raise TemplateError("Add at least one destination, one per line as 'id: what belongs there'.")
    return brief


def parse_field_lines(text: str) -> list[dict]:
    """'name: meaning' lines -> [{name, meaning}] with names as JSON keys."""
    out = []
    for line in (text or "").splitlines():
        name, _, meaning = line.partition(":")
        name = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
        if name and name not in {f["name"] for f in out}:
            out.append({"name": name, "meaning": meaning.strip()})
    return out


def _display(brief: dict) -> dict:
    """Brief values as they read inside a sentence: list fields on one line."""
    values = dict(brief)
    if "schema_fields_list" in brief:
        values["schema_fields"] = ", ".join(f"{f['name']} ({f['meaning']})" if f["meaning"] else f["name"] for f in brief["schema_fields_list"])
    if "routes_list" in brief:
        values["routes"] = "; ".join(f"{r['name']} = {r['meaning']}" for r in brief["routes_list"])
    values.setdefault("voice", brief.get("tone", "clear and friendly"))
    return values


def system_prompt(tpl: dict, brief: dict) -> str:
    return re.sub(r"\s+", " ", fill(tpl["system_prompt"], _display(brief))).strip()


def kind_instruction(kind: str, brief: dict, n: int, extra: dict) -> str:
    return fill(kinds()[kind]["instruction"], {**_display(brief), **extra, "n": n})
