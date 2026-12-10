"""Store Sinhala and Tamil translations of each workflow pack's checklist in the pack's JSON file.

Run from the repo root after editing a pack's steps or quick replies:

    python -m backend.scripts.translate_checklists            # only missing or outdated entries
    python -m backend.scripts.translate_checklists --force    # translate everything again

Each entry keeps the hash of the English it was made from. If the English changes later, the app
stops using the stored entry and translates on demand instead, until this script is run again.
Review the output before committing: it is machine translation of official guidance.
"""

import argparse
import json
from pathlib import Path
import sys

from dotenv import load_dotenv

from backend.app.checklist_i18n import (
    TRANSLATED_LANGUAGES,
    pathway_source,
    quick_replies_source,
    source_hash,
    translate_with_gemini,
)
from backend.app.domain_registry import DEFAULT_WORKFLOWS_DIR


def translate_pack(pack: dict, force: bool) -> int:
    """Fill pack["i18n"]; returns the number of entries written."""
    sources = {f"pathway:{pid}": pathway_source(pack, pid) for pid in pack.get("pathways", {})}
    if pack.get("quick_replies"):
        sources["quick_replies"] = quick_replies_source(pack)
    written = 0
    i18n = pack.setdefault("i18n", {})
    for language in TRANSLATED_LANGUAGES:
        entries = i18n.setdefault(language, {})
        for key in list(entries):
            if key not in sources:
                del entries[key]  # pathway was removed from the pack
        for key, source in sources.items():
            digest = source_hash(source)
            if not force and entries.get(key, {}).get("source_hash") == digest:
                continue
            value = translate_with_gemini(source, language)
            if value is None:
                print(f"  ! {pack['workflow_id']} {key} -> {language}: translation failed, skipped")
                continue
            entries[key] = {"source_hash": digest, "value": value}
            written += 1
            print(f"  {pack['workflow_id']} {key} -> {language}")
    return written


def render_pack(original_text: str, pack: dict) -> str:
    """Rewrite only the trailing "i18n" block, leaving the hand-formatted rest of the file as it was."""
    body = original_text.rstrip()
    marker = '\n  "i18n": '
    idx = body.find(marker)
    body = body[:idx].rstrip().rstrip(",") if idx != -1 else body[:-1].rstrip()
    block = json.dumps(pack["i18n"], ensure_ascii=False, indent=2).replace("\n", "\n  ")
    text = f'{body},\n  "i18n": {block}\n}}\n'
    try:
        if json.loads(text) == pack:
            return text
    except json.JSONDecodeError:
        pass
    # "i18n" was not the last key: fall back to a plain rewrite of the whole file
    return json.dumps(pack, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_WORKFLOWS_DIR)
    parser.add_argument("--force", action="store_true", help="re-translate entries that are up to date")
    args = parser.parse_args()
    load_dotenv(override=False)

    failed = False
    for path in sorted(args.dir.glob("*.json")):
        original_text = path.read_text(encoding="utf-8")
        pack = json.loads(original_text)
        if not pack.get("pathways"):
            continue
        print(path.name)
        if translate_pack(pack, args.force):
            path.write_text(render_pack(original_text, pack), encoding="utf-8")
        missing = [
            (lang, key)
            for lang in TRANSLATED_LANGUAGES
            for key in [f"pathway:{p}" for p in pack["pathways"]]
            if key not in pack["i18n"].get(lang, {})
        ]
        failed = failed or bool(missing)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
