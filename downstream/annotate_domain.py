"""Research-domain labels with Claude for bonus task B (downstream/tstr_attr.py): ACTG-ARL's bioRxiv domain prompt
(github.com/actg-arl/ACTG-ARL, annotation/prompts/biorxiv_domain_inference_prompt.txt at commit d68e4bf, copied
verbatim to downstream/prompts/) through annotate_claude.py's machinery: the same subcommands (count, sync, submit,
status, orphans, adopt, fetch), batch state, cache, prompt caching and cost records.

What differs from annotate_claude.py (the module is used as is; four of its names are replaced at start-up):
  ATTRS         ["research_domain"]: one output column, map_research_domain
  json_schema   {"research_domain": one of the 8 domain names} (enum), so every answer is one of ACTG-ARL's names.
                ACTG-ARL asks for the bare name (Gemini, no schema); with --no_json_schema the bare-name answer is
                read instead (parse below)
  get_prompt_fn the ACTG-ARL prompt with {abstract_text} replaced by the text (no MAPLE prompt, no --maple_dir)
  parse_labels  JSON {"research_domain": ...} or a bare name; matched to the 8 names (tstr_attr.clean_domain);
                anything else is a failed row (retried with submit --retry_errors)

    python downstream/annotate_domain.py count --csv texts_domain.csv --out claude_domain.csv
    python downstream/annotate_domain.py submit --csv texts_domain.csv --out claude_domain.csv
    (or through downstream/mac_bonus_labels.sh domain <command>)
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import annotate_claude as ac  # noqa: E402
from downstream.tstr_attr import DOMAIN, DOMAINS, clean_domain  # noqa: E402

PROMPT_FILE = REPO / "downstream" / "prompts" / "biorxiv_domain_inference_prompt.txt"
SLOT = "{abstract_text}"


def load_prompt(path=PROMPT_FILE):
    template = Path(path).read_text()
    if template.count(SLOT) != 1:
        raise ValueError(f"{path}: expected one {SLOT}")
    return lambda text: template.replace(SLOT, str(text))


def json_schema(attrs=None):
    return {"type": "object", "properties": {DOMAIN: {"type": "string", "enum": list(DOMAINS)}},
            "required": [DOMAIN], "additionalProperties": False}


def parse_labels(text):
    value = None
    try:
        obj = json.loads(ac.extract_json(text))
        if isinstance(obj, dict):
            value = obj.get(DOMAIN)
    except Exception:
        value = text
    name = clean_domain(value)
    if name is None:
        raise ValueError(f"not one of the 8 domains: {str(value)[:60]!r}")
    return {DOMAIN: name}


def install():
    """Point annotate_claude at the domain task (idempotent)."""
    prompt_fn = load_prompt()
    ac.ATTRS = [DOMAIN]
    ac.json_schema = json_schema
    ac.get_prompt_fn = lambda args: prompt_fn
    ac.parse_labels = parse_labels
    return prompt_fn


def main(argv=None, client=None):
    install()
    return ac.main(argv, client=client)


if __name__ == "__main__":
    main()
