"""Run the reader's actual introductory snippets and check local documentation links."""

import ast
import inspect
import re
import runpy
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
GITHUB_MAIN = "https://github.com/muellerberndt/cadence/blob/main/"
# A block right after this marker is illustrative (it reads data the page cannot build) and is
# not run; every other ``python`` block on a page is.
NOT_RUN = "<!-- not-run"
BLOCK = re.compile(r"(<!-- not-run[^\n]*-->\n)?```python\n(.*?)```", re.S)
# pages whose blocks need an optional dependency
REQUIRES = {"docs/backends.md": "torch"}
# pages whose blocks import a benchmark instrument, a module of a source checkout
INSTRUMENTS = {"benchmarks/instruments/README.md", "docs/anatomy.md"}


def snippets(page: str) -> list[str]:
    text = (ROOT / page).read_text(encoding="utf-8")
    return [code for marker, code in BLOCK.findall(text) if not marker]


def test_continuing_brain_example():
    """Exercise real outcomes and saved feedback, including the private graph control."""
    example = runpy.run_path(str(ROOT / "examples/continuing_brain.py"))
    report = example["run"]()
    assert report["saved_feedback_continuation_identical"]
    assert report["free_queries_preserved_live_checkpoint"]
    assert report["associative_writes"] == report["executed_transitions"]
    for outcome in report["outcomes"]:
        # Validate the witness independently of the example's label/execute helpers.
        cue = outcome["cue"]
        changed = outcome["phase"] in {"changed_environment", "repair", "continued_use"}
        expected = cue if changed else 1 - cue
        assert outcome["observed_target"] == expected
        assert outcome["reward"] == float(outcome["action"] == expected)
        if outcome["next_teacher"] is not None:
            assert outcome["reward"] == 0.0
            assert outcome["phase"] in {"bootstrap", "repair"}
            assert outcome["next_cue"] == cue
            assert outcome["next_teacher"] == expected
        else:
            assert outcome["next_cue"] == 1 - cue
        free = outcome["free_answer"]
        assert free["operation"] == "act" and "scope" not in free
        assert free["qualified"] and free["max_residual"] <= free["tolerance"]
        assert free["steps"] <= free["budget"]
        work = outcome["step_settlement_work"]
        assert work["sweeps"] >= free["steps"] + work["nudged_sweeps"]
    for previous, current in zip(report["outcomes"], report["outcomes"][1:], strict=False):
        if previous["phase"] != current["phase"]:
            # The first scored action of a new phase must not carry a teacher.
            assert previous["next_teacher"] is None
    for stage in report["stages"]:
        rows = [row for row in report["outcomes"] if row["phase"] == stage["phase"]]
        assert stage["executed_transitions"] == len(rows)
        assert stage["correct_actions"] == sum(row["reward"] for row in rows)
        assert stage["corrective_lessons"] == sum(row["next_teacher"] is not None for row in rows)
        assert stage["free_answer_sweeps"] == sum(row["free_answer"]["steps"] for row in rows)
        if stage["phase"] in {"unchanged_environment", "changed_environment", "continued_use"}:
            assert stage["corrective_lessons"] == 0
            # No teacher does not mean free of reward eligibility work.
            assert sum(row["step_settlement_work"]["nudged_sweeps"] for row in rows) > 0


PAGES = [
    "README.md",
    "docs/start.md",
    "docs/assembly.md",
    "docs/life.md",
    "docs/world-model.md",
    "docs/teach.md",
    "docs/reward.md",
    "docs/memory.md",
    "docs/senses.md",
    "docs/speech.md",
    "docs/space.md",
    "docs/tune.md",
    "docs/grow.md",
    "docs/modules.md",
    "docs/evaluate.md",
    "docs/anatomy.md",
    "docs/settling.md",
    "docs/api.md",
    "docs/backends.md",
    "docs/tutorials/minimal-techno.md",
    "benchmarks/instruments/README.md",
]


@pytest.mark.parametrize("page", PAGES)
def test_introductory_python_snippets(page, tmp_path, monkeypatch):
    if page in REQUIRES:
        pytest.importorskip(REQUIRES[page])
    monkeypatch.chdir(tmp_path)
    if page in INSTRUMENTS:
        monkeypatch.syspath_prepend(str(ROOT / "benchmarks/instruments"))
    blocks = snippets(page)
    assert blocks, f"{page} has no runnable python block; drop it from PAGES"
    # a reader runs the page as a script of their own; ``__file__`` names it
    script = tmp_path / "documentation_example.py"
    script.write_text("\n\n".join(blocks), encoding="utf-8")
    namespace = {"__name__": "documentation_example", "__file__": str(script)}
    for index, code in enumerate(blocks):
        exec(compile(code, f"{page}:python-block-{index + 1}", "exec"), namespace)
    if page == "README.md":
        assert namespace["brain"].last_arousal is not None


def test_api_signatures_match_the_public_calls():
    """Check parameter order, defaults and keyword-only arguments without running the prose."""
    import cadence as cd
    from cadence.blocks import block_contrast
    from cadence.space.map import Map
    from cadence.space.physics import Physics
    from cadence.stream import Message, Recall

    page = (ROOT / "docs/api.md").read_text(encoding="utf-8")

    def parameters(text):
        return ast.unparse(ast.parse(f"def documented({text}): pass").body[0].args)

    def check(call, text):
        actual = inspect.signature(call)
        params = [param.replace(annotation=inspect.Parameter.empty)
                  for param in actual.parameters.values() if param.name != "self"]
        signature = inspect.Signature(params)
        assert parameters(text) == parameters(str(signature)[1:-1]), call.__qualname__

    for call in (cd.Brain, Message, Recall, cd.SynapticMemory, Map, Physics,
                 cd.LearnerConfig, cd.ActorCriticConfig, block_contrast):
        match = re.search(rf"^{call.__name__}\((.*?)\)(?: -> [^\n]+)?$", page, re.M | re.S)
        assert match, call.__name__
        check(call, match[1])

    for owner, start, end in [
        (cd.Brain, "### Methods", "### Attributes"),
        (Recall, 'Recall(connectome,', 'FastSynapses(pre,'),
        (Map, "## The map of things", "### Learned physics"),
        (cd.Learner, "| `Learner` member", "Construction refuses duplicate"),
    ]:
        section = page.split(start, 1)[1].split(end, 1)[0]
        methods = re.findall(r"^\| ([^|]+)\|", section, re.M)
        calls = re.findall(r"`(?:\w+\.)?(\w+)\((.*?)\)(?: -> [^`]+)?`", "\n".join(methods))
        assert calls, owner.__name__
        for name, text in calls:
            if name != "deepcopy":
                check(getattr(owner, name), text)


def test_every_guide_opens_with_its_title():
    """A guide's first line is its heading: a merge can leave a stray line in front of it."""
    for page in sorted((ROOT / "docs").glob("*.md")):
        assert page.read_text(encoding="utf-8").startswith("# "), page.name


def test_every_python_block_is_run_or_marked_illustrative():
    """A new page with python blocks must join PAGES, or mark each block ``<!-- not-run -->``."""
    covered = set(PAGES)
    unrun = [
        page.relative_to(ROOT).as_posix()
        for page in sorted((ROOT / "docs").rglob("*.md"))
        if snippets(page.relative_to(ROOT).as_posix())
        and page.relative_to(ROOT).as_posix() not in covered
    ]
    assert not unrun, f"python blocks never executed: {unrun}"


def test_tracked_markdown_file_links_resolve():
    if not (ROOT / ".git").exists():
        pytest.skip("the full inventory belongs to the Git checkout")
    import subprocess

    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    missing = []
    for name in names:
        if not name.lower().endswith(".md"):
            continue
        page = ROOT / name
        prose = re.sub(r"^`{3,}[^\n]*\n.*?^`{3,}[^\n]*", "", page.read_text(encoding="utf-8"),
                       flags=re.MULTILINE | re.DOTALL)
        for link in re.findall(r"\[[^\]\n]*\]\(([^\s)]+)\)", prose):
            target = unquote(link.partition("#")[0])
            if target and ":" not in target and "$" not in target and not (page.parent / target).exists():
                missing.append(f"{name}: {target}")
    assert not missing, "\n".join(missing)


def test_local_documentation_links_resolve():
    problems = []
    checkout = (ROOT / ".git").exists()
    for page in [
        ROOT / "README.md",
        ROOT / "MANIFESTO.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").rglob("*.md")),
    ]:
        content = page.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]\n]*\]\(([^\s)]+)\)", content):
            if target.startswith(GITHUB_MAIN):
                if not checkout:  # these files are linked online and may be absent from the sdist
                    continue
                base = ROOT
            elif re.match(r"[a-z]+:", target):
                continue
            else:
                base = page.parent
            path, _, anchor = unquote(target.removeprefix(GITHUB_MAIN)).partition("#")
            destination = (base / path).resolve() if path else page
            if not destination.exists():
                problems.append(f"{page.name}: missing {target}")
            elif anchor and destination.suffix == ".md":
                content = destination.read_text(encoding="utf-8")
                headings = re.findall(r"^#+\s+(.+)$", content, re.M)
                slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
                if anchor not in slugs and f'id="{anchor}"' not in content:
                    problems.append(f"{page.name}: missing anchor {target}")
    assert not problems, "\n".join(problems)


def test_minimal_install_ci_covers_the_numpy_guides():
    """Run every guide that requires only an installed wheel, including new guides."""
    workflow = ROOT / ".github/workflows/ci.yml"
    if not workflow.exists():
        pytest.skip("CI workflows are not included in the source distribution")
    minimal = workflow.read_text(encoding="utf-8").split("  previous-release:", 1)[0]
    pages = set(re.findall(r'"(README\.md|docs/[^"\n]+\.md)"', minimal))
    assert pages == set(PAGES) - REQUIRES.keys() - INSTRUMENTS
