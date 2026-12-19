"""Assemble the official Phase 1 / Phase 2 / Phase 3 submission folders and zip.

Official structure (Phase 2 & 3 submission document, section 5):
  Phase 1: Project Description and Team Information
  Phase 2: Source Code, Implementation Report, Experimental Results, Demonstration
  Phase 3: Final Project Implementation, Final Report, and Remaining Deliverables

The Phase 2 ``source_code/`` folder is a complete runnable copy mirroring the
repository layout (including raw data, Phase 3 scripts/configs and the
artifacts the final pipeline reads), so the package runs as delivered.
Screening/ablation checkpoint binaries are excluded from the Phase 3
artifacts copy (their configs, logs, CSVs and results are kept); the final
checkpoints are included in full. Relative Markdown links inside the package
are repaired to resolve within the package, or de-linked when their target is
not part of the package.

Usage:
    python scripts/phase3/build_submission.py --output submission_package
    python scripts/phase3/build_submission.py --output submission_package \
        --phase1-report path/to/Adaptive_Energy_Management_Phase_1_Report.pdf
"""
import argparse
import os
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".pytest_cache")


def copy_tree(source, destination, exclude=None):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        print(f"WARNING: missing {source}, skipped")
        return
    if exclude is None:
        shutil.copytree(source, destination, ignore=IGNORE, dirs_exist_ok=True)
        return
    for path in source.rglob("*"):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_file() and not exclude(path.relative_to(source)):
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def copy_file(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        print(f"WARNING: missing {source}, skipped")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def is_screening_checkpoint(relative):
    """Screening/ablation .pt binaries: excluded from the package (results kept)."""
    parts = relative.parts
    return relative.suffix == ".pt" and any(
        part.startswith(("mappo_screen", "mappo_confirm", "ablation")) for part in parts)


SOURCE_CODE_README = """# Adaptive Energy Management — runnable source code

This folder is a complete, runnable copy of the project mirroring the
repository layout, included so the submission package runs as delivered.
Start with [HOW_TO_RUN_FROM_PACKAGE.md](HOW_TO_RUN_FROM_PACKAGE.md): it gives
the exact setup, test (144 tests), final-pipeline and demo commands.

Layout: `src/` (simulator, agents, MAPPO and Independent Double DQN, Phase 3
pipeline), `configs/` (including `configs/phase3/mappo_improved.yaml`, the
final model configuration), `scripts/person2/` and `scripts/phase3/`,
`tests/`, `data/raw/` (OPSD, Ember and SMARD raw files with checksums) and
`data/processed/`, plus the `artifacts/` the pipeline reads — Phase 2 final
optimization results, the original checkpoints (historical baseline) and
`artifacts/phase3/final_checkpoints/` (the 5 improved MAPPO final models and
Double DQN seeds 59/71).

The improved MAPPO is the final, default model (99.6% of synthetic
evening-outage demand served on held-out data, 1.04 kWh unmet, 5 seeds); the
original MAPPO (45.9% served) is preserved only as a historical baseline.
Six numbered presentation notebooks covering the whole project (01 data/simulator, 02 state/reward/agents, 03 MAPPO, 04 Double DQN, 05 multi-agent final model, 06 evaluation/XAI, with executed outputs and live building/training) are in `notebooks/`; install `requirements-notebooks.txt` to run them. Reports are in the neighbouring Phase 2 `implementation_report/` folder and
the Phase 3 folder of this package. Repository:
https://github.com/mohamedkhaled5543/adaptive-energy-management
(branch `phase3-final-completion`).
"""

PHASE3_PACKAGE_README = """# Phase 3 — Final Project Implementation, Final Report and Remaining Deliverables

Adaptive Energy Management for Renewable Energy Systems (Topic 12): two
cooperative RL agents (Battery and Grid) manage a residential solar PV
battery and grid connection, balancing electricity bills, import emissions,
battery wear and reliable supply, using only information available before
each hourly decision.

**Final model:** the improved MAPPO (separate actor/critic optimizers,
selected on validation data only) serves 99.6% of synthetic evening-outage
demand on held-out data (1.04 kWh unmet, 5 seeds), versus 90.3% for
Independent Double DQN and 45.9% for the original MAPPO, which is preserved
only as a historical baseline.

## Contents of this folder

- `final_implementation/` — Phase 3 code, scripts, tests and presentation notebooks (`notebooks/`, executed outputs included), plus
  [HOW_TO_RUN_FROM_PACKAGE.md](final_implementation/HOW_TO_RUN_FROM_PACKAGE.md).
  The complete runnable copy of the whole project is in the Phase 2 folder
  under `source_code/`; see that guide for exact commands.
- `final_report/` — [final report](final_report/FINAL_REPORT.md) (also as
  PDF), [improvement report](final_report/improvement/IMPROVEMENT_REPORT.md),
  experiment protocol, traceability matrix, audit and reproducibility guide.
- `deliverables/` — robustness (24 scenarios plus base), ablation, XAI and
  generalization results and the interactive demo dashboard under
  `artifacts_phase3/`; the 7 final checkpoints under `final_checkpoints/`;
  the original Phase 2 checkpoints under
  `original_checkpoints_historical_baseline/`. Screening/ablation checkpoint
  binaries are excluded from the package (configs, logs, CSVs and results
  are kept); nothing needed to run or verify the final system is excluded.

Repository: https://github.com/mohamedkhaled5543/adaptive-energy-management
(branch `phase3-final-completion`).
"""

TEAM_TEMPLATE = """# Team Information — TO COMPLETE BEFORE SUBMISSION

Project: Adaptive Energy Management for Renewable Energy Systems (Topic 12)
Official description: Investigate intelligent energy-storage and allocation strategies
that reduce operational costs and emissions while maintaining reliability under
changing energy conditions.

| # | Student name | Student ID | Section | Main contribution |
| --- | --- | --- | --- | --- |
| 1 |  |  |  |  |
| 2 |  |  |  |  |
| 3 |  |  |  |  |
| 4 |  |  |  |  |
| 5 |  |  |  |  |
| 6 |  |  |  |  |

Repository: https://github.com/mohamedkhaled5543/adaptive-energy-management
"""

LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def repair_package_links(output):
    """Make every relative Markdown link in the package resolve inside it.

    A broken link is re-pointed at the unique package file with the same
    name when one exists; otherwise it is de-linked to plain text so the
    package contains no broken links.
    """
    by_name = {}
    for path in output.rglob("*"):
        if path.is_file():
            by_name.setdefault(path.name, []).append(path)
    repaired = delinked = 0
    for md in output.rglob("*.md"):
        text = md.read_text(encoding="utf-8", errors="replace")

        def fix(match):
            nonlocal repaired, delinked
            bang, label, target = match.groups()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                return match.group(0)
            path_part, _, anchor = target.partition("#")
            if not path_part:
                return match.group(0)
            if (md.parent / path_part).resolve().exists() and \
                    str((md.parent / path_part).resolve()).startswith(str(output.resolve())):
                return match.group(0)
            candidates = by_name.get(Path(path_part).name, [])
            if len(candidates) == 1:
                relative = os.path.relpath(candidates[0], md.parent)
                repaired += 1
                suffix = f"#{anchor}" if anchor else ""
                return f"{bang}[{label}]({relative}{suffix})"
            delinked += 1
            return label if label else Path(path_part).name

        new_text = LINK_RE.sub(fix, text)
        if new_text != text:
            md.write_text(new_text, encoding="utf-8")
    print(f"Package links: {repaired} re-pointed inside package, {delinked} de-linked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission_package")
    parser.add_argument("--phase1-report", type=Path,
                        help="Phase 1 report PDF to include in the Phase 1 folder")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        parser.error(f"{output} already exists; choose a fresh --output directory")
    phase1 = output / "Phase 1 - Project Description and Team Information"
    phase2 = output / "Phase 2 - Source Code, Report, Results and Demonstration"
    phase3 = output / "Phase 3 - Final Implementation, Final Report and Deliverables"
    for folder in (phase1, phase2, phase3):
        folder.mkdir(parents=True)

    # Phase 1
    phase1_report = args.phase1_report or (ROOT / "phase-1/Adaptive_Energy_Management_Phase_1_Report.pdf")
    copy_file(phase1_report, phase1 / "Adaptive_Energy_Management_Phase_1_Report.pdf")
    copy_tree(ROOT / "reports/person1", phase1 / "person1_reports")
    copy_file(ROOT / "docs/00_project_plan.md", phase1 / "00_project_plan.md")
    team_info = ROOT / "phase-1/TEAM_INFORMATION.md"
    if team_info.exists():
        copy_file(team_info, phase1 / "TEAM_INFORMATION.md")
    else:
        (phase1 / "TEAM_INFORMATION.md").write_text(TEAM_TEMPLATE, encoding="utf-8")

    # Phase 2 — source_code is a complete runnable copy mirroring the repo layout
    source_code = phase2 / "source_code"
    for name in ("src", "configs", "tests"):
        copy_tree(ROOT / name, source_code / name)
    copy_tree(ROOT / "scripts/person2", source_code / "scripts/person2")
    copy_tree(ROOT / "scripts/phase3", source_code / "scripts/phase3")
    for name in ("requirements.txt", "requirements-rl.txt", "requirements-phase3.txt",
                 "pyproject.toml", "LICENSE"):
        copy_file(ROOT / name, source_code / name)
    copy_tree(ROOT / "data/raw", source_code / "data/raw")
    copy_tree(ROOT / "data/processed", source_code / "data/processed")
    copy_tree(ROOT / "artifacts/person2/final_optimization",
              source_code / "artifacts/person2/final_optimization")
    copy_tree(ROOT / "artifacts/person2/gui_handoff",
              source_code / "artifacts/person2/gui_handoff")
    copy_tree(ROOT / "artifacts/phase3/final_checkpoints",
              source_code / "artifacts/phase3/final_checkpoints")
    (source_code / "README.md").write_text(SOURCE_CODE_README, encoding="utf-8")
    copy_file(ROOT / "reports/phase3/HOW_TO_RUN_FROM_PACKAGE.md",
              source_code / "HOW_TO_RUN_FROM_PACKAGE.md")
    copy_tree(ROOT / "notebooks", source_code / "notebooks")
    copy_file(ROOT / "requirements-notebooks.txt", source_code / "requirements-notebooks.txt")
    for name in ("PHASE2_FINAL_REPORT.md", "PHASE2_RESULTS.md", "PHASE2_REPRODUCIBILITY.md",
                 "PHASE2_LIMITATIONS.md", "xai_report.md"):
        copy_file(ROOT / "reports/person2" / name, phase2 / "implementation_report" / name)
    copy_tree(ROOT / "artifacts/person2/final_optimization", phase2 / "experimental_results/final_optimization")
    copy_tree(ROOT / "artifacts/person2/gui_handoff/checkpoints", phase2 / "demonstration/checkpoints")
    copy_file(ROOT / "artifacts/person2/gui_handoff/CHECKPOINT_MANIFEST.csv",
              phase2 / "demonstration/CHECKPOINT_MANIFEST.csv")
    copy_file(ROOT / "reports/phase3/REPRODUCIBILITY_AND_DEMO.md", phase2 / "demonstration/DEMO_GUIDE.md")

    # Phase 3
    copy_tree(ROOT / "src/aem/phase3", phase3 / "final_implementation/src/aem/phase3")
    copy_tree(ROOT / "scripts/phase3", phase3 / "final_implementation/scripts/phase3")
    copy_tree(ROOT / "tests/phase3", phase3 / "final_implementation/tests/phase3")
    copy_file(ROOT / "reports/phase3/HOW_TO_RUN_FROM_PACKAGE.md",
              phase3 / "final_implementation/HOW_TO_RUN_FROM_PACKAGE.md")
    copy_tree(ROOT / "notebooks", phase3 / "final_implementation/notebooks")
    copy_tree(ROOT / "reports/phase3", phase3 / "final_report")
    copy_file(ROOT / "reports/INDEX.md", phase3 / "final_report/REPORTS_INDEX.md")
    copy_tree(ROOT / "artifacts/phase3", phase3 / "deliverables/artifacts_phase3",
              exclude=is_screening_checkpoint)
    copy_tree(ROOT / "artifacts/phase3/final_checkpoints", phase3 / "deliverables/final_checkpoints")
    copy_tree(ROOT / "artifacts/person2/gui_handoff/checkpoints", phase3 / "deliverables/original_checkpoints_historical_baseline")
    (phase3 / "README.md").write_text(PHASE3_PACKAGE_README, encoding="utf-8")

    repair_package_links(output)

    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(output.parent))
    files = [p for p in output.rglob("*") if p.is_file()]
    size_mb = sum(p.stat().st_size for p in files) / 1e6
    print(f"Submission package: {output} ({len(files)} files, {size_mb:.1f} MB)")
    print(f"Zip archive: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    print("Remember: upload the three folders to")
    print("Google Drive with viewing permissions, and submit the single Drive link.")


if __name__ == "__main__":
    main()
