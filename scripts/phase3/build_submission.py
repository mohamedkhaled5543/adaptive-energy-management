"""Assemble the official Phase 1 / Phase 2 / Phase 3 submission folders and zip.

Official structure (Phase 2 & 3 submission document, section 5):
  Phase 1: Project Description and Team Information
  Phase 2: Source Code, Implementation Report, Experimental Results, Demonstration
  Phase 3: Final Project Implementation, Final Report, and Remaining Deliverables

Usage:
    python scripts/phase3/build_submission.py --output submission_package
    python scripts/phase3/build_submission.py --output submission_package \
        --phase1-report path/to/Adaptive_Energy_Management_Phase_1_Report.pdf
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".pytest_cache")


def copy_tree(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        print(f"WARNING: missing {source}, skipped")
        return
    shutil.copytree(source, destination, ignore=IGNORE, dirs_exist_ok=True)


def copy_file(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.exists():
        print(f"WARNING: missing {source}, skipped")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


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

    # Phase 2
    for name in ("src", "configs", "tests"):
        copy_tree(ROOT / name, phase2 / "source_code" / name)
    copy_tree(ROOT / "scripts/person2", phase2 / "source_code/scripts/person2")
    for name in ("README.md", "requirements.txt", "requirements-rl.txt", "pyproject.toml", "LICENSE"):
        copy_file(ROOT / name, phase2 / "source_code" / name)
    copy_tree(ROOT / "data/processed", phase2 / "source_code/data/processed")
    copy_file(ROOT / "data/raw/SOURCES.md", phase2 / "source_code/data/raw/SOURCES.md")
    copy_file(ROOT / "data/raw/SHA256SUMS", phase2 / "source_code/data/raw/SHA256SUMS")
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
    copy_tree(ROOT / "reports/phase3", phase3 / "final_report")
    copy_file(ROOT / "reports/INDEX.md", phase3 / "final_report/REPORTS_INDEX.md")
    copy_tree(ROOT / "artifacts/phase3", phase3 / "deliverables/artifacts_phase3")
    copy_tree(ROOT / "artifacts/phase3/final_checkpoints", phase3 / "deliverables/final_checkpoints")
    copy_tree(ROOT / "artifacts/person2/gui_handoff/checkpoints", phase3 / "deliverables/original_checkpoints_historical_baseline")
    copy_file(ROOT / "README.md", phase3 / "README.md")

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
