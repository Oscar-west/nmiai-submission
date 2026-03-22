"""Create submission zip from the submission/ directory."""
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = BASE_DIR / "submission"
OUTPUT_ZIP = BASE_DIR / "submission.zip"


def create_zip():
    if not (SUBMISSION_DIR / "run.py").exists():
        print("ERROR: submission/run.py not found!")
        return

    weight_files = list(SUBMISSION_DIR.glob("best*.pt"))
    if not weight_files:
        print("WARNING: No best*.pt files found - have you copied model weights?")
    else:
        total_weight_mb = sum(f.stat().st_size for f in weight_files) / 1024 / 1024
        print(f"Found {len(weight_files)} weight file(s) ({total_weight_mb:.1f} MB total)")
        if total_weight_mb > 420:
            print("ERROR: Total weight size exceeds 420 MB limit!")
            return
        if len(weight_files) > 3:
            print("ERROR: Max 3 weight files allowed!")
            return

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(SUBMISSION_DIR.rglob("*")):
            if file.is_file():
                arcname = file.relative_to(SUBMISSION_DIR)
                zf.write(file, arcname)
                size_mb = file.stat().st_size / 1024 / 1024
                print(f"  Added: {arcname} ({size_mb:.1f} MB)")

    zip_size = OUTPUT_ZIP.stat().st_size / 1024 / 1024
    print(f"\nCreated {OUTPUT_ZIP} ({zip_size:.1f} MB)")

    # Verify structure
    print("\nZip contents:")
    with zipfile.ZipFile(OUTPUT_ZIP, "r") as zf:
        for info in zf.infolist():
            print(f"  {info.filename} ({info.file_size / 1024 / 1024:.1f} MB)")

    # Check run.py is at root
    with zipfile.ZipFile(OUTPUT_ZIP, "r") as zf:
        names = zf.namelist()
        if "run.py" in names:
            print("\nOK: run.py is at the zip root")
        else:
            print("\nERROR: run.py is NOT at the zip root!")


if __name__ == "__main__":
    create_zip()
