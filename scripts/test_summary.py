"""Print a short summary of a Unity Test Framework result file. Exits 1 unless at least one test ran and none failed. A test may skip itself, and then says why."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    sys.exit("no test results were written: the tests did not run")

cases = list(ET.parse(path).getroot().iter("test-case"))
passed = [c for c in cases if c.get("result") == "Passed"]
skipped = [c for c in cases if c.get("result") == "Skipped"]
failed = [c for c in cases if c not in passed and c not in skipped]
for case in cases:
    output = (case.findtext("output") or "").strip()
    for line in output.splitlines():
        if line.startswith("MANOEUVRE") or line.startswith("MEASURED"):
            print("  " + line)
for case in skipped + failed:
    message = (case.findtext("failure/message") or case.findtext("reason/message") or "").strip()
    print(f"  {case.get('result').upper()} {case.get('fullname')}\n    " + message.replace("\n", "\n    ")[:1500])
print(f"tests: {len(passed)} passed, {len(failed)} failed" + (f", {len(skipped)} skipped" if skipped else ""))
sys.exit(0 if passed and not failed else 1)
