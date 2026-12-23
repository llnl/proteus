import resource
import subprocess
import sys

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
result = subprocess.run(
    [sys.argv[1], sys.argv[2], "17"], capture_output=True, text=True
)
output = result.stdout + result.stderr
if result.returncode == 0 or sys.argv[3] not in output:
    print(output)
    raise SystemExit("expected failure containing: " + sys.argv[3])
