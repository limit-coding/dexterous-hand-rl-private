"""Read progress independently of the trainer, including process lock ownership."""
from pathlib import Path
import fcntl
import json

root=Path(__file__).resolve().parent
run=root/'run'
def running(role):
    with (root/(role+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
with (run/'metrics.jsonl').open('rb') as stream:
    stream.seek(max(0,(run/'metrics.jsonl').stat().st_size-8192))
    lines=stream.read().splitlines()
latest=next((json.loads(line) for line in reversed(lines) if line.startswith(b'{') and line.endswith(b'}')), {})
results=[json.loads(p.read_text()) for p in sorted(run.glob('actor-*.json'))]
print(json.dumps(dict(train=running('train'),assess=running('assess'),metrics=latest,results=results,
                      verified=(run/'VERIFIED.json').exists())))
