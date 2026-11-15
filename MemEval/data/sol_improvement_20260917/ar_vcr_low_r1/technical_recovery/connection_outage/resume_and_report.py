import json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
folder=Path(sys.argv[1])
plan=json.loads((folder/"plan.json").read_text())
r=subprocess.run(plan["runner_command"])
status={"finished_at":datetime.now(timezone.utc).isoformat(),"runner_exit_code":r.returncode}
if r.returncode==0:
    q=subprocess.run(plan["report_command"])
    status["report_exit_code"]=q.returncode
(folder/"completion.json").write_text(json.dumps(status,indent=2)+"\n")
sys.exit(r.returncode or status.get("report_exit_code",0))
