"""Run follow-up lanes that found no AWS capacity on RunPod Secure Cloud: launch | test | status | delete.

Pods are self-contained like the AWS boxes: code and adapters via presigned S3 URLs, results uploaded every 5 min.
Auto-stop (not delete), three ways: when the lane ends, after 45 min with no GPU job, and RunPod's own `stopAfter`.
"""

from __future__ import annotations

import argparse
import base64
import json
import tomllib
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aws as cloud

STATE = cloud.STATE.parent / "runpod_state.json"
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
IMAGE = "runpod/base:1.0.3-ubuntu2404"

STOP = """stop_pod() {
  for _ in 1 2 3 4 5; do
    curl -s -m 30 https://api.runpod.io/graphql -H 'content-type: application/json' -H "authorization: Bearer $RUNPOD_API_KEY" \\
      -d "{\\"query\\":\\"mutation { podStop(input:{podId:\\\\\\"$RUNPOD_POD_ID\\\\\\"}) { id desiredStatus } }\\"}" >> /workspace/stop.log
    sleep 20; runpodctl pod stop $RUNPOD_POD_ID >> /workspace/stop.log 2>&1; runpodctl stop pod $RUNPOD_POD_ID >> /workspace/stop.log 2>&1; sleep 20
  done
}
"""

BOOT = """#!/bin/bash
export HOME=/workspace HF_HOME=/root/hf UV_CACHE_DIR=/root/uv UV_LINK_MODE=copy DEBIAN_FRONTEND=noninteractive
cd /workspace; [ -f FINISHED ] && exit   # pod restarted later by hand: leave it alone
@STOP@
( N=0; while sleep 300; do
    M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "${M:-0}" -gt 2000 ]; then N=0; else N=$((N+5)); fi
    [ $N -ge 45 ] && { touch FINISHED; stop_pod; }
  done ) &
cat > optc_env <<'W'
@ENV@
W
chmod 600 optc_env; source optc_env
mkdir -p inkling-loop/logs inkling-loop/done; cd inkling-loop
command -v tar curl > /dev/null || (apt-get update && apt-get install -y curl tar)
[ -d hcot_loop ] || curl -sf --retry 8 --retry-all-errors "$GET_code" | tar xz --no-same-owner
if [ -f .venv/ok ] || { rm -rf .venv; bash scripts/followup/setup.sh > logs/setup.log 2>&1 && touch .venv/ok; }; then
  TODO=; for J in @JOBS@; do [ -f done/${J%:*} ] || TODO="$TODO $J"; done
  bash scripts/followup/jobs.sh $TODO
else echo SETUP_FAILED >> logs/lane.log; tar czf /tmp/res.tgz logs && curl -sf -T /tmp/res.tgz "$PUT_results"; fi
touch /workspace/FINISHED; sleep 60; stop_pod
"""


def gql(query: str, variables: dict | None = None) -> dict:
    key = tomllib.loads((Path.home() / ".runpod" / "config.toml").read_text())["apikey"]
    req = urllib.request.Request("https://api.runpod.io/graphql", json.dumps(dict(query=query, variables=variables or {})).encode(),
                                 {"content-type": "application/json", "authorization": f"Bearer {key}", "user-agent": "curl/8"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()[:500]) from None
    if r.get("errors"):
        raise RuntimeError(json.dumps(r["errors"])[:500])
    return r["data"]


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def deploy(name: str, gpu: str, script: str, hours: float, disk: int, volume: int, cuda: list[str] | None = None) -> dict:
    inp = dict(
        cloudType="SECURE", gpuCount=1, gpuTypeId=gpu, name=name, imageName=IMAGE, containerDiskInGb=disk, volumeInGb=volume,
        volumeMountPath="/workspace", ports="22/tcp", startSsh=True, supportPublicIp=True, minVcpuCount=4, minMemoryInGb=30,
        stopAfter=(datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        dockerArgs="bash -c 'echo $OPTC_BOOT | base64 -d > /optc_boot.sh; (bash /optc_boot.sh > /workspace/boot.log 2>&1 &); exec /start.sh'",
        env=[dict(key="OPTC_BOOT", value=base64.b64encode(script.encode()).decode())],
    )
    if cuda:
        inp["allowedCudaVersions"] = cuda
    q = "mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }"
    pod = gql(q, dict(input=inp))["podFindAndDeployOnDemand"]
    if not pod:
        raise RuntimeError("no capacity")
    st = load()
    st[name] = pod
    STATE.write_text(json.dumps(st, indent=1))
    print(name, pod, flush=True)
    return pod


def launch(only: list[int]):
    import boto3
    from botocore.config import Config

    aws_state = json.loads(cloud.STATE.read_text())
    lanes, end = cloud.plan(10)
    taken = {b["i"] for b in aws_state["boxes"]} | set(aws_state.get("external", []))
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version="s3v4"))

    def url(op: str, key: str) -> str:
        return s3.generate_presigned_url(f"{op}_object", Params=dict(Bucket=aws_state["bucket"], Key=key), ExpiresIn=48 * 3600)

    for i in only:
        assert i not in taken, f"lane {i} already has a box"
        assert not any(j.startswith("var_s") for j in lanes[i])
        env = {"GET_code": url("get", "code.tgz"), "PUT_results": url("put", f"results/box{i}.tgz")}
        env |= {f"GET_var_s{s}": url("get", f"adapters/var_s{s}.tgz") for s in range(5)}
        script = BOOT.replace("@STOP@", STOP).replace("@JOBS@", cloud.lane_args(lanes[i])).replace("@ENV@", "\n".join(f"export {k}='{v}'" for k, v in env.items()))
        deploy(f"{cloud.TAG}-{i}", GPU, script, cloud.cap_hours(lanes[i], end[i]), disk=60, volume=40, cuda=["13.0", "13.1", "13.2", "13.3"])
        aws_state.setdefault("external", []).append(i)  # aws.py retry must not launch this lane again
        cloud.save(aws_state)


def status():
    live = {p["id"]: p for p in gql("{ myself { pods { id name desiredStatus costPerHr runtime { uptimeInSeconds ports { ip publicPort privatePort } } } } }")["myself"]["pods"]}
    for name, p in load().items():
        q = live.get(p["id"])
        rt = (q or {}).get("runtime") or {}
        ssh = next((f"{x['ip']}:{x['publicPort']}" for x in rt.get("ports") or [] if x["privatePort"] == 22), "-")
        print(name, p["id"], q["desiredStatus"] if q else "GONE", f"${p['costPerHr']}/hr", f"up {rt.get('uptimeInSeconds', 0) // 60}m", ssh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "test", "status", "delete"])
    ap.add_argument("--lanes", nargs="*", type=int, default=[])
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    else:
        assert a.yes, f"{a.cmd} needs --yes"
        if a.cmd == "launch":
            launch(a.lanes)
        elif a.cmd == "test":  # cheap pod that should stop itself within ~2 minutes
            deploy(f"{cloud.TAG}-stoptest", "NVIDIA RTX A4000", "#!/bin/bash\n" + STOP + "echo hi > /workspace/x; sleep 20; stop_pod\n", 0.5, 10, 1)
        else:  # only pods recorded in runpod_state.json
            for name, p in load().items():
                gql(f'mutation {{ podTerminate(input:{{podId:"{p["id"]}"}}) }}')
                print("deleted", name)
            STATE.unlink()
