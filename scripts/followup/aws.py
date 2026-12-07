"""Run the follow-up experiments on AWS: plan | launch | retry | sync | teardown.

  python scripts/followup/aws.py plan --boxes 10
  python scripts/followup/aws.py launch --boxes 10 --yes    # spends money; boxes then run and stop by themselves
  python scripts/followup/aws.py sync                       # pull results from S3, show status
  python scripts/followup/aws.py teardown --yes             # final pull, then delete this run's boxes + bucket
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import subprocess
import tarfile
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".optc" / "optc_state.json"
RATE, SETUP_H, TAG = 3.363, 0.35, "inkling-optc"
REGIONS = {"us-east-1": 6, "us-east-2": 4, "us-west-2": 4}  # 8-vCPU boxes allowed by current G quota
TYPES = {"g7e.2xlarge": 1, "g7e.4xlarge": 2}  # same GPU; quota units of 8 vCPU; tried in this order
AMI = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*"

# name: (estimated hours, dependency)
JOBS = {"smoke": (0.25, None)}
JOBS |= {f"var_s{s}": (0.4, None) for s in range(5)}
JOBS |= {f"p4_s{s}_p5": (4.0, f"var_s{s}") for s in (0, 1)} | {"p4_base_p5": (4.0, None)}
JOBS |= {f"p4_s{s}_p1": (2.0, f"var_s{s}") for s in (0, 1)}
JOBS |= {f"loc_s{s}": (0.9, f"var_s{s}") for s in range(3)} | {"gsm": (1.3, "var_s0")}
JOBS |= {f"nlq_s{s}": (0.95, None) for s in range(3)}
JOBS |= {f"g0v_s{s}": (0.6, None) for s in range(5)} | {f"gt_s{s}": (0.25, f"var_s{s}") for s in range(5)}
JOBS |= {f"L2var_s{s}": (2.3, None) for s in (1, 2)} | {f"L2p1_s{s}": (1.4, None) for s in (0, 1)}
JOBS |= {f"L3{a}_s{s}": (0.8, None) for a in ("var", "p1") for s in range(3)}


def plan(n: int):
    """Longest-remaining-path list scheduling. Jobs start only after deps finish, so no lane can deadlock."""
    tail = {j: h + max([JOBS[k][0] for k in JOBS if JOBS[k][1] == j], default=0) for j, (h, _) in JOBS.items()}
    lanes, done, todo = [["smoke"]] + [[] for _ in range(n - 1)], {"smoke": JOBS["smoke"][0]}, set(JOBS) - {"smoke"}
    free = [(JOBS["smoke"][0] if i == 0 else 0.0, i) for i in range(n)]
    heapq.heapify(free)
    end = [0.0] * n
    while todo:
        t, i = heapq.heappop(free)
        ready = [j for j in todo if JOBS[j][1] is None or done.get(JOBS[j][1], 1e9) <= t + 1e-9]
        if not ready:
            heapq.heappush(free, (min(v for v in done.values() if v > t + 1e-9), i))
            continue
        j = max(ready, key=lambda k: (k.startswith("var_s"), tail[k], k))  # shared adapters first: late ones stall other boxes
        todo.remove(j)
        lanes[i].append(j)
        done[j] = end[i] = t + JOBS[j][0]
        heapq.heappush(free, (done[j], i))
    return lanes, end


def show(n: int):
    lanes, end = plan(n)
    for i, (l, e) in enumerate(zip(lanes, end)):
        print(f"box{i:<2d} {e:4.1f}h (hard stop {cap_hours(l, e)}h)  {' '.join(l)}")
    gpu = sum(end) + n * (SETUP_H + 0.25)
    print(f"{n} boxes: wall ~{max(end) + SETUP_H:.1f}h, ~{gpu:.0f} GPU-h, ~${gpu * RATE:.0f}; absolute max ${sum(cap_hours(l, e) for l, e in zip(lanes, end)) * RATE:.0f}")
    return lanes


def aws(region: str, *args: str):
    r = subprocess.run(["aws", "ec2", *args, "--region", region, "--output", "json"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return json.loads(r.stdout) if r.stdout.strip() else {}


def save(st):
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))


def cap_hours(lane: list[str], end: float) -> float:
    """Hard per-box limit. P=5 Phase 4 is the one uncertain runtime, so it gets more room."""
    h = 1.2 * end + 1.5
    return round(max(8.0, h) if any(j.startswith("p4") and j.endswith("p5") for j in lane) else h, 1)


def lane_args(lane: list[str]) -> str:
    """JOB:TIMEOUT_MINUTES for jobs.sh."""
    return " ".join(f"{j}:{420 if j.endswith('p5') else max(60, int(JOBS[j][0] * 60 * 2))}" for j in lane)


def user_data(lane: list[str], cap: float, env: dict[str, str]) -> str:
    """Everything a box needs; no laptop connection required after launch. Every exit path powers off (= stop)."""
    jobs = lane_args(lane)
    envs = "\n".join(f"export {k}='{v}'" for k, v in env.items())
    return f"""#!/bin/bash
cat > /usr/local/bin/optc_watch <<'W'
#!/bin/bash
# Stop the box if it has been up past its cap, or the GPU has held no job for 45 min.
[ $(cut -d. -f1 /proc/uptime) -gt {int(cap * 3600)} ] && /sbin/shutdown -h now
M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "${{M:-0}}" -gt 2000 ]; then echo 0 > /run/optc_idle; exit; fi
N=$(( $(cat /run/optc_idle 2>/dev/null || echo 0) + 5 )); echo $N > /run/optc_idle
[ $N -ge 45 ] && /sbin/shutdown -h now
W
chmod +x /usr/local/bin/optc_watch
echo '*/5 * * * * root /usr/local/bin/optc_watch' > /etc/cron.d/optc
shutdown -h +{int(cap * 60)}
cat > /home/ubuntu/optc_env <<'W'
{envs}
W
chown ubuntu /home/ubuntu/optc_env; chmod 600 /home/ubuntu/optc_env
sudo -iu ubuntu bash <<'W'
source ~/optc_env
mkdir -p ~/inkling-loop/logs ~/inkling-loop/done && cd ~/inkling-loop
curl -sf --retry 8 --retry-all-errors "$GET_code" | tar xz
if bash scripts/followup/setup.sh > logs/setup.log 2>&1; then bash scripts/followup/jobs.sh {jobs}
else echo SETUP_FAILED >> logs/lane.log; tar czf /tmp/res.tgz logs && curl -sf -T /tmp/res.tgz "$PUT_results"; fi
W
shutdown -c; shutdown -h +3
"""


def launch(n: int):
    import boto3
    from botocore.config import Config

    assert not STATE.exists(), f"{STATE} exists: run teardown first"
    lanes = show(n)
    _, end = plan(n)
    my_ip = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=10).read().decode().strip()
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version="s3v4"))
    st = dict(boxes=[], sgs={}, bucket=f"{TAG}-{uuid.uuid4().hex[:12]}")
    save(st)
    s3.create_bucket(Bucket=st["bucket"])  # new buckets block all public access by default
    STATE.parent.mkdir(exist_ok=True)
    with tarfile.open(STATE.parent / "code.tgz", "w:gz") as t:
        for p in ("hcot_loop", "scripts", "pyproject.toml"):
            t.add(ROOT / p, arcname=p, filter=lambda x: None if "__pycache__" in x.name else x)
    s3.upload_file(str(STATE.parent / "code.tgz"), st["bucket"], "code.tgz")
    for r in REGIONS:
        vpc = aws(r, "describe-vpcs", "--filters", "Name=is-default,Values=true")["Vpcs"][0]["VpcId"]
        st["sgs"][r] = aws(r, "create-security-group", "--group-name", TAG, "--description", "temporary SSH for follow-up runs", "--vpc-id", vpc)["GroupId"]
        save(st)
        aws(r, "authorize-security-group-ingress", "--group-id", st["sgs"][r], "--protocol", "tcp", "--port", "22", "--cidr", f"{my_ip}/32")
    retry(n, 60)


def retry(n: int, minutes: float):
    """Keep trying every AZ for lanes that have no box yet (capacity comes and goes)."""
    import boto3
    from botocore.config import Config

    os.environ["AWS_MAX_ATTEMPTS"] = "1"  # we do our own retrying
    st = json.loads(STATE.read_text())
    lanes, end = plan(n)
    assert all(b["lane"] == lanes[b["i"]] for b in st["boxes"]), "plan changed since launch"
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version="s3v4"))

    def url(op: str, key: str) -> str:
        return s3.generate_presigned_url(f"{op}_object", Params=dict(Bucket=st["bucket"], Key=key), ExpiresIn=48 * 3600)

    def env_for(i: int, lane: list[str]) -> dict[str, str]:
        e = {"GET_code": url("get", "code.tgz"), "PUT_results": url("put", f"results/box{i}.tgz")}
        e |= {f"GET_var_s{s}": url("get", f"adapters/var_s{s}.tgz") for s in range(5)}
        return e | {f"PUT_{j}": url("put", f"adapters/{j}.tgz") for j in lane if j.startswith("var_s")}

    pools = []
    for r, cap in REGIONS.items():
        ami = max(aws(r, "describe-images", "--owners", "amazon", "--filters", f"Name=name,Values={AMI}")["Images"], key=lambda x: x["CreationDate"])["ImageId"]
        azs = [o["Location"] for o in aws(r, "describe-instance-type-offerings", "--location-type", "availability-zone", "--filters", "Name=instance-type,Values=g7e.2xlarge")["InstanceTypeOfferings"]]
        pools.append([r, cap - sum(TYPES[b.get("type", "g7e.2xlarge")] for b in st["boxes"] if b["region"] == r), ami, st["sgs"][r], azs])

    def start(i: int) -> bool:
        ud = STATE.parent / f"ud{i}.sh"
        ud.write_text(user_data(lanes[i], cap_hours(lanes[i], end[i]), env_for(i, lanes[i])), encoding="utf-8", newline="\n")
        for kind, pool in [(k, p) for k in TYPES for p in pools]:
            r, cap, ami, sg, azs = pool
            for az in azs if cap >= TYPES[kind] else []:
                try:
                    out = aws(r, "run-instances", "--image-id", ami, "--instance-type", kind, "--key-name", "gdn", "--count", "1",
                              "--security-group-ids", sg, "--placement", f"AvailabilityZone={az}", "--instance-initiated-shutdown-behavior", "stop",
                              "--block-device-mappings", json.dumps([dict(DeviceName="/dev/sda1", Ebs=dict(VolumeSize=120, VolumeType="gp3", DeleteOnTermination=True))]),
                              "--user-data", f"file://{ud.as_posix()}",
                              "--tag-specifications", f"ResourceType=instance,Tags=[{{Key=Name,Value={TAG}-{i}}}]")
                except RuntimeError as e:
                    if "InsufficientInstanceCapacity" not in str(e):
                        print(f"  {kind} {r}/{az}: {str(e)[-200:]}", flush=True)
                    continue
                st["boxes"].append(dict(i=i, region=r, type=kind, id=out["Instances"][0]["InstanceId"], lane=lanes[i], launched=time.time()))
                save(st)
                pool[1] -= TYPES[kind]
                print(f"box{i} {kind} {r}/{az} {st['boxes'][-1]['id']}", flush=True)
                return True
        return False

    # Lanes others depend on first, then Phase 4, then the rest
    def rank(i: int):
        return (not any(j.startswith("var_s") for j in lanes[i]), not any(j.startswith("p4") for j in lanes[i]), i)

    deadline = time.time() + minutes * 60
    while missing := sorted(set(range(n)) - {b["i"] for b in st["boxes"]} - set(st.get("external", [])), key=rank):
        for i in missing:
            if not start(i):
                break  # nothing free anywhere right now
        if time.time() > deadline:
            return print(f"GAVE UP, no capacity for lanes {missing}", flush=True)
        time.sleep(20)
    print("ALL LAUNCHED", flush=True)


def sync():
    """Pull whatever is in S3 and print lane + instance state. Safe to run any time, also after boxes stopped."""
    import boto3

    st, out = json.loads(STATE.read_text()), ROOT / "results" / "optC" / "raw"
    s3 = boto3.client("s3", region_name="us-east-1")
    for o in s3.list_objects_v2(Bucket=st["bucket"]).get("Contents", []):
        k = o["Key"]
        if k == "code.tgz":
            continue
        dst = out / Path(k).stem if k.startswith("results/") else ROOT / "adapters_stage"
        tgz = STATE.parent / Path(k).name
        if k.startswith("adapters/") and tgz.exists() and tgz.stat().st_size == o["Size"]:
            continue
        s3.download_file(st["bucket"], k, str(tgz))
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as t:
            # Only plain files/dirs that stay inside dst (filter="data" needs Python >= 3.11.4)
            t.extractall(dst, [m for m in t if (m.isreg() or m.isdir()) and (dst / m.name).resolve().is_relative_to(dst.resolve())])
    for b in sorted(st["boxes"], key=lambda b: b["i"]):
        ins = aws(b["region"], "describe-instances", "--instance-ids", b["id"])["Reservations"][0]["Instances"][0]
        log = out / f"box{b['i']}" / "logs" / "lane.log"
        tail = " | ".join(log.read_text().splitlines()[-2:]) if log.exists() else "(no upload yet)"
        print(f"box{b['i']:<2d} {ins['State']['Name']:8s} {ins.get('PublicIpAddress', '-'):15s} {tail}")


def teardown():
    """Final pull, then terminate only this run's boxes and delete its security groups and bucket."""
    import boto3

    sync()
    st = json.loads(STATE.read_text())
    for r, sg in st["sgs"].items():
        ids = [b["id"] for b in st["boxes"] if b["region"] == r]
        if ids:
            aws(r, "terminate-instances", "--instance-ids", *ids)
            subprocess.run(["aws", "ec2", "wait", "instance-terminated", "--region", r, "--instance-ids", *ids], check=True)
        aws(r, "delete-security-group", "--group-id", sg)
        print(r, "terminated", ids)
    bucket = boto3.resource("s3").Bucket(st["bucket"])
    bucket.objects.all().delete()
    bucket.delete()
    STATE.rename(STATE.with_name(f"closed_{int(time.time())}.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "launch", "retry", "sync", "teardown"])
    ap.add_argument("--boxes", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.cmd == "plan":
        show(a.boxes)
    elif a.cmd == "sync":
        sync()
    else:
        assert a.yes, f"{a.cmd} needs --yes"
        {"launch": lambda: launch(a.boxes), "retry": lambda: retry(a.boxes, a.minutes), "teardown": teardown}[a.cmd]()
