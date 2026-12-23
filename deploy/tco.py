#!/usr/bin/env python3
"""Rank vast offers on TOTAL daily cost: GPU rent + inbound-audio bandwidth."""
import concurrent.futures as cf, json, subprocess, sys, time, argparse
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from fleet import MIN_GPU_RAM_GB, estimate_calls_per_s
from market import CANDIDATES
from fleet import DISK_GB

ap=argparse.ArgumentParser()
ap.add_argument("--min-days",type=float,default=60)
ap.add_argument("--max-gpus",type=int,default=4)
ap.add_argument("--calls",type=float,default=100_000)
ap.add_argument("--kb-per-call",type=float,default=62.22*55.5)  # measured
ap.add_argument("-n",type=int,default=25)
a=ap.parse_args()
NOW=time.time()
GB_DAY = a.calls*a.kb_per_call*1024/1e9

def search(gpu):
    q=(f"gpu_name={gpu} num_gpus<={a.max_gpus} rentable=true verified=true "
       f"reliability>0.97 gpu_ram>={MIN_GPU_RAM_GB} disk_space>110 "
       f"cuda_max_good>=12.8 inet_down>300")
    try:
        d=json.loads(subprocess.run(["vastai","search","offers",q,"-o","dph+","--raw"],
            capture_output=True,timeout=180,text=True).stdout)
        return d if isinstance(d,list) else []
    except Exception: return []

with cf.ThreadPoolExecutor(12) as ex:
    offers=[o for b in ex.map(search,CANDIDATES) for o in b]
print(f"{len(offers)} raw offers; inbound audio = {GB_DAY:.0f} GB/day",file=sys.stderr)

rows=[]
for o in offers:
    n=o.get("num_gpus") or 1; dph=o.get("dph_total") or 0; ed=o.get("end_date")
    if not ed or dph<=0: continue
    days=(ed-NOW)/86400
    if days<a.min_days: continue
    if (o.get("cpu_cores_effective") or 0)/n<6: continue
    per_gpu,meas=estimate_calls_per_s(o)
    box=per_gpu*n
    if box<=0: continue
    cap=box*86400
    if cap < a.calls: continue                      # must actually do the job
    dl=o.get("inet_down_cost") or 0.0               # $/GB
    # An offer's dph_total is the GPU rate only; a running instance is billed
    # GPU + disk. storage_cost is $/GB/month over a 720-hour month - verified
    # against two live instances. Comparing an offer's dph_total against a
    # rented box's dph_total without this understates every offer by ~$0.02/hr.
    disk_hr=(o.get("storage_cost") or 0)*DISK_GB/720.0
    gpu_day=(dph+disk_hr)*24
    bw_day=GB_DAY*dl
    rows.append(dict(id=o["id"],disk_hr=disk_hr,gpu=o.get("gpu_name"),n=n,dph=dph,days=days,
        gpu_day=gpu_day,bw_day=bw_day,tot=gpu_day+bw_day,dl=dl,
        cap=cap,cores=o.get("cpu_cores_effective"),ram=(o.get("cpu_ram") or 0)/1024,
        down=o.get("inet_down"),up=o.get("inet_up"),rel=o.get("reliability"),
        disk=o.get("disk_space"),host=o.get("host_id"),geo=o.get("geolocation"),meas=meas))
rows.sort(key=lambda r:r["tot"])
print(f"{len(rows)} offers with >={a.min_days:.0f}d runway that can do {a.calls:,.0f}/day\n",file=sys.stderr)
print(f"{'id':<10}{'gpu':<15}{'n':<3}{'$/hr':<7}{'days':<6}{'GPU$/d':<8}{'BW$/GB':<9}{'BW$/d':<8}{'TOT$/d':<8}{'cores':<6}{'down':<7}{'geo'}")
for r in rows[:a.n]:
    print(f"{r['id']:<10}{r['gpu']:<15}{r['n']:<3}{r['dph']:<7.3f}{r['days']:<6.0f}"
          f"{r['gpu_day']:<8.2f}{r['dl']:<9.5f}{r['bw_day']:<8.2f}{r['tot']:<8.2f}"
          f"{r['cores'] or 0:<6.0f}{r['down'] or 0:<7.0f}{r['geo']}")
pass
