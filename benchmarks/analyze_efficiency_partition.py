#!/usr/bin/env python3
from pathlib import Path
import argparse,csv,json,math
def q(v,p):
 a=sorted(v)
 if not a:return float("nan")
 i=(len(a)-1)*p;lo=math.floor(i);hi=math.ceil(i)
 return a[lo]+(a[hi]-a[lo])*(i-lo)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--run",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
 unit=args.run/"results/mixed/efficiency_partition";rows=[json.loads(x) for x in (unit/"requests.jsonl").read_text().splitlines() if x.strip()]; summary=json.loads((unit/"summary.json").read_text()); duration=float(summary["replay_wall_s"])
 metrics=[];slo=[]
 for region in ("all","agent","request"):
  g=rows if region=="all" else [r for r in rows if r.get("source_region")==region]
  e={"variant":"confirmed_efficiency_partition","workload":"mixed","region":region,"requests":len(g),"hit_rate_pct":100*sum(float(r.get("cached_tokens",0)) for r in g)/sum(float(r.get("prompt_tokens",0)) for r in g),"cached_tokens":sum(int(r.get("cached_tokens",0)) for r in g),"prompt_tokens":sum(int(r.get("prompt_tokens",0)) for r in g),"duration_s":duration}
  for pref,key in (("ttft_ms","ttft_ms"),("ready_ttft_ms","ready_ttft_ms")):
   e[pref+"_mean"]=sum(float(r[key]) for r in g)/len(g)
   for z,p in (("p50",.5),("p90",.9),("p95",.95),("p99",.99)):e[pref+"_"+z]=q([float(r[key]) for r in g],p)
   for limit in (1000.,5000.,10000.):
    n=sum(float(r[key])<=limit for r in g);slo.append({"variant":"confirmed_efficiency_partition","workload":"mixed","region":region,"metric":key,"limit_ms":limit,"satisfied":n,"requests":len(g),"satisfaction_fraction":n/len(g),"unit_duration_s":duration,"goodput_requests_s":n/duration})
  metrics.append(e)
 out=args.output;out.mkdir(parents=True)
 for name,data in (("metrics.csv",metrics),("slo_goodput.csv",slo)):
  with (out/name).open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 (out/"provenance.json").write_text(json.dumps({"status":"complete","variant":"confirmed_efficiency_partition","source":"same frozen mixed trace","existing_results_modified":False},indent=2)+"\n")
 print(json.dumps({"status":"complete","requests":len(rows),"duration_s":duration}))
if __name__=="__main__":main()
