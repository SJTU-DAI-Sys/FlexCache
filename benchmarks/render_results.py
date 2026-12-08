#!/usr/bin/env python3
"""Render audited fixed-concurrency closed-loop results, separate from open-loop stress.

Only methods admitted by analysis/audit.json are rendered. CSV numbers and exact
SLO counts are independently cross-checked against complete successful raw rows.
No interpolation supplies unmeasured SLO thresholds, and all class goodputs use
the same full-run wall denominator. Full ECDF/SLO figures accompany every zoom.
"""
from __future__ import annotations
import argparse
from bisect import bisect_right
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

METHODS = ("lru", "tlru", "lpc", "unicache", "flexcache")
CLASSES = ("overall", "agent", "request")
LATENCIES = {"ttft_ms":"TTFT from actual POST", "ready_ttft_ms":"TTFT from closed-loop admission"}
PREFIX = {"ttft_ms":"ttft", "ready_ttft_ms":"ready_ttft"}
METHOD_LABELS = {"lru":"LRU", "tlru":"T-LRU", "lpc":"LPC", "unicache":"UniCache", "flexcache":"FlexCache"}
CLASS_LABELS = {"overall":"All requests", "agent":"Agent", "request":"Ordinary RAG"}
COLORS = {"lru":"#5b626b", "tlru":"#d98a18", "lpc":"#2b9961", "unicache":"#985bc0", "flexcache":"#3478c5"}
QUANTILES = (50,75,90,95,99)
THRESHOLDS = (.1,.2,.3,.5,.8,1.,2.,5.)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def read_json(path): return json.loads(Path(path).read_text())
def read_jsonl(path): return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
def read_csv(path):
    with Path(path).open(newline="") as stream: return list(csv.DictReader(stream))


def write_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n");temporary.replace(path)


def write_csv(path,fields,rows):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="raise");writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def number(value):
    result=float(value)
    if not math.isfinite(result): raise ValueError("Nonfinite measurement")
    return result


def close(a,b): return math.isclose(number(a),number(b),rel_tol=1e-9,abs_tol=1e-6)


def quantile(values,q):
    position=(len(values)-1)*q;lo=math.floor(position);hi=min(lo+1,len(values)-1)
    return values[lo]+(position-lo)*(values[hi]-values[lo])


def class_rows(rows,traffic_class):
    return rows if traffic_class=="overall" else [r for r in rows if r["source_region"]==traffic_class]


def audited_measurements(run,analysis):
    audit=read_json(analysis/"audit.json")
    if audit.get("replay_mode") != "phase_gated_closed_loop": raise ValueError("Dedicated renderer requires a closed-loop analysis audit")
    concurrency=read_json(run/"protocol.json").get("max_inflight")
    if type(concurrency) is not int or concurrency < 1: raise ValueError("Run max_inflight must be a positive integer")
    if type(audit.get("concurrency")) is not int or audit["concurrency"] != concurrency: raise ValueError("Analysis concurrency differs from main run protocol")
    if audit.get("run_protocol_sha256") != sha(run/"protocol.json"): raise ValueError("Main run protocol changed after analysis audit")
    admitted=audit.get("valid_methods",[])
    if set(admitted) != set(METHODS): raise ValueError("Final five-policy figures require all five complete valid methods")
    if len(admitted)!=len(set(admitted)) or set(admitted)-set(METHODS): raise ValueError("Invalid admitted method inventory")
    audit_methods={r["method"]:r for r in audit["methods"]}
    metrics=read_csv(analysis/"metrics.csv");slo=read_csv(analysis/"slo_goodput.csv")
    if {r["method"] for r in metrics}!=set(admitted) or {r["method"] for r in slo}!=set(admitted):
        raise ValueError("CSV method inventory differs from the audit")
    by_key={}
    for row in metrics:
        key=(row["method"],row["traffic_class"])
        if key in by_key: raise ValueError("Duplicate metric row")
        by_key[key]=row
    expected={(method,c) for method in admitted for c in CLASSES}
    if set(by_key)!=expected: raise ValueError("Metrics require overall/Agent/ordinary rows for every admitted method")
    replays={};distributions={};raw_sources={}
    for method in METHODS:
        if method not in admitted: continue
        record=audit_methods[method]
        if record.get("valid") is not True: raise ValueError("Method was not independently admitted")
        directory=run/"results"/method;raw_path=directory/"requests.jsonl"
        if sha(raw_path)!=record["requests_sha256"]: raise ValueError("Raw rows changed after the analysis audit: "+method)
        rows=read_jsonl(raw_path);summary=read_json(directory/"summary.json");protocol=read_json(directory/"protocol.json")
        if len(rows)!=audit["planned_requests"] or len({r["request_id"] for r in rows})!=len(rows):
            raise ValueError("Incomplete/duplicate raw requests")
        if any(r["status"]!="success" or not r["stream_done"] or r["completion_tokens"]!=16 or r["prompt_tokens"]!=r["expected_prompt_tokens"] or r["http_attempts"]!=1 for r in rows):
            raise ValueError("Only complete successful16-token-output groups may be rendered")
        for key in ("input_sha256","plan_sha256"):
            if summary.get(key)!=audit.get(key) or protocol.get(key)!=audit.get(key): raise ValueError("Input/plan differs from the admitted analysis")
        if sha(directory/"summary.json")!=record["summary_sha256"] or sha(directory/"protocol.json")!=record["protocol_sha256"]:
            raise ValueError("Summary/protocol changed after analysis")
        if (protocol.get("replay_mode") != "phase_gated_closed_loop" or type(protocol.get("max_inflight")) is not int
                or protocol.get("max_inflight") != concurrency or type(protocol.get("max_inflight_per_session")) is not int
                or protocol.get("max_inflight_per_session") != 1):
            raise ValueError("Renderer requires all methods to match declared run concurrency/per-session1")
        if any(r.get("planned_release_s") is not None or r.get("planned_ttft_ms") is not None for r in rows):
            raise ValueError("Closed-loop results cannot contain planned-arrival latency")
        wall=number(summary["replay_wall_s"])
        if wall<=0: raise ValueError("Nonpositive full replay denominator")
        for traffic_class in CLASSES:
            subset=class_rows(rows,traffic_class);measured=by_key[(method,traffic_class)]
            if int(measured["requests"])!=len(subset) or not close(measured["replay_wall_s"],wall): raise ValueError("Class count/wall differs from raw results")
            if not close(measured["successful_first_outputs_per_s"],len(subset)/wall): raise ValueError("CSV throughput differs from actual complete requests/full wall")
            for metric in LATENCIES:
                values=sorted(number(r[metric]) for r in subset)
                if not values or min(values)<0: raise ValueError("Empty or negative latency sample")
                prefix=PREFIX[metric]
                if not close(measured[prefix+"_mean_ms"],sum(values)/len(values)): raise ValueError("CSV latency mean differs from raw samples")
                for q in QUANTILES:
                    if not close(measured[f"{prefix}_p{q}_ms"],quantile(values,q/100)): raise ValueError("CSV latency quantile differs from raw samples")
                distributions[(method,traffic_class,metric)]=[v/1000 for v in values]
        replays[method]=dict(rows=rows,wall_s=wall,concurrency=concurrency)
        raw_sources[method]=dict(directory=str(directory),requests_sha256=sha(raw_path),summary_sha256=sha(directory/"summary.json"),protocol_sha256=sha(directory/"protocol.json"))
    for row in slo:
        method,c,metric=row["method"],row["traffic_class"],row["latency_metric"]
        if (method,c,metric) not in distributions: raise ValueError("Unexpected SLO CSV population")
        threshold=number(row["threshold_s"]);count=bisect_right(distributions[(method,c,metric)],threshold);wall=replays[method]["wall_s"]
        if int(row["successful_within_threshold"])!=count or not close(row["goodput_requests_per_s"],count/wall) or not close(row["denominator_s"],wall):
            raise ValueError("SLO CSV count or full-wall denominator differs from actual raw measurements")
        if row["denominator_definition"]!="full_replay_wall_including_drain": raise ValueError("Unexpected SLO denominator definition")
    return audit,by_key,replays,distributions,raw_sources


def make_tables(metrics,replays,distributions,output):
    concurrency=next(iter(replays.values()))["concurrency"]
    latencies=[];throughput=[];slo=[];wide={metric:[] for metric in LATENCIES}
    for method,replay in replays.items():
        for c in CLASSES:
            measurement=metrics[(method,c)];n=len(class_rows(replay["rows"],c));wall=replay["wall_s"]
            common=dict(method=method,traffic_class=c,requests=n,replay_wall_s=wall)
            throughput.append(dict(**common,completed_requests_per_s=n/wall,denominator_definition="full_replay_wall_including_drain"))
            for metric in LATENCIES:
                prefix=PREFIX[metric]
                latencies.append(dict(**common,latency_metric=metric,mean_ms=number(measurement[prefix+"_mean_ms"]),**{f"p{q}_ms":number(measurement[f"{prefix}_p{q}_ms"]) for q in QUANTILES}))
                wide_row=dict(**common,completed_requests_per_s=n/wall)
                for threshold in THRESHOLDS:
                    count=bisect_right(distributions[(method,c,metric)],threshold)
                    slo.append(dict(**common,latency_metric=metric,threshold_s=threshold,successful_first_outputs_within_threshold=count,first_output_goodput_requests_per_s=count/wall,fraction_of_class_within_threshold=count/n,denominator_definition="full_replay_wall_including_drain",sustainable_capacity_claim=False))
                    wide_row[f"slo_le_{threshold:g}s_requests_per_s"]=count/wall
                wide[metric].append(wide_row)
    write_csv(output/"ttft_quantiles_ms.csv",["method","traffic_class","requests","replay_wall_s","latency_metric","mean_ms",*[f"p{q}_ms" for q in QUANTILES]],latencies)
    write_csv(output/"completed_throughput.csv",["method","traffic_class","requests","replay_wall_s","completed_requests_per_s","denominator_definition"],throughput)
    write_csv(output/"slo_threshold_table.csv",["method","traffic_class","requests","replay_wall_s","latency_metric","threshold_s","successful_first_outputs_within_threshold","first_output_goodput_requests_per_s","fraction_of_class_within_threshold","denominator_definition","sustainable_capacity_claim"],slo)
    for metric,rows in wide.items():
        write_csv(output/(PREFIX[metric]+"_throughput_slo.csv"),list(rows[0]),rows)
    lines=["# 已完成回放结果", "", "以下只包含通过完整输入、16-token输出、成功覆盖和计时审计的方法。吞吐率是实际成功完成请求数除以该方法整组墙钟时间（含排空），不是设置的到达率，也不宣称可持续容量。总体与两个类别共用同一分母。", "", f"本结果是固定{concurrency}并发、每会话至多一条在途的闭环基准。前驱完整成功后才允许后继；源计划只排序，无外生到达时钟/thinktime。POST-TTFT从实际POST计时，admission-TTFT从中心调度获得许可并发起时计时，尚未admit的等待不属于这两个指标。planned TTFT为NA，不能据本结果声称开放式到达的SLO已改善。", ""]
    for c in CLASSES:
        lines += ["## "+CLASS_LABELS[c],"","|方法|TTFT均值ms|p50|p75|p90|p95|p99|完成请求/s|","|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method,replay in replays.items():
            row=metrics[(method,c)];nums=[number(row['ttft_mean_ms'])]+[number(row[f'ttft_p{q}_ms']) for q in QUANTILES]
            lines.append("|"+METHOD_LABELS[method]+"|"+"|".join(f"{v:.1f}" for v in nums)+f"|{len(class_rows(replay['rows'],c))/replay['wall_s']:.3f}|")
        lines += ["", "|方法|"+"|".join(f"≤{t:g}s" for t in THRESHOLDS)+"|", "|---|"+"|".join("---:" for _ in THRESHOLDS)+"|"]
        for method in replays:
            row=next(x for x in wide['ttft_ms'] if x['method']==method and x['traffic_class']==c)
            lines.append("|"+METHOD_LABELS[method]+"|"+"|".join(f"{row[f'slo_le_{t:g}s_requests_per_s']:.3f}" for t in THRESHOLDS)+"|")
        lines += ["", "SLO表单位：满足相应首输出时间限制的请求数/整组墙钟秒。", ""]
    lines += ["所有0–1秒局部图均有对应完整阈值图及完整ECDF；没有删除长尾或以插值补造阈值结果。完成吞吐时间图保留全部10秒窗口，最后不足10秒的窗口按实际时长计算并用空心点标记；各色虚线表示该方法的实际闭环发起率，窗口峰值不代替整组平均吞吐。"]
    (output/"summary.md").write_text("\n".join(lines)+"\n")
    return latencies,throughput,slo


def completion_windows(replays, *, width_s=10.):
    """All fixed windows, with true exposure for each final partial window."""
    output=[]
    for method,replay in replays.items():
        rows=replay["rows"];start=0.
        end=max(number(r["completed_s"]) for r in rows)
        if not close(end-start,replay["wall_s"]):raise ValueError("Completion timeline/full-wall origin mismatch")
        n=max(1,math.ceil((end-start)/width_s))
        for c in CLASSES:
            subset=class_rows(rows,c);done=[0]*n;arrivals=[0]*n
            for r in subset:
                for name,counts in (("completed_s",done),("effective_ready_s",arrivals)):
                    instant=number(r[name])
                    if instant<start or instant>end+1e-9:raise ValueError("Timeline instant outside measured replay wall")
                    counts[min(n-1,int((instant-start)/width_s))]+=1
            assert sum(done)==len(subset) and sum(arrivals)==len(subset)
            for i in range(n):
                left=start+i*width_s;right=min(end,left+width_s);duration=right-left
                output.append(dict(method=method,traffic_class=c,window_start_s=left,
                    window_end_s=right,window_duration_s=duration,
                    final_partial_window=duration<width_s-1e-9,
                    completed_requests=done[i],completed_requests_per_s=done[i]/duration,
                    closed_loop_admissions=arrivals[i],closed_loop_admissions_per_s=arrivals[i]/duration,
                    nominal_window_s=width_s,whole_replay_wall_s=replay["wall_s"],
                    whole_replay_completed_requests_per_s=len(subset)/replay["wall_s"]))
    return output


def figures(replays,distributions,output):
    concurrency=next(iter(replays.values()))["concurrency"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    folder=output/"figures";folder.mkdir(exist_ok=True);saved=[]
    def export(fig,stem):
        for ext in ("pdf","png"):
            path=folder/(stem+"."+ext);fig.savefig(path,dpi=180);saved.append(str(path))
        plt.close(fig)
    for metric,label in LATENCIES.items():
        for kind in ("ecdf_full","slo_full","slo_0_1s"):
            fig,axes=plt.subplots(1,3,figsize=(13.5,3.7),constrained_layout=True)
            for ax,c in zip(axes,CLASSES):
                maximum=max(distributions[(method,c,metric)][-1] for method in replays)
                for method,replay in replays.items():
                    values=distributions[(method,c,metric)];denom=len(values) if kind=="ecdf_full" else replay["wall_s"]
                    xs=[0.]+values;ys=[0.]+[(i+1)/denom for i in range(len(values))]
                    end=max(5. if kind.startswith("slo") else .01,maximum*1.02)
                    xs.append(end);ys.append(ys[-1])
                    ax.step(xs,ys,where="post",label=METHOD_LABELS[method],color=COLORS[method],linewidth=1.7)
                ax.set_title(CLASS_LABELS[c]);ax.set_xlabel((label+" (s)") if kind=="ecdf_full" else "First-output time limit (s)")
                ax.set_ylabel("Fraction of requests" if kind=="ecdf_full" else "First-output goodput (requests/s)")
                ax.set_xlim(0,1 if kind=="slo_0_1s" else max(5. if kind.startswith('slo') else .01,maximum*1.02));ax.set_ylim(bottom=0)
                if kind=="ecdf_full":ax.set_ylim(0,1.015)
                if kind=="slo_0_1s":
                    ax.xaxis.set_major_locator(MultipleLocator(.2))
                    interval_peak=max(bisect_right(distributions[(method,c,metric)],1.)/replays[method]["wall_s"] for method in replays)
                    ax.set_ylim(0,interval_peak*1.08 if interval_peak > 0 else .01)
                ax.grid(alpha=.22);ax.legend(frameon=False,loc="lower right")
            fig.suptitle(label+f" — C{concurrency} closed loop; "+("full empirical distribution" if kind=="ecdf_full" else "full replay wall denominator"+("; 0–1s detail" if kind=="slo_0_1s" else "; full threshold range")))
            export(fig,PREFIX[metric]+"_"+kind)
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.7),constrained_layout=True)
    for ax,c in zip(axes,CLASSES):
        methods=list(replays);values=[len(class_rows(replays[m]['rows'],c))/replays[m]['wall_s'] for m in methods]
        bars=ax.bar([METHOD_LABELS[m] for m in methods],values,color=[COLORS[m] for m in methods],width=.6)
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in values],padding=3);ax.set_title(CLASS_LABELS[c]);ax.set_ylabel("Completed requests / full replay wall second");ax.set_ylim(0,max(values)*1.18);ax.grid(axis='y',alpha=.2)
    fig.suptitle(f"C{concurrency} measured successful completions; shared full-run denominator per method")
    export(fig,"completed_throughput")
    timeline=completion_windows(replays)
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
    for ax,c in zip(axes,CLASSES):
        for method in replays:
            windows=[w for w in timeline if w["method"]==method and w["traffic_class"]==c]
            xs=[w["window_start_s"] for w in windows]+[windows[-1]["window_end_s"]]
            ys=[w["completed_requests_per_s"] for w in windows]+[windows[-1]["completed_requests_per_s"]]
            ax.step(xs,ys,where="post",color=COLORS[method],label=METHOD_LABELS[method],linewidth=1.5)
            if windows[-1]["final_partial_window"]:
                w=windows[-1];ax.plot((w["window_start_s"]+w["window_end_s"])/2,w["completed_requests_per_s"],
                    marker="o",markerfacecolor="none",markeredgecolor=COLORS[method],markersize=5)
        # Closed-loop admissions depend on completion and are shown separately
        # for every method. There is deliberately no external offered-rate line.
        for method in replays:
            admitted=[w for w in timeline if w["method"]==method and w["traffic_class"]==c]
            xs=[w["window_start_s"] for w in admitted]+[admitted[-1]["window_end_s"]]
            ys=[w["closed_loop_admissions_per_s"] for w in admitted]+[admitted[-1]["closed_loop_admissions_per_s"]]
            ax.step(xs,ys,where="post",color=COLORS[method],linestyle="--",linewidth=1.,alpha=.65,label=METHOD_LABELS[method]+" admission")
        ax.set_title(CLASS_LABELS[c]);ax.set_xlabel("Replay time from scheduling origin (s)");ax.set_ylabel("Requests/s in each measured window");ax.set_ylim(bottom=0);ax.set_xlim(left=0.);ax.grid(alpha=.22);ax.legend(frameon=False,loc="upper right",fontsize=7)
    fig.suptitle(f"C{concurrency} closed loop: completions/admissions — all10s windows; partial final bins use actual width")
    export(fig,"completed_throughput_over_time")
    return saved


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--analysis",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--no-plots",action="store_true")
    args=parser.parse_args();run=args.run.resolve();analysis=(args.analysis or run/'analysis').resolve();output=(args.output or run/'paper_results').resolve()
    if output in (run,run/'results',analysis):raise ValueError("Render into a separate presentation directory; never overwrite raw/analysis files")
    audit,metrics,replays,distributions,sources=audited_measurements(run,analysis)
    output.mkdir(parents=True,exist_ok=True)
    latencies,throughput,slo=make_tables(metrics,replays,distributions,output)
    run_protocol=read_json(run/"protocol.json") if (run/"protocol.json").exists() else {}
    calibration=run_protocol.get("calibration") is True
    if calibration:
        summary_path=output/"summary.md"
        summary_path.write_text("**本目录是原生LRU共同服务配置校准，尚非正式五法对照。**\n\n"+summary_path.read_text())
    timeline=completion_windows(replays)
    write_csv(output/"completed_throughput_10s_windows.csv",list(timeline[0]),timeline)
    paths=[] if args.no_plots else figures(replays,distributions,output)
    report=dict(schema="flexcache.closed_loop_result_presentation.v1",created_utc=datetime.now(timezone.utc).isoformat(),run=str(run),analysis=str(analysis),output=str(output),valid_methods=list(replays),all_five_complete_valid=len(replays)==5,calibration=calibration,experiment_scope=f"C{audit['concurrency']} LRU-only closed-loop runtime calibration" if calibration else f"C{audit['concurrency']} closed-loop policy replay with16-token outputs",replay_mode="phase_gated_closed_loop",concurrency=audit['concurrency'],planned_latency_applicable=False,source_nominal_release_role="eligible-session-head ordering only",pending_unadmitted_wait_in_latency=False,input_sha256=audit['input_sha256'],plan_sha256=audit['plan_sha256'],source_analysis_sha256={n:sha(analysis/n) for n in ['audit.json','metrics.csv','slo_goodput.csv']},source_measurements=sources,renderer_sha256=sha(Path(__file__)),csv_quantiles_and_SLO_crosschecked_against_raw=True,exact_thresholds_s=list(THRESHOLDS),slo_thresholds_from_actual_raw_counts_not_interpolation=True,classes_share_full_run_denominator=True,completion_timeline_definition="All fixed10s windows: completed count/window duration; last partial bin uses actual duration and is marked. Method-specific closed-loop admissions are separate; source plan is ordering only. No peak is substituted for full-wall average.",completed_throughput_definition="complete successful request count / full replay wall duration including drain",slo_goodput_definition="successful first output with specified latency <= threshold / full replay wall duration",sustainable_capacity_claim=False,latency_definitions=LATENCIES,figures=paths,table_rows=dict(quantiles=len(latencies),completed_throughput=len(throughput),exact_slo=len(slo)))
    write_json(output/'render_audit.json',report)
    print(json.dumps(dict(valid_methods=list(replays),all_five_complete_valid=len(replays)==5,output=str(output),figures=len(paths)),ensure_ascii=False))


if __name__=="__main__": main()
