"""Summarize counterexample and iteration controls, and draw checkpoint diagnostics."""

import argparse
from pathlib import Path

import numpy as np

from dataset import read, save


def describe(mech):
    spec = {(r["spectrum_id"],r["stage"]):r for r in read(mech/"spectra.csv")}
    index = {(r["case"],r["profile"],r["initializer"],r["evaluation_interval"],r["route"]):r
             for r in read(mech/"runs.csv")}
    for key,a in index.items():
        if key[-1] != "base":
            continue
        b = index[(*key[:-1],"NA1")]
        item = {k:a[k] for k in ("case","seed","profile","initializer","evaluation_interval")}
        for prefix,r in (("base",a),("na1",b)):
            for k in ("iterations","first_original_1e4","first_original_1e6","first_original_1e8","initial_step",
                      "row_scale_q05","row_scale_q95","col_scale_q05","col_scale_q95","passes"):
                item[f"{prefix}_{k}"] = r[k]
            for stage in ("unscaled","before_ruiz","before_pc","norm_input"):
                s = spec.get((r["spectrum_id"],stage),{})
                for metric in ("condition_full","condition_effective","sigma1","sigma2","relative_gap","near_zero_1e6"):
                    item[f"{prefix}_{stage}_{metric}"] = s.get(metric)
        yield item


def comparisons(root):
    all_routes = {(r["case"],r["route"]):r for r in read(root/"runs.csv")}
    for (case,route),r in all_routes.items():
        previous = {"SC1":"base","R3":"base","R3_SC1":"R3"}.get(route)
        if previous is None or (case,previous) not in all_routes:
            continue
        before = all_routes[case,previous]
        yield dict(case=case,family=r["family"],split=r["split"],comparison=f"{previous}_to_{route}",
                   before_iterations=before["iterations"],after_iterations=r["iterations"],
                   before_first_original_1e6=before["first_original_1e6"],after_first_original_1e6=r["first_original_1e6"],
                   before_step=before["initial_step"],after_step=r["initial_step"],
                   before_spectral_ms=before["initial_spectral_ms"],after_spectral_ms=r["initial_spectral_ms"])


def figure(mech, output, raw_base, raw_na1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = {r["run_id"] for r in read(mech/"runs.csv") if (
        r["seed"]=="7933" and r["evaluation_interval"]=="200" and r["initializer"]=="A")}
    traj = [r for r in read(mech/"trajectories.csv") if r["run_id"] in usable]
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    colors = {"base":"#244d7d","NA1":"#bc542d"}
    labels = {"base":"Original", "NA1":"NA1 projected to original"}
    for route in colors:
        rows = [r for r in traj if r["route"]==route and r["profile"]=="default"]
        k = [int(r["iteration"]) for r in rows]
        native = [max(float(r[a]) for a in ("native_primal","native_dual","native_gap")) for r in rows]
        axes[0,0].semilogy(k,np.maximum(1e-15,native),color=colors[route],
                           label="Original" if route=="base" else "NA1, candidate coordinates")
        axes[0,1].semilogy(k,np.maximum(1e-15,[float(r["original_merit"]) for r in rows]),color=colors[route],label=labels[route])
        for profile,style in (("ruiz_pc","-"),("pc_only","--"),("unscaled",":")):
            rows = [r for r in traj if r["route"]==route and r["profile"]==profile]
            axes[1,0].semilogy([int(r["iteration"]) for r in rows],
                              np.maximum(1e-15,[float(r["original_merit"]) for r in rows]),
                              color=colors[route],linestyle=style,label=f"{route} | {profile}")
    for path,route in ((raw_base,"base"),(raw_na1,"NA1")):
        with np.load(path) as s:
            for stage,style in (("unscaled",":"),("before_ruiz","-."),("before_pc","--"),("norm_input","-")):
                value = np.maximum(1e-15,s[stage]); axis = np.linspace(0,100,len(value))
                axes[1,1].semilogy(axis,value,style,color=colors[route],label=f"{route} | {stage}")
    for ax,title in zip(axes.flat,("Native stopping quantities", "Common original-model merit", "Scaling ablations in original coordinates", "Full singular spectra")):
        ax.set_title(title,loc="left",fontweight="bold")
        ax.grid(alpha=.22)
        ax.legend(fontsize=8,frameon=False)
    axes[0,0].axhline(1e-8,color="#7b8189",lw=.8)
    axes[0,1].axhline(1e-6,color="#7b8189",lw=.8)
    for ax in (axes[0,0],axes[0,1],axes[1,0]):
        ax.set_xlabel("PDHG iterations (sampled at actual termination checks)")
        ax.set_ylabel("Residual or merit")
    axes[1,1].set_xlabel("Descending singular-value percentile")
    axes[1,1].set_ylabel("Singular value")
    fig.suptitle("NA1 counterexample | 32 decisions, 5 scenarios, seed 7933",fontsize=15,fontweight="bold")
    fig.savefig(output,dpi=180)


def weight_figure(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows=read(root/"trajectories.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    colors={"adaptive":"#a6492b","fixed_one":"#244d7d","clamp_1e2":"#427952"}
    for name,color in colors.items():
        selected=[r for r in rows if r["route"]=="NA1" and r["run_id"].endswith("-"+name)]
        k=[int(r["iteration"]) for r in selected]
        axes[0].semilogy(k,[float(r["weight"]) for r in selected],label=name.replace("_"," "),color=color)
        axes[1].semilogy(k,[max(1e-16,float(r["original_merit"])) for r in selected],color=color)
    for ax,title,ylabel in zip(axes,("Primal weight", "Original-model convergence"),("Weight","Common residual and gap merit")):
        ax.set_title(title,loc="left",fontweight="bold")
        ax.grid(alpha=.22)
        ax.set_xlabel("PDHG iterations (200-step checks)")
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    axes[1].axhline(1e-6,lw=.8,color="#80848e")
    fig.suptitle("NA1 | same diagonal scaling and initial step, different weight update",fontweight="bold")
    fig.savefig(output,dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mechanism","main","base-spectrum","na1-spectrum","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--weight",type=Path)
    a = parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    save(a.output/"mechanism_summary.csv",list(describe(a.mechanism)))
    save(a.output/"iteration_changes.csv",list(comparisons(a.main)))
    figure(a.mechanism,a.output/"na1_convergence.png",a.base_spectrum,a.na1_spectrum)
    if a.weight:
        weight_figure(a.weight,a.output/"na1_weight_control.png")
