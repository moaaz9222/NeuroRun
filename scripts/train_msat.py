"""Bounded T-only development of NeuroMSAT; deliberately has no E-evaluation mode."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from neurorun.common import ROOT
from neurorun.models import fusion, msat
from neurorun.models.fusion import read_epochs, save_json, sha256, tensorflow_runtime, train_loop
from neurorun.models.msat import ARCHITECTURE, CANDIDATES, MSATNormalizer, build_model, run_split


def run(args):
    tf = tensorflow_runtime()
    gpu = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpu:
        raise RuntimeError("No GPU; refusing silent CPU fallback")
    # The device assertion checks actual execution, not just device discovery.
    with tf.device("/GPU:0" if gpu else "/CPU:0"):
        probe = tf.matmul(tf.ones((32, 32)), tf.ones((32, 32)))
    if args.require_gpu and "GPU" not in probe.device:
        raise RuntimeError("GPU computation probe fell back to CPU")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "architecture": ARCHITECTURE, "stage": "T-only candidate screening",
        "subjects": args.subjects, "candidates": args.candidates,
        "validation_runs": args.validation_runs, "max_epochs": args.epochs,
        "seed": args.seed, "batch_size": 32, "early_stop_patience": 35,
        "code_sha256": {"architecture": sha256(msat.__file__), "training_engine": sha256(fusion.__file__),
                        "runner": sha256(__file__)},
        "T_source_sha256": {str(s): sha256(args.data_dir/f"A{s:02d}T.mat") for s in args.subjects},
        "training": "For each T fold, fit normalization on the other five runs; random initialization",
        "selection": "Candidate mean of participant means across the predeclared T validation runs; loss breaks ties",
        "E_policy": "No E files read; old benchmark results are already known; future E assessment is retrospective",
        "pretrained_weights": False, "target": "70-80 percent E accuracy is a goal, not an observed result",
    }
    protocol_path = args.output/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Protocol/code changed: use a separate output directory")
    save_json(protocol_path, protocol)
    status = {"state":"training", "stage":"T-only screening", "completed":[],
              "total_folds":len(args.subjects)*len(args.candidates)*len(args.validation_runs),
              "gpu":str(gpu), "probe_device":probe.device,"tensorflow":tf.__version__}
    started = time.perf_counter()
    results = []
    try:
        for subject in args.subjects:
            # Session T is literal; this script exposes no way to substitute E.
            x, y, groups, ids, source_hash = read_epochs(args.data_dir, subject, "T")
            for heldout in args.validation_runs:
                train, validation = run_split(groups, heldout)
                normalizer = MSATNormalizer().fit(x[train])
                features = normalizer.transform(x)
                train_features = {key:value[train] for key,value in features.items()}
                val_features = {key:value[validation] for key,value in features.items()}
                for candidate in args.candidates:
                    status.update(subject=subject,validation_run=heldout,candidate=candidate)
                    save_json(args.output/"job_status.json", status)
                    work = args.output/f"A{subject:02d}"/f"run{heldout}"/candidate
                    work.mkdir(parents=True, exist_ok=True)
                    record_path = work/"result.json"
                    seed = args.seed+100*subject+heldout
                    if record_path.exists():
                        result=json.loads(record_path.read_text())
                        if sha256(work/"best.weights.h5")!=result["weights_sha256"]:
                            raise ValueError("Completed fold weights changed")
                    else:
                        tf.keras.backend.clear_session()
                        model=build_model(candidate,seed)
                        if not (work/"initialization.json").exists():
                            save_json(work/"initialization.json",{"parameters":model.count_params(),
                                "seed":seed,"weights_sha256":fusion.weights_digest(model)})
                        normalizer.save(work/"normalization.npz")
                        save_json(work/"split.json",{"source_sha256":source_hash,"session":"T",
                            "train_ids":[ids[i] for i in train],"validation_ids":[ids[i] for i in validation]})
                        print(f"START A{subject:02d} held-out T run {heldout}: {candidate}; {model.count_params():,} parameters",flush=True)
                        model,progress=train_loop(model,train_features,y[train],"temporal",args.epochs,
                            work,seed,validation=(val_features,y[validation]))
                        model.load_weights(work/"best.weights.h5")
                        probabilities=fusion.predict(model,val_features,"temporal")
                        ba=float(np.mean(probabilities.argmax(axis=1)==y[validation]))
                        assert abs(ba-progress["best_ba"])<1e-10
                        result={"subject":subject,"validation_run":heldout,"candidate":candidate,
                            "seed":seed,"validation_ba":ba,"validation_loss":progress["best_loss"],
                            "best_epoch":progress["best_epoch"],"epochs_run":progress["epoch"],
                            "parameters":model.count_params(),"train_trials":len(train),"validation_trials":len(validation),
                            "weights_sha256":sha256(work/"best.weights.h5"),
                            "normalization_sha256":sha256(work/"normalization.npz"),
                            "validation_predictions":[{"trial_id":ids[index],"true_class":int(y[index]),
                                "probabilities":p.tolist(),"predicted_class":int(p.argmax())}
                                for index,p in zip(validation,probabilities,strict=True)]}
                        save_json(record_path,result)
                    results.append(result)
                    status["completed"].append({k:result[k] for k in ["subject","validation_run","candidate","validation_ba","best_epoch"]})
                    save_json(args.output/"job_status.json",status)
        summaries=[]
        for candidate in args.candidates:
            subset=[r for r in results if r["candidate"]==candidate]
            summaries.append({"candidate":candidate,
                "mean_participant_T_validation_ba":float(np.mean([
                    np.mean([r["validation_ba"] for r in subset if r["subject"]==s]) for s in args.subjects])),
                "mean_validation_loss":float(np.mean([r["validation_loss"] for r in subset])),
                "per_subject":[{"subject":s,"mean_ba":float(np.mean([r["validation_ba"] for r in subset if r["subject"]==s]))}
                               for s in args.subjects]})
        ranked=sorted(summaries,key=lambda r:(-r["mean_participant_T_validation_ba"],r["mean_validation_loss"]))
        save_json(args.output/"development_summary.json",{"status":"T development complete; no E evaluated",
            "protocol_sha256":sha256(protocol_path),"candidates":summaries,"T_preferred_candidate":ranked[0]["candidate"],
            "next_stage":"Lock the design, train all nine participants with T-only epoch selection/refit, freeze every bundle, then evaluate all E trials"})
        status["state"]="development_complete"
    except BaseException as error:
        status.update(state="interrupted",error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["this_invocation_seconds"]=time.perf_counter()-started
        save_json(args.output/"job_status.json",status)
    print(json.dumps(status,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects",nargs="+",type=int,default=[1,2,3])
    parser.add_argument("--candidates",nargs="+",choices=CANDIDATES,default=list(CANDIDATES))
    parser.add_argument("--validation-runs",nargs="+",type=int,default=[4,5,6])
    parser.add_argument("--epochs",type=int,default=160)
    parser.add_argument("--seed",type=int,default=20261011)
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data/raw/bnci2014_001")
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts/experiments/msat_v1_development")
    parser.add_argument("--require-gpu",action="store_true")
    args=parser.parse_args()
    for name,values,allowed in [("subjects",args.subjects,range(1,10)),("validation runs",args.validation_runs,range(1,7))]:
        if len(set(values))!=len(values) or any(v not in allowed for v in values):
            parser.error(f"Invalid or duplicate {name}")
    if args.epochs<1 or len(set(args.candidates))!=len(args.candidates):
        parser.error("Positive epoch count and unique candidates required")
    run(args)
