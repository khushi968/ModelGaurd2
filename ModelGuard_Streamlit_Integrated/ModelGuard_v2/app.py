import sys, json, pathlib, io
import streamlit as st
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from modelguard.diagnosis import load_model, predict_records
from modelguard.recommend import recommend
from modelguard.baseline import basic_features
from modelguard.schema import load_labels

st.set_page_config(page_title="ModelGuard | Training Run Doctor", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.stApp{background:#0a1020;color:#e9eef8}
[data-testid="stSidebar"]{background:#101a2d}
.block-container{padding-top:1.6rem;max-width:1450px}
.hero{padding:25px 28px;border:1px solid #293a5b;border-radius:18px;background:linear-gradient(115deg,#172b4b,#111a30 68%,#282047);margin-bottom:18px}
.hero h1{font-size:2.25rem;color:#f5f7ff;margin:0}.hero p{color:#aabbd5;margin:7px 0 0}
.panel{background:#111c30;border:1px solid #283b5c;border-radius:15px;padding:17px}
.kpi{background:#121f35;border:1px solid #2a3d60;border-radius:13px;padding:15px}
.kpi small{color:#9fb0ca}.kpi h2{color:#f6f8ff;margin:5px 0 0}
div[data-testid="stFileUploader"]{background:#101a2d;border:1px dashed #405a83;border-radius:14px;padding:12px}
</style>
""", unsafe_allow_html=True)

MODEL_DIR = ROOT / "models" / "diagnosis_model_mixed"
STATS_FILE = MODEL_DIR / "tab_stats.npz"
FINAL_RESULTS = ROOT / "evaluation" / "final_results.json"

@st.cache_resource
def get_engine():
    model, curve_scaler, model_thresholds, meta = load_model(MODEL_DIR)
    stats = np.load(STATS_FILE)
    final = json.loads(FINAL_RESULTS.read_text()) if FINAL_RESULTS.exists() else {}
    thresholds = np.asarray(final.get("thresholds", model_thresholds.tolist()), dtype=float)
    return model, curve_scaler, thresholds, stats["mu"], stats["sd"], meta

def parse_jsonl(raw):
    records=[]
    for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip(): continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"Line {line_no}: invalid JSON ({e})")
    if not records: raise ValueError("No JSON records found.")
    required={"experiment_id","dataset_id","hyperparams","dataset","curves","labels"}
    for i,r in enumerate(records,1):
        missing=required-set(r)
        if missing: raise ValueError(f"Record {i} is missing: {', '.join(sorted(missing))}")
    return records

def final_diagnosis(rec, probs, thresholds):
    labels=load_labels()
    flagged={label:float(prob) for label,prob,thr in zip(labels,probs,thresholds) if prob>=thr}
    f=basic_features(rec)
    # Final evaluation rules documented in this repository.
    if rec["dataset"]["max_feature_target_corr"] >= 0.90:
        flagged["data_leakage"]=max(flagged.get("data_leakage",0.0), float(probs[labels.index("data_leakage")]))
    # A neural prediction for overfitting is retained only with corroborating evidence.
    if "overfitting" in flagged:
        val_loss=rec["curves"]["val_loss"]
        val_rise=(val_loss[-1]-min(val_loss)) if val_loss else 0
        corroborated=(f["gap"]>=0.08 or f["params_per_sample"]>=50 or val_rise>=0.05)
        if not corroborated: flagged.pop("overfitting",None)
    return sorted(flagged.items(), key=lambda x:-x[1])

def run_analysis(records):
    _,_,thresholds,tab_mu,tab_sd,_=get_engine()
    model,cs,*_=get_engine()
    _, probs=predict_records(model,cs,records,tab_mu,tab_sd)
    outputs=[]
    for rec,p in zip(records,probs):
        detected=final_diagnosis(rec,p,thresholds)
        # recommender expects the probability vector and threshold vector; pass effective thresholds
        effective=np.array(thresholds,copy=True)
        labels=load_labels()
        for label,_ in detected:
            if label=="data_leakage": effective[labels.index(label)]=min(effective[labels.index(label)], float(p[labels.index(label)]))
            if label=="overfitting": effective[labels.index(label)]=min(effective[labels.index(label)], float(p[labels.index(label)]))
        recs=recommend(rec,p,effective,top_k=4)
        # Align recommendation list with the final rules-based diagnosis.
        recs=[x for x in recs if x["label"] in dict(detected)]
        for label,confidence in detected:
            if label not in [x["label"] for x in recs]:
                kb = next((x for x in recommend(rec,p,np.zeros_like(thresholds),top_k=4) if x["label"]==label),None)
                if kb: recs.append(kb)
        outputs.append({"record":rec,"probabilities":p,"detected":detected,"recommendations":recs})
    return outputs

with st.sidebar:
    st.markdown("## 🛡️ ModelGuard")
    page=st.radio("Workspace",["Dashboard","Diagnose Runs","Model Information"])
    st.divider()
    st.caption("Model: diagnosis_model_mixed")
    st.caption("Hybrid inference: PyTorch + final evaluation rules")

st.markdown('<div class="hero"><h1>🛡️ ModelGuard</h1><p>AI Training Run Diagnosis & Repair Recommendations</p></div>',unsafe_allow_html=True)

if page=="Dashboard":
    try:
        _,_,thresholds,_,_,meta=get_engine()
        st.success("Diagnosis engine loaded successfully.")
        c1,c2,c3,c4=st.columns(4)
        for col,label,value in [(c1,"FAILURE TYPES",len(meta["labels"])),(c2,"INPUT MODALITIES","2"),(c3,"VALIDATION F1",f'{meta.get("val_f1",0):.3f}'),(c4,"FINAL FRESH MACRO-F1","0.853")]:
            col.markdown(f'<div class="kpi"><small>{label}</small><h2>{value}</h2></div>',unsafe_allow_html=True)
        st.write("")
        l,r=st.columns([1.15,1])
        with l:
            st.markdown('<div class="panel"><h3>What ModelGuard detects</h3><p>Overfitting · Underfitting · Divergence · Class imbalance</p><p>Label noise · Data leakage · Distribution shift</p><small>Multi-label diagnosis from 6-channel training curves and 16 tabular experiment features.</small></div>',unsafe_allow_html=True)
        with r:
            st.markdown('<div class="panel"><h3>How it works</h3><p>01 · Upload experiment records (.jsonl)</p><p>02 · Extract training-curve and dataset features</p><p>03 · Run trained PyTorch diagnosis model</p><p>04 · Apply final rules and rank evidence-backed fixes</p></div>',unsafe_allow_html=True)
        st.subheader("Project evaluation")
        st.write("The repository reports a fresh-shard macro-F1 of **0.853 ± 0.025** across five shards of 200 generated runs. This is the project's reported evaluation, not a live measurement from your uploaded file.")
        st.caption("Evaluation limitation: the repository notes these fresh shards use the same generator family, and the 'real' runs use four sklearn datasets with injected failures.")
    except Exception as e:
        st.error(f"Could not load ModelGuard engine: {e}")
        st.info("Check that the models/, configs/, evaluation/ and src/ folders are kept beside app.py.")

elif page=="Diagnose Runs":
    st.subheader("Diagnose ML training experiments")
    st.write("Upload the JSONL experiment records used by your ModelGuard pipeline.")
    uploaded=st.file_uploader("Choose a .jsonl file",type=["jsonl"])
    sample_path=ROOT/"dataset"/"raw"/"real_test.jsonl"
    use_sample=st.checkbox("Use included real_test.jsonl sample",value=uploaded is None and sample_path.exists())
    if st.button("Run ModelGuard Diagnosis",type="primary",use_container_width=True,disabled=(uploaded is None and not use_sample)):
        try:
            raw=uploaded.getvalue() if uploaded else sample_path.read_bytes()
            records=parse_jsonl(raw)
            with st.spinner(f"Diagnosing {len(records)} experiment(s)..."):
                results=run_analysis(records)
            st.session_state["analysis_results"]=results
            st.success(f"Analysis complete: {len(results)} experiment(s) processed.")
        except Exception as e:
            st.error(f"Analysis failed: {e}")
    results=st.session_state.get("analysis_results")
    if results:
        flagged=sum(bool(x["detected"]) for x in results)
        total_labels=sum(len(x["detected"]) for x in results)
        a,b,c=st.columns(3)
        a.metric("Runs analysed",len(results))
        b.metric("Runs with detected issues",flagged)
        c.metric("Total issue labels",total_labels)
        rows=[]
        for x in results:
            rows.append({"Experiment":x["record"]["experiment_id"],"Dataset ID":x["record"]["dataset_id"],
                         "Detected issues":", ".join(k for k,v in x["detected"]) or "Healthy",
                         "Top confidence":f'{max([v for k,v in x["detected"]],default=0):.0%}'})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        names=[x["record"]["experiment_id"] for x in results]
        selected=st.selectbox("Inspect experiment",names)
        item=next(x for x in results if x["record"]["experiment_id"]==selected)
        rec=item["record"]
        st.divider()
        st.markdown(f"### {rec['experiment_id']}")
        if not item["detected"]:
            st.success("No failure category crossed the configured decision rules for this run.")
        for label,confidence in item["detected"]:
            st.markdown(f"#### {label.replace('_',' ').title()} · {confidence:.0%}")
            detail=next((x for x in item["recommendations"] if x["label"]==label),None)
            if detail:
                st.write(detail["definition"])
                with st.expander("Evidence and recommended fixes",expanded=True):
                    st.markdown("**Evidence from this experiment**")
                    for ev in detail["evidence"]: st.write("• "+ev)
                    st.markdown("**Suggested fixes**")
                    for fix in detail["fixes"]: st.write("• "+fix)
        left,right=st.columns(2)
        with left:
            st.markdown("**Training vs validation loss**")
            st.line_chart(pd.DataFrame({"Train loss":rec["curves"]["train_loss"],"Validation loss":rec["curves"]["val_loss"]}))
        with right:
            st.markdown("**Training vs validation accuracy**")
            st.line_chart(pd.DataFrame({"Train accuracy":rec["curves"]["train_acc"],"Validation accuracy":rec["curves"]["val_acc"]}))
        st.markdown("**Experiment configuration**")
        st.json({"dataset":rec["dataset"],"hyperparameters":rec["hyperparams"]})
        export=[]
        for x in results:
            export.append({"experiment_id":x["record"]["experiment_id"],
                           "detected":[{"label":k,"confidence":v} for k,v in x["detected"]],
                           "recommendations":x["recommendations"]})
        st.download_button("Download diagnosis report (JSON)",json.dumps(export,indent=2),
                           file_name="modelguard_diagnosis_report.json",mime="application/json")

else:
    st.subheader("Model information")
    try:
        _,_,thresholds,_,_,meta=get_engine()
        st.markdown("**Architecture**")
        st.write("1D CNN over six training-curve channels + MLP over 16 tabular features → fused multi-label classification head.")
        st.markdown("**Labels and final thresholds**")
        st.dataframe(pd.DataFrame({"Failure type":meta["labels"],"Decision threshold":thresholds}),use_container_width=True,hide_index=True)
        st.markdown("**Evaluation file**")
        if FINAL_RESULTS.exists():
            st.json(json.loads(FINAL_RESULTS.read_text()))
        st.markdown("**Important project limitations**")
        st.warning("The repository states that thresholds and rules were developed on real_test and checked on fresh shards from the same generator family. It also notes the model was not retrained after those changes, and that overfitting is the weakest label.")
    except Exception as e:
        st.error(str(e))

st.caption("ModelGuard_v2 · Research prototype · Diagnoses ML training runs; it does not certify model safety.")
