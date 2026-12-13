import io, re, json, zipfile, hashlib, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from Bio.SeqUtils import gc_fraction, molecular_weight
from Bio.Seq import Seq

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report, roc_auc_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance
import joblib

warnings.filterwarnings("ignore")
st.set_page_config(page_title="AMR BioPrep + ML Studio", page_icon="🧬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#071421 0%,#0b1d2b 48%,#102a35 100%); color:#edf6f6;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif; color:#efffff;}
[data-testid="stSidebar"] {background:#091925; border-right:1px solid #1d4350;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#102b39,#123744);padding:16px;border:1px solid #245463;border-radius:16px;}
div[data-testid="stTabs"] button {font-weight:700;}
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {border-radius:12px;font-weight:700;}
div[data-testid="stFileUploader"] {background:#102b39;border:1px dashed #3c7882;border-radius:14px;padding:10px;}
.hero {padding:28px 30px;border:1px solid #245463;border-radius:22px;background:radial-gradient(circle at 90% 5%,#1d5960 0,#123543 32%,#102634 78%);margin-bottom:18px;}
.hero p {color:#b9d4d8;font-size:1.05rem;}
.pill {display:inline-block;padding:5px 11px;border-radius:30px;background:#174d52;color:#9ff5d4;font-size:12px;font-weight:700;letter-spacing:.06em;}
.info-card {background:#102b39;border:1px solid #245463;border-radius:15px;padding:16px;height:100%;}
.small-muted {color:#a9c3c9;font-size:.9rem;}
.warning-card {background:#392b18;border:1px solid #88652b;border-radius:14px;padding:14px;color:#ffe2a6;}
.success-card {background:#10372f;border:1px solid #27745d;border-radius:14px;padding:14px;color:#b7f5d9;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <span class="pill">BIOINFORMATICS • QUALITY CONTROL • MACHINE LEARNING</span>
 <h1>🧬 AMR BioPrep + ML Studio</h1>
 <p>Turn raw microbial sequences into quality-controlled features, understand what every feature means, explore patterns, and train an explainable resistance-classification model when valid labels are available.</p>
</div>
""", unsafe_allow_html=True)

# ---------- helpers ----------
IUPAC = set("ACGTRYSWKMBDHVN")
BASES = "ACGT"

def read_table(upload):
    name = upload.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(upload)
    return pd.read_csv(upload)

def parse_fasta(text):
    records, header, chunks = [], None, []
    for line in text.splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith(">"):
            if header is not None: records.append((header, "".join(chunks)))
            header=line[1:].strip() or f"sequence_{len(records)+1}"
            chunks=[]
        else:
            if header is None:
                header=f"sequence_{len(records)+1}"
            chunks.append(line)
    if header is not None: records.append((header, "".join(chunks)))
    return records

def clean_seq(s):
    if pd.isna(s): return ""
    return re.sub(r"[\s\-.*0-9]", "", str(s).upper())

def seq_features(seq, k=3):
    n=len(seq)
    valid_chars=set(seq) <= IUPAC if n else False
    amb=sum(c not in BASES for c in seq)
    counts={b:seq.count(b) for b in BASES}
    out={"sequence_length":n,"gc_percent":round(100*gc_fraction(seq, ambiguous="weighted"),4) if n and valid_chars else np.nan,
         "at_percent":round(100*(counts["A"]+counts["T"])/n,4) if n else np.nan,
         "ambiguous_count":amb,"ambiguous_percent":round(100*amb/n,4) if n else np.nan,
         "n_count":seq.count("N"),"valid_iupac":valid_chars}
    for b in BASES:
        out[f"{b}_count"]=counts[b]
        out[f"{b}_percent"]=round(100*counts[b]/n,4) if n else np.nan
    out["molecular_weight_Da"] = molecular_weight(Seq(seq), seq_type="DNA") if n and set(seq)<=set(BASES) else np.nan
    for i in range(4**k):
        word=np.base_repr(i,base=4).zfill(k)
        mer="".join(BASES[int(x)] for x in word)
        out[f"kmer_{mer}"]=round(sum(seq[j:j+k]==mer for j in range(max(0,n-k+1)))/max(1,n-k+1),6)
    return out

def preprocess_records(records, min_len, max_amb, k, remove_duplicates):
    rows=[]; seen={}; rejected=[]
    for rid, raw in records:
        seq=clean_seq(raw)
        reasons=[]
        if not seq: reasons.append("Empty sequence")
        if len(seq)<min_len: reasons.append(f"Length below minimum ({min_len})")
        invalid=sorted(set(seq)-IUPAC)
        if invalid: reasons.append("Invalid characters: "+",".join(invalid))
        amb_pct=100*sum(c not in BASES for c in seq)/len(seq) if seq else 100
        if amb_pct>max_amb: reasons.append(f"Ambiguous bases {amb_pct:.2f}% exceed limit")
        if reasons:
            rejected.append({"record_id":rid,"cleaned_sequence":seq,"rejection_reason":"; ".join(reasons)})
            continue
        digest=hashlib.sha256(seq.encode()).hexdigest()
        if remove_duplicates and digest in seen:
            rejected.append({"record_id":rid,"cleaned_sequence":seq,"rejection_reason":f"Duplicate of {seen[digest]}"})
            continue
        seen[digest]=rid
        feat=seq_features(seq,k)
        rows.append({"record_id":rid,"sequence":seq,**feat})
    return pd.DataFrame(rows),pd.DataFrame(rejected)

def safe_numeric_features(df, target, id_cols, seq_cols):
    excluded=set([target]+list(id_cols)+list(seq_cols))
    X=df.drop(columns=[c for c in excluded if c in df.columns], errors="ignore").copy()
    # Remove obvious free-text/high-cardinality identifiers from automatic model inputs.
    for c in list(X.columns):
        if X[c].dtype=="object" and X[c].nunique(dropna=True)>max(30, int(.5*len(X))):
            X=X.drop(columns=c)
    return X

def make_classifier(name, seed):
    if name=="Random Forest":
        return RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=seed, n_jobs=-1, min_samples_leaf=2)
    if name=="Extra Trees":
        return ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=seed, n_jobs=-1, min_samples_leaf=2)
    if name=="Logistic Regression":
        return LogisticRegression(max_iter=3000, class_weight="balanced")
    return HistGradientBoostingClassifier(max_iter=180, learning_rate=.08, random_state=seed)

def pipeline_for(model, X):
    numeric=list(X.select_dtypes(include=np.number).columns)
    categorical=[c for c in X.columns if c not in numeric]
    transformers=[]
    if numeric:
        transformers.append(("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric))
    if categorical:
        transformers.append(("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical))
    return Pipeline([("prep",ColumnTransformer(transformers,remainder="drop")),("model",model)])

def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")

def feature_guide():
    return pd.DataFrame([
    ["sequence_length","Number of nucleotides in the sequence.","Length distribution; detect truncated or unusually long records.","Length alone does not prove a resistance function."],
    ["gc_percent","Percentage of G and C bases; ambiguity codes are weighted when possible.","Compare sequence composition across genes/species; identify outliers.","Species and gene identity strongly influence GC; not a direct resistance marker."],
    ["at_percent","Percentage of A and T bases.","Composition comparison and basic sequence QC.","Usually complementary to GC%; not a resistance phenotype."],
    ["ambiguous_percent","Fraction of non-ACGT symbols, including IUPAC ambiguity codes.","Sequence uncertainty / assembly quality screening.","High ambiguity can reduce confidence; threshold depends on sequencing context."],
    ["molecular_weight_Da","Approximate molecular mass of an unambiguous DNA sequence.","Basic physicochemical descriptor and data validation.","Not a resistance predictor; omitted for ambiguous sequences."],
    ["A/C/G/T counts and percentages","Base composition counts and relative frequencies.","Detect composition bias and compare sequences.","Highly correlated with length and GC; avoid overinterpreting."],
    ["kmer_*","Normalized frequency of each contiguous k-length DNA word.","Sequence-pattern representation for ML, clustering, similarity exploration.","K-mers are statistical features, not gene annotation or proof of a resistance mechanism."],
    ["valid_iupac","Whether every character belongs to the accepted DNA IUPAC alphabet.","Validation flag for downstream analysis.","A valid alphabet does not establish biological correctness."]
    ],columns=["feature","what_it_means","where_it_is_used","interpretation_limit"])

# ---------- sidebar ----------
st.sidebar.markdown("## ⚙️ Workspace")
mode=st.sidebar.radio("Choose workflow",["Sequence preprocessing","Analyze feature file","About this platform"])
st.sidebar.caption("Recommended: preprocess first, inspect QC, then use the labelled feature matrix in ML Lab.")

if "features" not in st.session_state: st.session_state.features=None
if "rejected" not in st.session_state: st.session_state.rejected=None
if "model_bundle" not in st.session_state: st.session_state.model_bundle=None
if "predictions" not in st.session_state: st.session_state.predictions=None

if mode=="Sequence preprocessing":
    st.subheader("01 / Import & preprocess")
    left,right=st.columns([1.15,1])
    with left:
        up=st.file_uploader("Upload sequence data",type=["csv","xlsx","xls","fasta","fa","fna","fas"],key="seq_upload")
        pasted=st.text_area("Or paste FASTA / raw sequences",height=135,placeholder=">isolate_001 blaTEM\nATG...")
    with right:
        st.markdown('<div class="info-card"><b>Supported inputs</b><p class="small-muted">FASTA / FNA / FAS • CSV • Excel</p><hr><b>Output</b><p class="small-muted">One row per retained sequence, with QC flags and sequence-derived numeric features. Rejected records are retained in a separate audit table.</p></div>',unsafe_allow_html=True)
        id_col=seq_col=None
        source_df=None
        if up and up.name.lower().endswith((".csv",".xlsx",".xls")):
            try:
                source_df=read_table(up)
                st.success(f"Loaded {len(source_df):,} rows × {len(source_df.columns)} columns")
                id_col=st.selectbox("Record / isolate ID column",["(row number)"]+list(source_df.columns))
                seq_col=st.selectbox("DNA sequence column",list(source_df.columns))
            except Exception as e: st.error(f"Could not read file: {e}")
    st.markdown("#### Quality-control settings")
    c1,c2,c3,c4=st.columns(4)
    min_len=c1.number_input("Minimum length",min_value=1,max_value=100000,value=50,step=10)
    max_amb=c2.slider("Maximum ambiguous bases (%)",0,50,5)
    k=c3.selectbox("K-mer size", [1,2,3,4],index=2)
    dedup=c4.toggle("Remove exact duplicates",value=True)
    run=st.button("🧬 Run preprocessing",type="primary",use_container_width=True)
    if run:
        records=[]
        if up and up.name.lower().endswith((".fasta",".fa",".fna",".fas")):
            try:
                text=up.getvalue().decode("utf-8",errors="replace")
                records=parse_fasta(text)
            except Exception as e: st.error(str(e))
        elif source_df is not None and seq_col:
            for ix,row in source_df.iterrows():
                rid=str(row[id_col]) if id_col and id_col!="(row number)" else str(ix+1)
                records.append((rid,row[seq_col]))
        elif pasted.strip():
            if ">" in pasted: records=parse_fasta(pasted)
            else: records=[(f"sequence_{i+1}",line.strip()) for i,line in enumerate(pasted.splitlines()) if line.strip()]
        else:
            st.error("Upload a file or paste sequence data.")
        if records:
            feat,rej=preprocess_records(records,int(min_len),float(max_amb),int(k),dedup)
            st.session_state.features=feat
            st.session_state.rejected=rej
            st.session_state.model_bundle=None
            st.session_state.predictions=None
            st.success(f"Preprocessing complete: retained {len(feat):,}; rejected {len(rej):,}.")
    feat=st.session_state.features
    rej=st.session_state.rejected
    if feat is not None:
        st.divider()
        st.subheader("02 / Quality-control results")
        total=len(feat)+(len(rej) if rej is not None else 0)
        a,b,c,d=st.columns(4)
        a.metric("Input records",f"{total:,}")
        b.metric("Accepted",f"{len(feat):,}",delta=f"{len(feat)/max(total,1)*100:.1f}%")
        c.metric("Rejected",f"{len(rej) if rej is not None else 0:,}")
        d.metric("Features",f"{max(0,len(feat.columns)-2):,}")
        t1,t2,t3=st.tabs(["Feature matrix","Rejected records","QC visualizations"])
        with t1:
            st.dataframe(feat.head(1000),use_container_width=True)
            st.download_button("⬇️ Download feature matrix CSV",to_csv_bytes(feat),"AMR_preprocessed_features.csv","text/csv")
        with t2:
            if rej is not None and len(rej):
                st.dataframe(rej,use_container_width=True)
                st.download_button("⬇️ Download rejection audit",to_csv_bytes(rej),"AMR_rejected_records.csv","text/csv")
            else: st.success("No records were rejected.")
        with t3:
            p,q=st.columns(2)
            with p:
                fig,ax=plt.subplots(); sns.histplot(feat["sequence_length"],kde=True,ax=ax); ax.set_title("Sequence length distribution"); st.pyplot(fig); plt.close(fig)
            with q:
                fig,ax=plt.subplots(); sns.histplot(feat["gc_percent"].dropna(),kde=True,ax=ax); ax.set_title("GC% distribution"); st.pyplot(fig); plt.close(fig)
            if len(feat)>1:
                num=feat.select_dtypes(include=np.number)
                fig,ax=plt.subplots(figsize=(10,5)); sns.heatmap(num.corr(),cmap="vlag",center=0,ax=ax); ax.set_title("Feature correlation (numeric features)"); st.pyplot(fig); plt.close(fig)
        st.info("Next step: open **Analyze feature file** → ML Lab. Add a verified resistance label column (for example, one antibiotic's R/S result) before supervised prediction.")

elif mode=="Analyze feature file":
    st.subheader("03 / Analyze an existing preprocessing output")
    st.caption("Upload a previously exported feature matrix. The app can explain features, run exploratory analysis, and train/evaluate a model if a valid target label is present.")
    file=st.file_uploader("Upload preprocessed CSV / Excel feature matrix",type=["csv","xlsx","xls"],key="feature_upload")
    df=None
    if file:
        try:
            df=read_table(file)
            st.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
            st.dataframe(df.head(8),use_container_width=True)
        except Exception as e: st.error(f"Read error: {e}")
    if df is not None:
        tabs=st.tabs(["Feature meaning","Explore & patterns","ML Lab","Prediction"])
        with tabs[0]:
            guide=feature_guide()
            st.dataframe(guide,use_container_width=True,hide_index=True)
            st.markdown("**How to use the output**")
            st.markdown("""
            - **QC / sequence review:** use `sequence_length`, `ambiguous_percent`, and `valid_iupac` to screen records before downstream analysis.
            - **Comparative genomics:** use GC%, nucleotide composition, and k-mers to compare sequence composition or build exploratory representations.
            - **Machine learning:** use numeric k-mer/composition features as candidate predictors only when each row has a trusted phenotype label and a clear isolate/sample identity.
            - **Traceability:** keep `record_id`, original sequence, rejection audit, source accession, species, and antibiotic metadata alongside the feature matrix; exclude identifiers and raw sequence text from model inputs.
            """)
        with tabs[1]:
            numeric=df.select_dtypes(include=np.number)
            if numeric.empty: st.warning("No numeric features found.")
            else:
                chosen=st.selectbox("Choose feature to inspect",list(numeric.columns))
                fig,ax=plt.subplots(); sns.histplot(numeric[chosen].dropna(),kde=True,ax=ax); ax.set_title(f"Distribution: {chosen}"); st.pyplot(fig); plt.close(fig)
                if len(numeric.columns)>1:
                    fig,ax=plt.subplots(figsize=(10,5)); sns.heatmap(numeric.corr(),cmap="vlag",center=0,ax=ax); ax.set_title("Correlation map"); st.pyplot(fig); plt.close(fig)
            if "species" in df.columns:
                st.markdown("**Records by species**"); st.bar_chart(df["species"].value_counts())
            st.caption("Exploratory associations are not causal evidence and do not establish antimicrobial resistance.")
        with tabs[2]:
            st.markdown("#### Supervised model training")
            st.markdown('<div class="warning-card"><b>Scientific requirement:</b> choose a verified phenotype label for one antibiotic at a time (e.g., susceptible vs resistant). Do not use accession, isolate ID, raw sequence, post-outcome fields, or duplicated rows as predictors. Split by isolate/patient or study where possible to prevent leakage.</div>',unsafe_allow_html=True)
            target=st.selectbox("Resistance phenotype / target column",["— choose target —"]+list(df.columns))
            if target!="— choose target —":
                labels=df[target].dropna().astype(str).str.strip()
                st.write("Observed target classes:",labels.value_counts().to_dict())
                id_candidates=[c for c in df.columns if any(x in c.lower() for x in ["id","accession","sample","isolate","record","sequence"])]
                id_cols=st.multiselect("Columns to exclude as identifiers / leakage",id_candidates,default=id_candidates)
                seq_cols=[c for c in df.columns if c.lower() in ["sequence","dna_sequence","gene_sequence","raw_sequence"]]
                X=safe_numeric_features(df,target,id_cols,seq_cols)
                if X.empty: st.warning("No usable predictor columns remain after exclusions.")
                else:
                    chosen_features=st.multiselect("Predictor features",list(X.columns),default=list(X.select_dtypes(include=np.number).columns))
                    X=X[chosen_features]
                    model_name=st.selectbox("Algorithm",["Random Forest","Extra Trees","Logistic Regression","Histogram Gradient Boosting"])
                    test_size=st.slider("Test-set fraction",0.15,0.4,0.25,0.05)
                    seed=st.number_input("Random seed",0,9999,42)
                    st.caption(f"Training rows available: {int(df[target].notna().sum())}; selected predictors: {len(chosen_features)}")
                    if st.button("🚀 Train and evaluate model",type="primary"):
                        work=df.loc[df[target].notna(),[target]+chosen_features].copy()
                        y=work[target].astype(str).str.strip()
                        Xw=work[chosen_features]
                        counts=y.value_counts()
                        if len(counts)<2 or counts.min()<3:
                            st.error("Need at least two classes and preferably ≥3 examples in every class. Add more labelled isolates or revise the target.")
                        else:
                            try:
                                Xtr,Xte,ytr,yte=train_test_split(Xw,y,test_size=test_size,random_state=int(seed),stratify=y)
                                pipe=pipeline_for(make_classifier(model_name,int(seed)),Xw)
                                pipe.fit(Xtr,ytr)
                                pred=pipe.predict(Xte)
                                metrics={"Accuracy":accuracy_score(yte,pred),"Balanced accuracy":balanced_accuracy_score(yte,pred),
                                         "Precision (macro)":precision_score(yte,pred,average="macro",zero_division=0),
                                         "Recall (macro)":recall_score(yte,pred,average="macro",zero_division=0),
                                         "F1 (macro)":f1_score(yte,pred,average="macro",zero_division=0)}
                                try:
                                    probs=pipe.predict_proba(Xte)
                                    if len(np.unique(yte))==2:
                                        metrics["ROC-AUC"]=roc_auc_score((yte==pipe.classes_[1]).astype(int),probs[:,1])
                                except Exception: probs=None
                                st.session_state.model_bundle={"pipeline":pipe,"features":chosen_features,"target":target,"classes":list(pipe.classes_),"model_name":model_name}
                                st.session_state.predictions=None
                                st.success("Model trained. Treat the held-out score as preliminary unless the split is isolate-/study-independent.")
                                mcols=st.columns(len(metrics))
                                for col,(name,val) in zip(mcols,metrics.items()): col.metric(name,f"{val:.3f}")
                                cm=confusion_matrix(yte,pred,labels=pipe.classes_)
                                fig,ax=plt.subplots(); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=pipe.classes_,yticklabels=pipe.classes_,ax=ax); ax.set_xlabel("Predicted"); ax.set_ylabel("Observed"); ax.set_title("Confusion matrix"); st.pyplot(fig); plt.close(fig)
                                st.markdown("**Class-wise report**")
                                st.dataframe(pd.DataFrame(classification_report(yte,pred,output_dict=True,zero_division=0)).T,use_container_width=True)
                                st.session_state["last_eval"]={"metrics":metrics,"y_test":yte.tolist(),"y_pred":pred.tolist()}
                            except Exception as e: st.error(f"Training failed: {e}")
            else:
                st.info("Select the column containing experimentally measured susceptibility results. Example: `amoxicillin_result` with values S/R, or a harmonized susceptible/resistant label.")
        with tabs[3]:
            bundle=st.session_state.model_bundle
            if not bundle:
                st.info("Train a model in the ML Lab first. The trained model remains available during this app session.")
            else:
                st.success(f"Ready for prediction • {bundle['model_name']} • target: {bundle['target']}")
                predfile=st.file_uploader("Upload new preprocessed feature matrix for prediction",type=["csv","xlsx","xls"],key="predict_upload")
                if predfile:
                    newdf=read_table(predfile)
                    missing=[c for c in bundle["features"] if c not in newdf.columns]
                    if missing: st.error("Required feature columns missing: "+", ".join(missing))
                    else:
                        if st.button("🔮 Predict resistance class"):
                            pred=bundle["pipeline"].predict(newdf[bundle["features"]])
                            out=newdf.copy()
                            out["predicted_"+bundle["target"]]=pred
                            try:
                                pp=bundle["pipeline"].predict_proba(newdf[bundle["features"]])
                                for j,cl in enumerate(bundle["classes"]): out[f"probability_{cl}"]=pp[:,j]
                            except Exception: pass
                            st.session_state.predictions=out
                if st.session_state.predictions is not None:
                    st.dataframe(st.session_state.predictions.head(100),use_container_width=True)
                    st.download_button("⬇️ Download prediction output",to_csv_bytes(st.session_state.predictions),"AMR_model_predictions.csv","text/csv")
                    st.markdown('<div class="warning-card">Predictions are computational estimates, not laboratory AST results or clinical recommendations. Validate externally on independent isolates and report uncertainty before any scientific or operational use.</div>',unsafe_allow_html=True)
                model_bytes=io.BytesIO()
                joblib.dump(bundle,model_bytes)
                st.download_button("⬇️ Download trained model (.joblib)",model_bytes.getvalue(),"AMR_trained_model.joblib","application/octet-stream")
        st.divider()
        st.subheader("04 / Output file interpretation")
        st.markdown("""
        | Output | What it contains | Where it is used |
        |---|---|---|
        | `AMR_preprocessed_features.csv` | Accepted sequences + calculated sequence features | EDA, feature selection, clustering, labelled ML |
        | `AMR_rejected_records.csv` | Failed QC records and explicit rejection reasons | Data-quality audit; recover or resequence records |
        | `AMR_model_predictions.csv` | Input rows + predicted class + class probabilities (when supported) | Prioritization for follow-up research, not clinical AST |
        | `AMR_trained_model.joblib` | Fitted preprocessing + ML pipeline and expected feature list | Reuse the same model on compatible future feature files |
        """)
else:
    st.subheader("Platform guide")
    st.markdown("""
    ### What this application does
    1. **Preprocessing:** standardizes sequence strings, checks alphabet/length/ambiguity, removes exact duplicates, and calculates interpretable sequence features.
    2. **Exploratory analysis:** visualizes sequence quality, feature distributions, and correlations.
    3. **Supervised ML:** learns a mapping from sequence-derived features to a measured resistance phenotype only when labelled training examples are supplied.
    4. **Prediction:** applies the fitted pipeline to a compatible new feature matrix and exports predicted classes and probabilities.
    5. **Auditability:** retains rejected rows and explicit QC reasons instead of silently discarding data.

    ### What it does NOT do
    - It does not identify AMR genes or mutations by sequence alignment/annotation.
    - It does not infer a laboratory susceptibility result from unlabeled sequences.
    - It does not replace broth microdilution, disk diffusion, or validated clinical AST.
    - It does not establish causality or guarantee generalization to a new species, hospital, country, or sequencing platform.

    ### Recommended research workflow
    `Raw sequence → QC → feature matrix → attach verified AST label → isolate/study-aware split → train → evaluate → independent validation → cautious prediction`

    ### Minimum dataset checklist for meaningful AMR classification
    - A unique isolate/sample identifier and species.
    - A defined antibiotic (one target at a time).
    - Experimentally measured phenotype (S/I/R or MIC) with standard/version and date.
    - Multiple independent isolates in every class.
    - No repeated isolate across train and test; preferably hold out an entire study/site for external validation.
    - Metadata documenting source, geography, year, assay, and missingness.
    """)

st.markdown("---")
st.caption("AMR BioPrep + ML Studio • Research and educational use • Verify data provenance, phenotype definitions, and external validation before interpreting predictions.")
