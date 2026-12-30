import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import numpy as np
import io
import docx
from docx.shared import Inches
from datetime import datetime
import scipy.stats as stats  

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Gloss Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# View 1 Background CSS
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(270deg, #ffffff, #f0f9ff, #e0f2fe, #fef3c7, #ecfeff);
        background-size: 800% 800%;
        animation: gradientBG 20s ease infinite;
    }
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    [data-testid="stSidebar"] {background-color: #f6f8fa;}
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# LOAD DATA & CLEANING
# =========================
st.title("📊 Gloss SPC Dashboard (LAB vs LINE)")

st.markdown("### 📂 Upload Source Data")
st.caption(
    "Upload the two required source files and the optional Gloss Control Limit file. "
    "Supported formats: Excel (.xlsx/.xls) and CSV (.csv)."
)

upload_col1, upload_col2, upload_col3 = st.columns(3)

with upload_col1:
    prod_upload = st.file_uploader(
        "1️⃣ Production Data Merge Result",
        type=["xlsx", "xls", "csv"],
        key="prod_upload",
        help="Expected source: Production_Data_Merge_Result.xlsx"
    )

with upload_col2:
    lab_upload = st.file_uploader(
        "2️⃣ 塗料檢驗報告",
        type=["xlsx", "xls", "csv"],
        key="lab_upload",
        help="Expected source: 塗料檢驗報告.xlsx"
    )

with upload_col3:
    control_upload = st.file_uploader("3️⃣ Gloss Control Limit (optional)", type=["xlsx", "xls", "csv"], key="gloss_control_upload")
    st.download_button("Download control limit template (CSV)", b"Color_code,Control Date,LAB Before control LCL,LAB Before control UCL,Before control Gloss Line LCL,Before control Gloss Line UCL,After control Gloss Lab LCL,After control Gloss Lab UCL,After control Gloss Line LCL,After control Gloss Line UCL\n", "Gloss_Control_Limit_Template.csv", "text/csv")

@st.cache_data(show_spinner=False)
def read_uploaded_dataset(file_name, file_bytes):
    """Read an uploaded Excel/CSV file from memory."""
    suffix = file_name.lower().rsplit(".", 1)[-1]
    buffer = io.BytesIO(file_bytes)

    if suffix in ["xlsx", "xls"]:
        return pd.read_excel(buffer)
    elif suffix == "csv":
        try:
            return pd.read_csv(buffer, encoding="utf-8-sig")
        except UnicodeDecodeError:
            buffer.seek(0)
            return pd.read_csv(buffer, encoding="big5")
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

if prod_upload is None or lab_upload is None:
    st.info("⬆️ Please upload both source files to start the analysis.")
    st.stop()

try:
    df_raw = read_uploaded_dataset(prod_upload.name, prod_upload.getvalue())
    df_lab_raw = read_uploaded_dataset(lab_upload.name, lab_upload.getvalue())
except Exception as e:
    st.error(f"❌ Unable to read the uploaded file(s): {e}")
    st.stop()

if df_raw.empty:
    st.error("❌ Production Data file is empty. Please check the uploaded file.")
    st.stop()

if df_lab_raw.empty:
    st.warning("⚠️ 塗料檢驗報告 is empty. Batch input dates may use production-date fallback logic.")

st.success(
    f"✅ Files loaded successfully | "
    f"Production Data: {len(df_raw):,} rows | "
    f"塗料檢驗報告: {len(df_lab_raw):,} rows"
)

CONTROL_COLUMNS = ["Color_code", "Control_Date", "LAB_LCL", "LAB_UCL", "LINE_LCL", "LINE_UCL"]
BEFORE_COLUMNS = ["BEFORE_" + name for name in CONTROL_COLUMNS[2:]]

def normalize_gloss_control_headers(frame):
    aliases = {
        "colorcode": "Color_code",
        "controldate": "Control_Date",
        "lablcl": "LAB_LCL", "glosslablcl": "LAB_LCL",
        "labucl": "LAB_UCL", "glosslabucl": "LAB_UCL",
        "linelcl": "LINE_LCL", "glosslinelcl": "LINE_LCL",
        "lineucl": "LINE_UCL", "glosslineucl": "LINE_UCL",
    }
    for key in CONTROL_COLUMNS[2:]:
        side, bound = key.lower().split("_")
        for phase, dest in (("before", "BEFORE_" + key), ("after", key)):
            for token in (side, "gloss" + side, side + "gloss"):
                for prefix in (phase + "control", phase):
                    aliases[prefix + token + bound] = dest
                    aliases[token + prefix + bound] = dest
                    aliases[token + bound + prefix] = dest
    result = frame.copy()
    result.columns = [aliases.get(''.join(c for c in str(col).casefold() if c.isalnum()), str(col).strip()) for col in result.columns]
    return result


control_registry = pd.DataFrame(columns=CONTROL_COLUMNS)
if control_upload is not None:
    try:
        registry = read_uploaded_dataset(control_upload.name, control_upload.getvalue()).copy()
        registry = normalize_gloss_control_headers(registry)
        missing = set(CONTROL_COLUMNS) - set(registry.columns)
        if missing or registry.columns.duplicated().any():
            raise ValueError(f"Missing or duplicate headers: {sorted(missing)}")
        supplied = set(BEFORE_COLUMNS).intersection(registry.columns)
        if supplied and len(supplied) != len(BEFORE_COLUMNS):
            raise ValueError(f"Missing Phase I columns: {sorted(set(BEFORE_COLUMNS) - supplied)}")
        registry = registry.reindex(columns=CONTROL_COLUMNS + BEFORE_COLUMNS).dropna(how="all").copy()
        has_history = registry[BEFORE_COLUMNS].notna().any(axis=1)
        registry["Color_code"] = registry["Color_code"].astype("string").str.strip().str.upper()
        registry["Control_Date"] = pd.to_datetime(registry["Control_Date"], errors="coerce").dt.normalize()
        for c in CONTROL_COLUMNS[2:] + BEFORE_COLUMNS:
            registry[c] = pd.to_numeric(registry[c], errors="coerce")
        invalid = (registry["Color_code"].isna() | registry["Color_code"].isin(["", "NAN", "NONE", "NULL"]) | registry["Control_Date"].isna() | ~np.isfinite(registry[CONTROL_COLUMNS[2:]]).all(axis=1) | (registry.LAB_LCL >= registry.LAB_UCL) | (registry.LINE_LCL >= registry.LINE_UCL) | registry["Color_code"].duplicated(keep=False))
        invalid |= has_history & (
            ~np.isfinite(registry[BEFORE_COLUMNS]).all(axis=1)
            | (registry.BEFORE_LAB_LCL >= registry.BEFORE_LAB_UCL)
            | (registry.BEFORE_LINE_LCL >= registry.BEFORE_LINE_UCL)
        )
        if invalid.any():
            st.error("Control registry contains invalid or duplicate rows. Correct the file; automatic KPI is disabled.")
            st.dataframe(registry.loc[invalid], hide_index=True)
        else:
            control_registry = registry
            st.success(f"Gloss registry: {len(control_registry)} controlled paint codes")
    except Exception as e:
        st.error(f"Cannot read Gloss Control Limit: {e}. Manual mode remains available.")


def registry_kpi(frame, lab_dates, registry, source, target, batch_col, paint_col, date_col, lab_col):
    rows, audits = [], []
    for entry in registry.itertuples(index=False):
        part = frame[frame[paint_col].astype(str).str.strip().str.upper() == entry.Color_code].copy()
        part['Batch_Date'] = part[batch_col].map(lab_dates)
        part['Batch_Date'] = pd.to_datetime(part['Batch_Date']).fillna(part.groupby(batch_col)[date_col].transform('min'))
        batches = part.groupby(batch_col, as_index=False).agg(Batch_Date=('Batch_Date','min'), First_Production_Date=(date_col,'min')).sort_values(['Batch_Date','First_Production_Date',batch_col])
        pairs = part[np.isfinite(part[lab_col]) & np.isfinite(part['LINE_Gloss'])]
        values = pairs.groupby(batch_col, as_index=False).agg(LAB=(lab_col,'mean'),LINE=('LINE_Gloss','mean'))
        audit = batches.merge(values,on=batch_col,how='left')
        audit['Period'] = np.where(audit.Batch_Date < entry.Control_Date,'Before','After')
        lcl,ucl = getattr(entry,source+'_LCL'),getattr(entry,source+'_UCL')
        valid = audit[['LAB','LINE']].notna().all(axis=1)
        after = audit.Period.eq('After')
        ooc = after & valid & ((audit[source] < lcl) | (audit[source] > ucl))
        audit['Result'] = np.select([~after,~valid,ooc],['Not evaluated','Missing pair','OOC'],default='In control')
        audit['Color_code']=entry.Color_code; audit['LCL']=lcl; audit['UCL']=ucl
        row={'Color_code':entry.Color_code,'Control_Date':entry.Control_Date.date(),'LCL':lcl,'UCL':ucl}
        row['Before N']=int(audit.Period.eq('Before').sum())
        n=int((after & valid).sum()); k=int(ooc.sum())
        row.update({'After N':n,'After OOC':k,'After OOC (%)':100*k/n if n else np.nan})
        row['KPI']='No Data' if not row['After N'] else ('Achieved' if row['After OOC (%)']<=target else 'Not Achieved')
        rows.append(row); audits.append(audit)
    return pd.DataFrame(rows), pd.concat(audits,ignore_index=True) if audits else pd.DataFrame()


def show_registry_kpi(frame, lab_raw, registry, batch_col, paint_col, date_col, lab_col, manual_before=None):
    if batch_col != 'TOPPAINT_BATCH_NO':
        st.warning('Actual paint batch numbers required for automatic KPI.'); return
    dates = {}
    if {'製造批號','檢驗日期'}.issubset(lab_raw.columns):
        d=lab_raw[['製造批號','檢驗日期']].dropna().copy()
        d['製造批號']=d['製造批號'].astype(str).str.strip()
        d['檢驗日期']=pd.to_datetime(d['檢驗日期'],errors='coerce')
        dates=d.groupby('製造批號')['檢驗日期'].min().to_dict()
    target=st.number_input('OOC target (%) — LAB & LINE',0.,100.,5.,0.5,key='registry_target')
    st.metric('Registered / selected codes', len(registry))
    logic=('KPI uses only batches dated on or after the registered Control Date. '
           'Earlier batches are historical and NOT evaluated. Batch date = earliest inspection date '
           '(fallback: first production date). One valid paired LAB/LINE batch mean per paint batch. '
           'Value = LCL or UCL is IN CONTROL; OOC only when Value < LCL or Value > UCL. No 3-Sigma. '
           'All valid post-control batches are included, even without historical data.')
    st.caption(logic)
    report=docx.Document(); report.add_heading('光澤管制成效 KPI — LAB & LINE',0)
    report.add_paragraph(f'OOC target ≤ {target:.2f}%'); report.add_paragraph(logic)
    def add_table(frame):
        table=report.add_table(rows=1,cols=len(frame.columns)); table.style='Table Grid'
        for cell,col in zip(table.rows[0].cells,frame.columns): cell.text=str(col)
        for row in frame.itertuples(index=False,name=None):
            for cell,v in zip(table.add_row().cells,row):
                cell.text='—' if pd.isna(v) else f'{v:.2f}' if isinstance(v,(float,np.floating)) else str(v)
    summaries={}; audits={}; traces=[]
    for panel,source in zip(st.columns(2),['LAB','LINE']):
        summary,audit=registry_kpi(frame,dates,registry,source,target,batch_col,paint_col,date_col,lab_col)
        summaries[source]=summary; audits[source]=audit
        evaluated=int(summary['After N'].gt(0).sum()); achieved=int(summary.KPI.eq('Achieved').sum())
        achievement=100*achieved/evaluated if evaluated else np.nan
        with panel:
            st.subheader(f'{source} KPI'); c1,c2,c3=st.columns(3)
            c1.metric('Achieved',achieved); c2.metric('Not achieved',evaluated-achieved); c3.metric('No data',len(summary)-evaluated)
            st.metric('Achievement among evaluated codes',f'{achievement:.2f}%' if evaluated else 'N/A')
        report.add_heading(f'{source} KPI',level=1)
        report.add_paragraph(f'Achieved {achieved}/{evaluated} evaluated codes | Not achieved {evaluated-achieved} | No data {len(summary)-evaluated}')
        cols=['Color_code','Control_Date','Before N','After N','After OOC','After OOC (%)','KPI']
        add_table(summary[cols].rename(columns={'Color_code':'Paint code','Control_Date':'Control date','Before N':'Historical batches','After N':'Valid batches after','After OOC':'OOC batches after','After OOC (%)':'OOC after (%)'}))
        a=audit.loc[audit.Result.eq('OOC')].copy(); a['Source']=source; a['Gloss (GU)']=a[source]
        a['Breach']=np.where(a[source]<a.LCL,'Below LCL','Above UCL')
        a['Outside limit (GU)']=np.where(a[source]<a.LCL,a.LCL-a[source],a[source]-a.UCL)
        a['Control date']=a.Color_code.map(summary.set_index('Color_code').Control_Date)
        traces.append(a[['Color_code',batch_col,'Batch_Date','First_Production_Date','Control date','Source','Gloss (GU)','LCL','UCL','Breach','Outside limit (GU)']])
    st.markdown('#### Post-control OOC rate by paint code — LAB & LINE')
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    # Use each registered code, not the pooled OOC rate, as a chart category.
    # Split large registries into readable panels (also used in the Word report).
    codes = summaries['LAB']['Color_code'].tolist()
    indexed = {source: summaries[source].set_index('Color_code') for source in ['LAB','LINE']}
    colors = {'LAB':'#0070c0','LINE':'#e69f00'}
    report.add_heading('Post-control OOC rate by paint code',level=1)
    for offset in range(0,len(codes),6):
        page_codes=codes[offset:offset+6]
        peak=max([target]+[float(indexed[source].loc[code,'After OOC (%)']) for source in colors for code in page_codes if pd.notna(indexed[source].loc[code,'After OOC (%)'])])
        top=max(12,peak*1.28+3)
        fig,ax=plt.subplots(figsize=(max(7.5,len(page_codes)*1.8),4.4))
        ax.set_ylim(0,top); ax.set_xlim(-.55,len(page_codes)-.45)
        ax.axhline(target,color='#b91c1c',linestyle=(0,(5,4)),linewidth=1.5,zorder=2)
        for i,code in enumerate(page_codes):
            for source,dx in [('LAB',-.19),('LINE',.19)]:
                r=indexed[source].loc[code]; v=r['After OOC (%)']; x=i+dx
                n=int(r['After N']); k=int(r['After OOC'])
                if not n or pd.isna(v):
                    y=top*.32
                    if abs(y-target)<top*.09: y=target+top*.10
                    ax.text(x,y,'No\nData',ha='center',va='bottom',color='#777777',fontsize=9)
                    continue
                ax.bar(x,v,width=.32,color=colors[source],zorder=3)
                if v==0: ax.plot(x,0,marker='o',markersize=4,color=colors[source],clip_on=False,zorder=4)
                y=v+top*.025
                if y<=target+top*.025 and y+top*.12>=target: y=target+top*.045
                ax.text(x,y,f'{v:.2f}%\n({k}/{n})',ha='center',va='bottom',fontsize=9,fontweight='bold',color=colors[source],linespacing=1.05,zorder=5)
        ax.set_xticks(range(len(page_codes))); ax.set_xticklabels(page_codes,fontsize=10)
        ax.set_ylabel('OOC rate (%)'); ax.set_xlabel('Paint code')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6)); ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid(axis='y',alpha=.22); ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        handles=[Patch(facecolor=colors[source],label=source) for source in colors]+[Line2D([0],[0],color='#b91c1c',linestyle=(0,(5,4)),label=f'KPI target: {target:.2f}%')]
        ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
        fig.tight_layout(); st.pyplot(fig)
        img=io.BytesIO(); fig.savefig(img,format='png',dpi=300,bbox_inches='tight'); img.seek(0); report.add_picture(img,width=Inches(6)); plt.close(fig)
    wide=summaries['LAB'][['Color_code','Control_Date','Before N','After N']].copy()
    for source in ['LAB','LINE']:
        cols=['After OOC','After OOC (%)','KPI']
        wide=wide.merge(summaries[source][['Color_code']+cols].rename(columns={c:f'{source} {c}' for c in cols}),on='Color_code',validate='one_to_one')
    st.markdown('#### KPI by paint code — LAB & LINE')
    st.dataframe(wide.rename(columns={'Color_code':'Paint code','Control_Date':'Control date','Before N':'Historical batches (not evaluated)','After N':'Valid batches after'}).style.format(precision=2,na_rep='—'),hide_index=True,use_container_width=True)
    trace=pd.concat(traces,ignore_index=True).rename(columns={'Color_code':'Paint code',batch_col:'Batch number','Batch_Date':'Batch date','First_Production_Date':'First production date'})
    st.markdown('#### Post-control OOC batch traceability'); report.add_heading('Post-control OOC batch traceability',level=1)
    if trace.empty:
        msg='No OOC batches among evaluated post-control data.' if any(s['After N'].gt(0).any() for s in summaries.values()) else 'No valid post-control data to evaluate.'
        st.info(msg); report.add_paragraph(msg)
    else:
        st.dataframe(trace.style.format({c:lambda x:format(x,'.17g') for c in ['Gloss (GU)','LCL','UCL','Outside limit (GU)']},na_rep='—'),hide_index=True,use_container_width=True)
        for _,r in trace.iterrows():
            report.add_paragraph(f"{r['Paint code']} | Batch {r['Batch number']} | Batch date {r['Batch date']} | Control date {r['Control date']} | {r['Source']} | Gloss {r['Gloss (GU)']:.17g} GU | Limits {r['LCL']:.17g}–{r['UCL']:.17g} | {r['Breach']} | Outside {r['Outside limit (GU)']:.17g} GU")
    audit=audits['LAB'].rename(columns={'LCL':'LAB LCL','UCL':'LAB UCL','Result':'LAB Result'}).merge(audits['LINE'][['Color_code',batch_col,'LCL','UCL','Result']].rename(columns={'LCL':'LINE LCL','UCL':'LINE UCL','Result':'LINE Result'}),on=['Color_code',batch_col],validate='one_to_one')
    audit.loc[audit.Period.eq('Before'),['LAB LCL','LAB UCL','LINE LCL','LINE UCL']]=np.nan
    with st.expander('Batch audit — LAB & LINE'):
        st.dataframe(audit.style.format(precision=2,na_rep='—'),hide_index=True,use_container_width=True)
    st.caption('Small samples (<10 batches) require cautious interpretation. OOC is not a customer defect rate. Historical batches are not evaluated.')
    buf=io.BytesIO(); report.save(buf); st.download_button('Download Word report — LAB & LINE',buf.getvalue(),'Gloss_KPI_LAB_LINE.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')

if not df_raw.empty:
    # ---------------------------------------------------------
    # DATA PREPARATION & MAPPING
    # ---------------------------------------------------------
    coil_col = "產出鋼捲號碼"
    lab_gloss_col = "光澤"
    line_north_col = "NORTH_TOP_BLANCH"
    line_south_col = "SOUTH_TOP_BLANCH"
    paint_code_col = "面漆代號"
    date_col = "生產日期"
    batch_col = "TOPPAINT_BATCH_NO"
    
    required_cols = [coil_col, lab_gloss_col, line_north_col, line_south_col, date_col, paint_code_col]
    missing_cols = [col for col in required_cols if col not in df_raw.columns]
    
    if missing_cols:
        st.error(f"Missing required columns in dataset: {missing_cols}")
    else:
        if batch_col not in df_raw.columns:
            batch_col = "訂單號碼"

        if batch_col not in df_raw.columns:
            st.error("Missing paint batch and order number columns."); st.stop()
        # 1. Drop true NaNs in critical columns first
        df = df_raw.dropna(subset=[coil_col, date_col, batch_col]).copy()
        
        # 2. Convert to string and strip whitespaces
        df[coil_col] = df[coil_col].astype(str).str.strip()
        df[batch_col] = df[batch_col].astype(str).str.strip()
        
        # 3. Strict filtering: Remove literal "nan", "none", "na", or empty strings
        invalid_strs = ["nan", "none", "na", "null", ""]
        df = df[~df[coil_col].str.lower().isin(invalid_strs)]
        df = df[~df[batch_col].str.lower().isin(invalid_strs)]
        
        # 4. Convert gloss values to numeric
        df[lab_gloss_col] = pd.to_numeric(df[lab_gloss_col], errors='coerce')
        df[line_north_col] = pd.to_numeric(df[line_north_col], errors='coerce')
        df[line_south_col] = pd.to_numeric(df[line_south_col], errors='coerce')
        
        df['LINE_Gloss'] = df[[line_north_col, line_south_col]].mean(axis=1)
        
        # Preserve dated batch identities for KPI, even if both gloss values are missing.
        kpi_frame = df.copy()
        kpi_frame[date_col] = pd.to_datetime(kpi_frame[date_col], errors='coerce')
        kpi_frame = kpi_frame.dropna(subset=[date_col])
        # 5. Final drop of invalid rows
        df = df.dropna(subset=[lab_gloss_col, 'LINE_Gloss'], how='all')
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col]).reset_index(drop=True)

        # =========================================================
        # UI: SIDEBAR CONTROLS
        # =========================================================
        st.sidebar.title("🎨 Filters & Settings")
        
        app_mode = st.sidebar.radio("👁️ Select View Mode:", ["📈 Control Charts (OOC)", "📊 Distribution & Bias Analysis", "🎯 Task 3 - LAB Input Limit Optimization", "🎯 Task 4 - KPI Achievement Report"])
        st.sidebar.markdown("---")

        if app_mode == "🎯 Task 4 - KPI Achievement Report" and not control_registry.empty:
            scope = st.radio("KPI scope", ["Overall KPI", "Individual KPI"], horizontal=True)
            if scope == "Overall KPI":
                show_registry_kpi(kpi_frame, df_lab_raw, control_registry, batch_col, paint_code_col, date_col, lab_gloss_col)
                st.stop()
        paint_codes = sorted(df[paint_code_col].dropna().unique())
        if not paint_codes: st.warning("No valid paint codes."); st.stop()
        selected_paint = st.sidebar.selectbox("Select Topcoat Code", paint_codes)
        
        df_filtered = df[df[paint_code_col] == selected_paint].copy()

        if df_filtered.empty:
            st.warning(f"No data available for topcoat code: {selected_paint}")
        else:
            if not df_lab_raw.empty and "製造批號" in df_lab_raw.columns and "檢驗日期" in df_lab_raw.columns:
                lab_subset = df_lab_raw[["製造批號", "檢驗日期"]].dropna().copy()
                lab_subset["製造批號"] = lab_subset["製造批號"].astype(str).str.strip()
                lab_subset["檢驗日期"] = pd.to_datetime(lab_subset["檢驗日期"], errors='coerce')
                lab_subset = lab_subset.sort_values("檢驗日期").drop_duplicates(subset=["製造批號"], keep="first")
                
                batch_date_map = dict(zip(lab_subset["製造批號"], lab_subset["檢驗日期"]))
                df_filtered['Batch_Input_Date'] = df_filtered[batch_col].map(batch_date_map)
            else:
                df_filtered['Batch_Input_Date'] = pd.NaT

            fallback_dates = df_filtered.groupby(batch_col)[date_col].min().to_dict()
            df_filtered['Batch_Input_Date'] = df_filtered['Batch_Input_Date'].fillna(df_filtered[batch_col].map(fallback_dates))
            df_filtered['Batch_Input_Date'] = pd.to_datetime(df_filtered['Batch_Input_Date'])

            # ---------------------------------------------------------
            # OPTIONAL PHASE II ENABLE/DISABLE
            # ---------------------------------------------------------
            st.sidebar.markdown("### ⏱️ Control Implementation")
            registered = control_registry[control_registry.Color_code.eq(str(selected_paint).strip().upper())]
            auto_control = not registered.empty
            if auto_control:
                registered_row = registered.iloc[0]
                st.sidebar.success("Registered Gloss control / 已管制")
            enable_phase2 = True if auto_control else st.sidebar.checkbox("Enable Phase II (New Control Limits)", value=False, key=f"phase2_{selected_paint}")
            
            if enable_phase2:
                default_date = df_filtered['Batch_Input_Date'].iloc[len(df_filtered)//2].date()
                selected_date = registered_row.Control_Date.date() if auto_control else st.sidebar.date_input("Cutoff Date (Phase II)", value=default_date, key=f"cutoff_{selected_paint}")
                if auto_control: st.sidebar.caption(f"Registered cutoff: {selected_date}")
                cutoff_date = pd.to_datetime(selected_date)
                
                df_filtered['Is_Phase_II'] = df_filtered['Batch_Input_Date'] >= cutoff_date
                df_filtered = df_filtered.sort_values(by=['Is_Phase_II', date_col, coil_col]).reset_index(drop=True)
                
                phase2_data = df_filtered[df_filtered['Is_Phase_II'] == True]
                if not phase2_data.empty:
                    control_index = phase2_data.index[0]
                else:
                    control_index = len(df_filtered)
            else:
                df_filtered['Is_Phase_II'] = False
                df_filtered = df_filtered.sort_values(by=[date_col, coil_col]).reset_index(drop=True)
                control_index = len(df_filtered)

            default_lab_mean = df_filtered[lab_gloss_col].mean()
            default_line_mean = df_filtered['LINE_Gloss'].mean()
            
            # =========================================================
            # DÒNG THỐNG KÊ THỜI GIAN VÀ SẢN LƯỢNG
            # =========================================================
            min_date = df_filtered[date_col].min().strftime('%Y-%m-%d')
            max_date = df_filtered[date_col].max().strftime('%Y-%m-%d')
            num_batches = df_filtered[batch_col].nunique()
            num_coils = df_filtered[coil_col].dropna().nunique()
            
            st.success(f"📅 **Timeframe:** {min_date} to {max_date} | **Volume:** {num_batches} Batches ({num_coils} Coils).")
            # =========================================================

            st.sidebar.markdown("### 🎛️ Control Limits Setup")
            
            registered_chart = auto_control and app_mode == "📈 Control Charts (OOC)"
            has_before = auto_control and pd.notna(registered_row["BEFORE_LAB_LCL"])
            if registered_chart and not has_before:
                st.sidebar.warning("No Phase I limits for this code. Historical limits are hidden.")

            with st.sidebar.expander("🧪 LAB Limits", expanded=True):
                if registered_chart:
                    lab_before_lcl = float(registered_row["BEFORE_LAB_LCL"])
                    lab_before_ucl = float(registered_row["BEFORE_LAB_UCL"])
                    if has_before:
                        st.caption(f"Phase I LAB: {lab_before_lcl:.2f}–{lab_before_ucl:.2f} GU")
                else:
                    l_b1, l_b2 = st.columns(2)
                    lab_before_lcl = l_b1.number_input("LAB LCL (Phase I)", value=float(default_lab_mean - 5), step=1.0)
                    lab_before_ucl = l_b2.number_input("LAB UCL (Phase I)", value=float(default_lab_mean + 5), step=1.0)
                
                if enable_phase2:
                    l_a1, l_a2 = st.columns(2)
                    lab_after_lcl = float(registered_row["LAB_LCL"]) if auto_control else l_a1.number_input("LAB LCL (Phase II)", value=float(default_lab_mean - 4), step=1.0)
                    lab_after_ucl = float(registered_row["LAB_UCL"]) if auto_control else l_a2.number_input("LAB UCL (Phase II)", value=float(default_lab_mean + 4), step=1.0)
                else:
                    lab_after_lcl = lab_before_lcl
                    lab_after_ucl = lab_before_ucl

            with st.sidebar.expander("🏭 LINE Limits", expanded=True):
                if registered_chart:
                    line_before_lcl = float(registered_row["BEFORE_LINE_LCL"])
                    line_before_ucl = float(registered_row["BEFORE_LINE_UCL"])
                    if has_before:
                        st.caption(f"Phase I LINE: {line_before_lcl:.2f}–{line_before_ucl:.2f} GU")
                else:
                    ln_b1, ln_b2 = st.columns(2)
                    line_before_lcl = ln_b1.number_input("LINE LCL (Phase I)", value=float(default_line_mean - 5), step=1.0)
                    line_before_ucl = ln_b2.number_input("LINE UCL (Phase I)", value=float(default_line_mean + 5), step=1.0)
                
                if enable_phase2:
                    ln_a1, ln_a2 = st.columns(2)
                    line_after_lcl = float(registered_row["LINE_LCL"]) if auto_control else ln_a1.number_input("LINE LCL (Phase II)", value=float(default_line_mean - 4), step=1.0)
                    line_after_ucl = float(registered_row["LINE_UCL"]) if auto_control else ln_a2.number_input("LINE UCL (Phase II)", value=float(default_line_mean + 4), step=1.0)
                else:
                    line_after_lcl = line_before_lcl
                    line_after_ucl = line_before_ucl

            if auto_control:
                if not registered_chart:
                    st.sidebar.caption("Manual Phase I inputs apply to exploratory analysis only.")
                st.sidebar.caption(f"Registered Phase II LAB: {lab_after_lcl:.2f}–{lab_after_ucl:.2f} GU | LINE: {line_after_lcl:.2f}–{line_after_ucl:.2f} GU")
            # =========================================================
            # VIEW 1: CONTROL CHARTS (OOC)
            # =========================================================
            if app_mode == "📈 Control Charts (OOC)":
                if enable_phase2:
                    st.caption("Phase I limits are for reference only. OOC evaluation starts on the control date.")
                    if control_index == len(df_filtered):
                        st.info("No post-control data. Historical trend only; no OOC evaluation.")
                def plot_control_chart(x_labels, lab_y, line_y, ctrl_idx, title, x_label_name, use_seq_labels=True):
                    fig, ax = plt.subplots(figsize=(12, 5))
                    ax.set_facecolor('#f2f2f2')
                    total_points = len(x_labels)
                    
                    if enable_phase2:
                        padding = max(7, int(total_points * 0.075))
                    else:
                        padding = 0
                        
                    xlim_max = total_points + padding - 0.5
                    extended_x_vals = np.arange(total_points + padding)
                    
                    ax.plot(np.arange(total_points), lab_y, marker="^", color="#548235", linestyle="-", linewidth=1.5, markersize=8, label="LAB Input")
                    ax.plot(np.arange(total_points), line_y, marker="o", color="#ffc000", linestyle="-", linewidth=1.5, markersize=8, markerfacecolor="white", markeredgewidth=2, label="LINE Output")

                    lab_before = lab_y[:ctrl_idx]
                    if len(lab_before) > 0 and not enable_phase2:
                        out_lab_before = (lab_before > lab_before_ucl) | (lab_before < lab_before_lcl)
                        if out_lab_before.any():
                            ax.plot(np.arange(ctrl_idx)[out_lab_before], lab_before[out_lab_before], marker="^", color="red", linestyle="None", markersize=10, zorder=5)
                    
                    if enable_phase2:
                        lab_after = lab_y[ctrl_idx:]
                        if len(lab_after) > 0:
                            out_lab_after = (lab_after > lab_after_ucl) | (lab_after < lab_after_lcl)
                            if out_lab_after.any():
                                ax.plot(np.arange(total_points)[ctrl_idx:][out_lab_after], lab_after[out_lab_after], marker="^", color="red", linestyle="None", markersize=10, zorder=5)

                    line_before = line_y[:ctrl_idx]
                    if len(line_before) > 0 and not enable_phase2:
                        out_line_before = (line_before > line_before_ucl) | (line_before < line_before_lcl)
                        if out_line_before.any():
                            ax.plot(np.arange(ctrl_idx)[out_line_before], line_before[out_line_before], marker="o", color="red", linestyle="None", markersize=10, zorder=5)
                    
                    if enable_phase2:
                        line_after = line_y[ctrl_idx:]
                        if len(line_after) > 0:
                            out_line_after = (line_after > line_after_ucl) | (line_after < line_after_lcl)
                            if out_line_after.any():
                                ax.plot(np.arange(total_points)[ctrl_idx:][out_line_after], line_after[out_line_after], marker="o", color="red", linestyle="None", markersize=10, zorder=5)

                    phase1_end = (ctrl_idx - 0.5) if (enable_phase2 and ctrl_idx < total_points) else xlim_max

                    show_before = ctrl_idx > 0 and (not auto_control or has_before)
                    if show_before:
                        ax.hlines(lab_before_lcl, xmin=-0.5, xmax=phase1_end, colors='#7030a0', linestyles='solid', lw=2)
                        ax.hlines(lab_before_ucl, xmin=-0.5, xmax=phase1_end, colors='#7030a0', linestyles='solid', lw=2, label="LAB Limits")
                        ax.hlines(line_before_lcl, xmin=-0.5, xmax=phase1_end, colors='deepskyblue', linestyles='dashed', lw=2)
                        ax.hlines(line_before_ucl, xmin=-0.5, xmax=phase1_end, colors='deepskyblue', linestyles='dashed', lw=2, label="LINE Limits")
                    
                    if enable_phase2 and ctrl_idx < total_points:
                        start_x = ctrl_idx - 0.5 if ctrl_idx > 0 else -0.5
                        ax.hlines(lab_after_lcl, xmin=start_x, xmax=xlim_max, colors='#7030a0', linestyles='solid', lw=2)
                        ax.hlines(lab_after_ucl, xmin=start_x, xmax=xlim_max, colors='#7030a0', linestyles='solid', lw=2, label=None if show_before else "LAB Limits")
                        ax.hlines(line_after_lcl, xmin=start_x, xmax=xlim_max, colors='deepskyblue', linestyles='dashed', lw=2)
                        ax.hlines(line_after_ucl, xmin=start_x, xmax=xlim_max, colors='deepskyblue', linestyles='dashed', lw=2, label=None if show_before else "LINE Limits")
                        
                    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
                    if enable_phase2 and 0 < ctrl_idx < total_points:
                        ax.axvline(x=ctrl_idx - 0.5, color="#000000", linestyle=(0, (3, 3)), linewidth=1.5)
                        ax.text(ctrl_idx - 0.5, 1.02, "  After Control", color="#0070c0", fontsize=12, ha="left", va="bottom", transform=trans)
                        ax.text(ctrl_idx - 0.5, 1.02, "Before Control  ", color="#0070c0", fontsize=12, ha="right", va="bottom", transform=trans)

                    ax.set_xlim(-0.5, xlim_max)
                    ax.set_xticks(extended_x_vals)
                    
                    if use_seq_labels:
                        final_labels = [str(i + 1) if i < total_points else "" for i in range(total_points + padding)]
                        ax.set_xticklabels(final_labels, rotation=0, ha='center')
                    else:
                        final_labels = [str(x_labels[i]) if i < total_points else "" for i in range(total_points + padding)]
                        ax.set_xticklabels(final_labels, rotation=45, ha='right')
                    
                    if len(extended_x_vals) > 30 and use_seq_labels:
                        step = max(1, len(extended_x_vals) // 20)
                        for i, label in enumerate(ax.xaxis.get_ticklabels()):
                            if i % step != 0: label.set_visible(False)

                    ax.set_title(title, fontsize=15, fontweight="bold", pad=25)
                    ax.set_xlabel(x_label_name)
                    ax.set_ylabel("Gloss Value")
                    ax.grid(axis="y", color="#cccccc", linestyle="-", linewidth=1)
                    ax.grid(axis="x", visible=False)
                    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, edgecolor="black")
                    fig.subplots_adjust(right=0.8, top=0.8, bottom=0.2)
                    return fig

                st.markdown(f"### 📈 LAB vs LINE Gloss Control Chart: {selected_paint} (Coil Level)")

                # -----------------------------------------------------
                # COIL-LEVEL DATA: 1 output coil = 1 paired observation
                # IMPORTANT: Only coils having BOTH LAB and LINE gloss
                # are allowed into the LAB-vs-LINE control chart.
                # This removes NaN gaps and keeps both series aligned.
                # -----------------------------------------------------
                df_coil_source = (
                    df_filtered
                    .dropna(subset=[lab_gloss_col, 'LINE_Gloss'])
                    .copy()
                )

                df_coil = (
                    df_coil_source
                    .groupby(coil_col, as_index=False)
                    .agg({
                        date_col: 'min',
                        'Batch_Input_Date': 'first',
                        batch_col: 'first',
                        'Is_Phase_II': 'first',
                        lab_gloss_col: 'mean',
                        line_north_col: 'mean',
                        line_south_col: 'mean',
                        'LINE_Gloss': 'mean'
                    })
                    .dropna(subset=[lab_gloss_col, 'LINE_Gloss'])
                )

                if enable_phase2:
                    df_coil = (
                        df_coil
                        .sort_values(by=['Is_Phase_II', date_col, coil_col])
                        .reset_index(drop=True)
                    )
                    phase2_coil_data = df_coil[df_coil['Is_Phase_II'] == True]
                    control_index_coil = (
                        phase2_coil_data.index[0]
                        if not phase2_coil_data.empty
                        else len(df_coil)
                    )
                else:
                    df_coil = (
                        df_coil
                        .sort_values(by=[date_col, coil_col])
                        .reset_index(drop=True)
                    )
                    control_index_coil = len(df_coil)

                if df_coil.empty:
                    st.warning(
                        f"No paired LAB + LINE gloss data available for {selected_paint}. "
                        "The coil-level chart cannot be generated."
                    )
                    fig_coil = plot_control_chart(
                        [], np.array([]), np.array([]), 0,
                        f"COMBINED GLOSS PROCESS: {selected_paint} (By Coil)",
                        "Sequential Coil Count",
                        use_seq_labels=True
                    )
                else:
                    fig_coil = plot_control_chart(
                        df_coil[coil_col].tolist(),
                        df_coil[lab_gloss_col].values,
                        df_coil['LINE_Gloss'].values,
                        control_index_coil,
                        f"COMBINED GLOSS PROCESS: {selected_paint} (By Coil)",
                        "Sequential Coil Count",
                        use_seq_labels=True
                    )
                    st.pyplot(fig_coil)

                st.caption(
                    f"Coil-level chart uses only paired observations: "
                    f"**1 產出鋼捲號碼 = 1 LAB + LINE pair** "
                    f"({len(df_coil)} valid paired coils)."
                )

                st.markdown("---")
                st.markdown(f"### 📊 LAB vs LINE Gloss Control Chart: {selected_paint} (Aggregated by Batch)")
                
                # Batch chart follows the same paired-data rule:
                # only records having BOTH LAB and LINE are aggregated.
                df_batch_source = (
                    df_filtered
                    .dropna(subset=[lab_gloss_col, 'LINE_Gloss'])
                    .copy()
                )

                df_batch = (
                    df_batch_source
                    .groupby(batch_col, as_index=False)
                    .agg({
                        'Batch_Input_Date': 'first',
                        'Is_Phase_II': 'first',
                        lab_gloss_col: 'mean',
                        'LINE_Gloss': 'mean'
                    })
                    .dropna(subset=[lab_gloss_col, 'LINE_Gloss'])
                    .sort_values(by=['Is_Phase_II', 'Batch_Input_Date'])
                    .reset_index(drop=True)
                )
                
                if enable_phase2:
                    phase2_batch_data = df_batch[df_batch['Is_Phase_II'] == True]
                    control_index_batch = phase2_batch_data.index[0] if not phase2_batch_data.empty else len(df_batch)
                else:
                    control_index_batch = len(df_batch)

                fig_batch = plot_control_chart(
                    df_batch[batch_col].tolist(), df_batch[lab_gloss_col].values, df_batch['LINE_Gloss'].values,
                    control_index_batch, f"COMBINED GLOSS PROCESS: {selected_paint} (By Batch)", "Batch Number", use_seq_labels=False
                )
                st.pyplot(fig_batch)

                # Word Report Generator for Control Charts
                st.markdown("---")
                st.markdown("### 📄 Export Technical Report")
                def generate_word_report(fig1, fig2, paint_code):
                    doc = docx.Document()
                    doc.add_heading(f'光澤 SPC 分析報告 (Gloss SPC Analysis Report) - {paint_code}', 0)
                    doc.add_paragraph(f'產生時間 (Generated on): {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
                    
                    doc.add_heading('1. 鋼捲級別管制圖 (Coil Level Control Chart)', level=1)
                    buf_coil = io.BytesIO()
                    fig1.savefig(buf_coil, format='png', dpi=150, bbox_inches='tight')
                    buf_coil.seek(0)
                    doc.add_picture(buf_coil, width=Inches(6.0))
                    
                    doc.add_heading('2. 批次級別管制圖 (Batch Level Control Chart)', level=1)
                    buf_batch = io.BytesIO()
                    fig2.savefig(buf_batch, format='png', dpi=150, bbox_inches='tight')
                    buf_batch.seek(0)
                    doc.add_picture(buf_batch, width=Inches(6.0))
                    
                    doc_buf = io.BytesIO()
                    doc.save(doc_buf)
                    doc_buf.seek(0)
                    return doc_buf

                word_buffer = generate_word_report(fig_coil, fig_batch, selected_paint)
                st.download_button(
                    label="📥 Download Word Report (.docx)",
                    data=word_buffer,
                    file_name=f"Gloss_SPC_Report_{selected_paint}_{datetime.now().strftime('%Y%m%d')}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                )

            # =========================================================
            # VIEW 2: DISTRIBUTION & BIAS ANALYSIS
            # =========================================================
            elif app_mode == "📊 Distribution & Bias Analysis":
                st.markdown(f"### 📊 Gloss Distribution & Bias Analysis: {selected_paint}")
                
                lab_data = df_filtered[lab_gloss_col].dropna()
                line_data = df_filtered['LINE_Gloss'].dropna()
                
                if lab_data.empty or line_data.empty:
                    st.warning("Not enough data to generate distribution.")
                else:
                    lab_mu, lab_sigma = lab_data.mean(), lab_data.std()
                    line_mu, line_sigma = line_data.mean(), line_data.std()
                    bias = line_mu - lab_mu
                    
                    st.info(f"💡 **Bias Analysis:** LINE output is on average **{abs(bias):.2f} GU** {'higher' if bias > 0 else 'lower'} than LAB input.")

                    # =========================================================
                    # TASK 2 ADDITION:
                    # (1) GlossLine = GlossLab + ΔBias + ε
                    # (2) TargetLab = TargetLine - ΔBias
                    # (3) TargetLine = (USL + LSL) / 2
                    # (4) ICL = TargetLab ± n * σLab
                    # =========================================================
                    st.markdown("### 🎯 Bias Compensation & Input Control Limit (ICL)")

                    icl_n = st.number_input(
                        "Control Multiplier n",
                        min_value=0.1,
                        max_value=5.0,
                        value=1.0,
                        step=0.1,
                        key=f"task2_icl_n_{selected_paint}",
                        help="ε = n × σLab. Default n = 1 according to the proposed method."
                    )

                    target_line = (line_before_ucl + line_before_lcl) / 2.0
                    delta_bias = bias
                    target_lab = target_line - delta_bias
                    epsilon_icl = icl_n * lab_sigma
                    icl_lcl = target_lab - epsilon_icl
                    icl_ucl = target_lab + epsilon_icl

                    t2c1, t2c2, t2c3, t2c4, t2c5 = st.columns(5)
                    t2c1.metric("ΔBias", f"{delta_bias:+.2f} GU")
                    t2c2.metric("Target LINE", f"{target_line:.2f} GU")
                    t2c3.metric("Target LAB", f"{target_lab:.2f} GU")
                    t2c4.metric("σ LAB", f"{lab_sigma:.2f} GU")
                    t2c5.metric("Calculated ICL", f"{icl_lcl:.2f} ~ {icl_ucl:.2f} GU")

                    st.markdown(
                        f"""
                        **Calculation based on the proposed theory**

                        - (1) `GlossLine = GlossLab + ΔBias + ε`
                        - `ΔBias = Mean(LINE) − Mean(LAB) = {line_mu:.2f} − {lab_mu:.2f} = {delta_bias:+.2f} GU`
                        - (3) `TargetLine = (USL + LSL) / 2 = ({line_before_ucl:.2f} + {line_before_lcl:.2f}) / 2 = {target_line:.2f} GU`
                        - (2) `TargetLab = TargetLine − ΔBias = {target_line:.2f} − ({delta_bias:+.2f}) = {target_lab:.2f} GU`
                        - `ε = n × σLab = {icl_n:.1f} × {lab_sigma:.2f} = {epsilon_icl:.2f} GU`
                        - (4) `ICL = TargetLab ± ε = {target_lab:.2f} ± {epsilon_icl:.2f}`
                        - **Calculated ICL = {icl_lcl:.2f} ~ {icl_ucl:.2f} GU**
                        """
                    )

                    hist_lab_min = lab_data.min()
                    hist_lab_max = lab_data.max()

                    if target_lab < hist_lab_min or target_lab > hist_lab_max:
                        st.warning(
                            f"⚠️ Calculated Target LAB ({target_lab:.2f} GU) is outside the historical LAB range "
                            f"({hist_lab_min:.2f} ~ {hist_lab_max:.2f} GU). Treat it as a pilot target and validate "
                            f"before formal adoption."
                        )
                    else:
                        st.success(
                            f"✅ Calculated Target LAB ({target_lab:.2f} GU) is within the historical LAB range "
                            f"({hist_lab_min:.2f} ~ {hist_lab_max:.2f} GU)."
                        )

                    
                    fig_dist, ax_d = plt.subplots(figsize=(12, 6))
                    ax_d.set_facecolor('#ffffff')
                    
                    min_val = min(lab_data.min(), line_data.min())
                    max_val = max(lab_data.max(), line_data.max())
                    bins = np.linspace(min_val - 1, max_val + 1, 15)
                    bin_width = bins[1] - bins[0]
                    
                    # 1. Plot Histograms
                    ax_d.hist(lab_data, bins=bins, alpha=0.4, color='tab:blue', label='Lab Histogram', edgecolor='white', linewidth=1.2)
                    ax_d.hist(line_data, bins=bins, alpha=0.4, color='tab:orange', label='Line Histogram', edgecolor='white', linewidth=1.2)
                    
                    # 2. Plot Normal Distribution Curves 
                    x_axis = np.linspace(min_val - 3, max_val + 3, 500)
                    
                    if lab_sigma > 0:
                        lab_pdf = stats.norm.pdf(x_axis, lab_mu, lab_sigma) * len(lab_data) * bin_width
                        ax_d.plot(x_axis, lab_pdf, color='tab:blue', lw=2.5, label=f'Lab Curve (σ={lab_sigma:.2f})')
                    
                    if line_sigma > 0:
                        line_pdf = stats.norm.pdf(x_axis, line_mu, line_sigma) * len(line_data) * bin_width
                        ax_d.plot(x_axis, line_pdf, color='tab:orange', lw=2.5, label=f'Line Curve (σ={line_sigma:.2f})')
                        
                    y_max_current = ax_d.get_ylim()[1]
                    ax_d.set_ylim(0, y_max_current * 1.3)
                    y_max = y_max_current 
                    
                    # 3. Draw Mean Lines & Smart Non-overlapping Labels
                    ax_d.axvline(lab_mu, color='tab:blue', linestyle='--', lw=1.5)
                    ax_d.axvline(line_mu, color='tab:orange', linestyle='--', lw=1.5)

                    props_lab = dict(boxstyle='round,pad=0.35', facecolor='tab:blue', alpha=0.92, edgecolor='none')
                    props_line = dict(boxstyle='round,pad=0.35', facecolor='tab:orange', alpha=0.92, edgecolor='none')

                    # If the two means are too close on the x-axis, separate the labels
                    # into different rows and shift them slightly left/right.
                    x_min, x_max = ax_d.get_xlim()
                    x_span = max(x_max - x_min, 1e-6)
                    mean_gap = abs(line_mu - lab_mu)
                    close_threshold = x_span * 0.07

                    if mean_gap < close_threshold:
                        x_shift = x_span * 0.045
                        lab_label_x = max(x_min + x_span * 0.03, lab_mu - x_shift)
                        line_label_x = min(x_max - x_span * 0.03, line_mu + x_shift)
                        lab_label_y = 0.77
                        line_label_y = 0.69
                        lab_arrow = dict(arrowstyle='-', color='tab:blue', lw=1.0, alpha=0.8)
                        line_arrow = dict(arrowstyle='-', color='tab:orange', lw=1.0, alpha=0.8)
                    else:
                        lab_label_x = lab_mu
                        line_label_x = line_mu
                        lab_label_y = 0.78
                        line_label_y = 0.78
                        lab_arrow = None
                        line_arrow = None

                    ax_d.annotate(
                        f"Lab\nμ: {lab_mu:.1f} | σ: {lab_sigma:.2f}",
                        xy=(lab_mu, 0.76),
                        xycoords=('data', 'axes fraction'),
                        xytext=(lab_label_x, lab_label_y),
                        textcoords=('data', 'axes fraction'),
                        color='white',
                        ha='center',
                        va='top',
                        bbox=props_lab,
                        fontweight='bold',
                        fontsize=8.5,
                        arrowprops=lab_arrow,
                        zorder=20
                    )

                    ax_d.annotate(
                        f"Line\nμ: {line_mu:.1f} | σ: {line_sigma:.2f}",
                        xy=(line_mu, 0.76),
                        xycoords=('data', 'axes fraction'),
                        xytext=(line_label_x, line_label_y),
                        textcoords=('data', 'axes fraction'),
                        color='white',
                        ha='center',
                        va='top',
                        bbox=props_line,
                        fontweight='bold',
                        fontsize=8.5,
                        arrowprops=line_arrow,
                        zorder=20
                    )
                    # 4. Draw Specification Limits & Non-overlapping Labels
                    props_lab_lsl = dict(boxstyle='round,pad=0.28', facecolor='red', alpha=0.92, edgecolor='none')
                    props_line_lsl = dict(boxstyle='round,pad=0.28', facecolor='forestgreen', alpha=0.92, edgecolor='none')

                    ax_d.axvline(lab_before_lcl, color='red', linestyle='--', lw=1.5)
                    ax_d.axvline(lab_before_ucl, color='red', linestyle='--', lw=1.5)
                    ax_d.annotate(
                        f"Lab LSL\n{lab_before_lcl:.1f}",
                        xy=(lab_before_lcl, 0.89),
                        xycoords=('data', 'axes fraction'),
                        color='white',
                        ha='center',
                        va='top',
                        bbox=props_lab_lsl,
                        fontweight='bold',
                        fontsize=8,
                        zorder=21
                    )
                    ax_d.annotate(
                        f"Lab USL\n{lab_before_ucl:.1f}",
                        xy=(lab_before_ucl, 0.89),
                        xycoords=('data', 'axes fraction'),
                        color='white',
                        ha='center',
                        va='top',
                        bbox=props_lab_lsl,
                        fontweight='bold',
                        fontsize=8,
                        zorder=21
                    )

                    ax_d.axvline(line_before_lcl, color='forestgreen', linestyle='--', lw=1.5)
                    ax_d.axvline(line_before_ucl, color='forestgreen', linestyle='--', lw=1.5)
                    ax_d.annotate(
                        f"Line LSL\n{line_before_lcl:.1f}",
                        xy=(line_before_lcl, 0.99),
                        xycoords=('data', 'axes fraction'),
                        color='white',
                        ha='center',
                        va='top',
                        bbox=props_line_lsl,
                        fontweight='bold',
                        fontsize=8,
                        zorder=22
                    )
                    ax_d.annotate(
                        f"Line USL\n{line_before_ucl:.1f}",
                        xy=(line_before_ucl, 0.99),
                        xycoords=('data', 'axes fraction'),
                        color='white',
                        ha='center',
                        va='top',
                        bbox=props_line_lsl,
                        fontweight='bold',
                        fontsize=8,
                        zorder=22
                    )

                    # Bias-compensated Target LAB and calculated ICL
                    ax_d.axvline(
                        target_lab,
                        color='black',
                        linestyle='-.',
                        lw=2.0,
                        label=f'Target LAB ({target_lab:.2f})'
                    )
                    ax_d.axvspan(
                        icl_lcl,
                        icl_ucl,
                        color='gray',
                        alpha=0.10,
                        label=f'Calculated ICL ({icl_lcl:.2f}~{icl_ucl:.2f})'
                    )

                    # 5. Styling and Labels
                    ax_d.set_xlabel("Gloss Value (GU)", fontweight="bold")
                    ax_d.set_ylabel("Number of Coils", fontweight="bold")
                    ax_d.grid(True, linestyle='-', alpha=0.5, color='#e0e0e0')
                    
                    ax_d.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, edgecolor="black", fontsize=9)
                    
                    fig_dist.subplots_adjust(right=0.80, top=0.94, bottom=0.12) 
                    st.pyplot(fig_dist)

                # Word Report Generator cho Distribution View
                st.markdown("---")
                st.markdown("### 📄 Export Technical Report")
                
                def generate_dist_word_report(fig, paint_code):
                    doc = docx.Document()
                    doc.add_heading(f'光澤 分佈與偏差分析 (Gloss Distribution & Bias Analysis) - {paint_code}', 0)
                    doc.add_paragraph(f'產生時間 (Generated on): {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
                    
                    # Thêm phân tích Bias
                    doc.add_heading('1. 統計摘要 (Statistical Summary)', level=1)
                    bias_text = f"LINE 產線的平均輸出比 LAB 檢驗輸入 {'高' if bias > 0 else '低'} {abs(bias):.2f} GU。"
                    doc.add_paragraph(bias_text)
                    
                    doc.add_heading('2. 偏差補償與入料管制界限 (Bias Compensation & ICL)', level=1)
                    doc.add_paragraph(
                        f"GlossLine = GlossLab + ΔBias + ε；ΔBias = {delta_bias:+.2f} GU。"
                    )
                    doc.add_paragraph(
                        f"TargetLine = ({line_before_ucl:.2f} + {line_before_lcl:.2f}) / 2 = {target_line:.2f} GU；"
                        f"TargetLab = {target_line:.2f} - ({delta_bias:+.2f}) = {target_lab:.2f} GU。"
                    )
                    doc.add_paragraph(
                        f"σLab = {lab_sigma:.2f} GU，n = {icl_n:.1f}，"
                        f"ε = n × σLab = {epsilon_icl:.2f} GU；"
                        f"ICL = {icl_lcl:.2f} ~ {icl_ucl:.2f} GU。"
                    )

                    doc.add_heading('3. 分佈與偏差圖 (Distribution & Bias Chart)', level=1)

                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                    buf.seek(0)
                    doc.add_picture(buf, width=Inches(6.0))
                    
                    doc_buf = io.BytesIO()
                    doc.save(doc_buf)
                    doc_buf.seek(0)
                    return doc_buf

                if not lab_data.empty and not line_data.empty:
                    word_buffer_dist = generate_dist_word_report(fig_dist, selected_paint)
                    st.download_button(
                        label="📥 Download Distribution Report (.docx)",
                        data=word_buffer_dist,
                        file_name=f"Gloss_Distribution_Report_{selected_paint}_{datetime.now().strftime('%Y%m%d')}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )


            # =========================================================
            # VIEW 3 / TASK 3: LAB INPUT LIMIT OPTIMIZATION
            # THREE-LOGIC METHOD
            #   Logic 1: Historical Safety Control
            #   Logic 2: Center-to-Center Optimization
            #   Logic 3: Controlled Pilot Toward Optimized LAB Center
            # =========================================================
            elif app_mode == "🎯 Task 3 - LAB Input Limit Optimization":
                st.markdown(f"### 🎯 Task 3 - LAB Input Limit Optimization: {selected_paint}")
                st.caption(
                    "Three-logics method: establish a historically safe LAB range, calculate the exact center gap "
                    "between the current LINE output and the midpoint of the active LINE limits, then translate that "
                    "LINE gap into the LAB adjustment required to move output toward the LINE target center."
                )

                # -----------------------------------------------------
                # TASK 3 SETTINGS
                # -----------------------------------------------------
                st.sidebar.markdown("---")
                st.sidebar.markdown("### 🎯 Task 3 Settings")

                task3_min_coils = st.sidebar.number_input(
                    "Minimum Coils per Candidate Range",
                    min_value=5, max_value=500, value=20, step=1
                )

                task3_target_pass = st.sidebar.number_input(
                    "Required LINE Pass Rate (%)",
                    min_value=50.0, max_value=100.0, value=95.0, step=0.5
                )

                task3_step = st.sidebar.number_input(
                    "LAB Search Step (GU)",
                    min_value=0.1, max_value=5.0, value=0.5, step=0.1
                )

                task3_min_coverage = st.sidebar.number_input(
                    "Minimum Historical Coverage (%)",
                    min_value=10.0, max_value=100.0, value=70.0, step=5.0,
                    help="Candidate LAB range must retain at least this percentage of all historical coils."
                )

                task3_max_center_dev = st.sidebar.number_input(
                    "Maximum LINE Center Deviation (GU)",
                    min_value=0.0, max_value=20.0, value=2.0, step=0.5,
                    help=(
                        "LINE is treated as sufficiently centered when the observed LINE center is within this "
                        "distance from the midpoint of the active LINE limits."
                    )
                )

                task3_require_confidence = st.sidebar.checkbox(
                    "Require confidence check",
                    value=True,
                    help=(
                        "Candidate 95% Wilson lower pass bound must be at least as high as the current-control "
                        "lower confidence bound."
                    )
                )

                st.sidebar.markdown("#### Center Optimization / Pilot")

                task3_reverse_min_r2 = st.sidebar.number_input(
                    "Minimum R² for Model-Based Shift",
                    min_value=0.0, max_value=1.0, value=0.20, step=0.05,
                    help=(
                        "A full Required LAB Shift is calculated only when the historical LAB→LINE relationship "
                        "is sufficiently reliable."
                    )
                )

                task3_reverse_min_abs_slope = st.sidebar.number_input(
                    "Minimum |LINE/LAB Slope|",
                    min_value=0.01, max_value=10.0, value=0.10, step=0.05,
                    help="Prevents unstable reverse calculation when the fitted slope is too close to zero."
                )

                task3_max_step = st.sidebar.number_input(
                    "Maximum LAB Adjustment per Pilot (GU)",
                    min_value=0.1, max_value=10.0, value=1.0, step=0.1,
                    help="Maximum movement from the current LAB control center in one pilot cycle."
                )

                task3_pilot_half_width = st.sidebar.number_input(
                    "Pilot Range Half Width (GU)",
                    min_value=0.1, max_value=5.0, value=0.5, step=0.1
                )

                task3_max_pilot_outside_history = st.sidebar.number_input(
                    "Maximum Pilot Distance Outside History (GU)",
                    min_value=0.0, max_value=10.0, value=1.0, step=0.5,
                    help=(
                        "A pilot target cannot move farther than this distance outside the historical LAB input range."
                    )
                )

                # -----------------------------------------------------
                # ACTIVE LIMITS
                # When Phase II is enabled, Task 3 optimizes against the
                # currently active Phase II limits. Otherwise Phase I is used.
                # -----------------------------------------------------
                if enable_phase2:
                    active_lab_lcl = float(lab_after_lcl)
                    active_lab_ucl = float(lab_after_ucl)
                    active_line_lsl = float(line_after_lcl)
                    active_line_usl = float(line_after_ucl)
                    active_limit_name = "Phase II"
                else:
                    active_lab_lcl = float(lab_before_lcl)
                    active_lab_ucl = float(lab_before_ucl)
                    active_line_lsl = float(line_before_lcl)
                    active_line_usl = float(line_before_ucl)
                    active_limit_name = "Phase I"

                current_lab_center = (active_lab_lcl + active_lab_ucl) / 2.0
                line_target_center = (active_line_lsl + active_line_usl) / 2.0
                current_lab_half_width = (active_lab_ucl - active_lab_lcl) / 2.0

                # -----------------------------------------------------
                # ONE COIL = ONE OBSERVATION
                # -----------------------------------------------------
                task3_cols = [coil_col, lab_gloss_col, 'LINE_Gloss', 'Is_Phase_II']
                df_task3_source = df_filtered[task3_cols].copy()
                df_task3_source = df_task3_source.dropna(
                    subset=[coil_col, lab_gloss_col, 'LINE_Gloss']
                )

                df_task3 = (
                    df_task3_source
                    .groupby(coil_col, as_index=False)
                    .agg({
                        lab_gloss_col: 'mean',
                        'LINE_Gloss': 'mean',
                        'Is_Phase_II': 'first'
                    })
                )

                # Evaluate all historical observations against the ACTIVE limits.
                # This keeps Task 3 on one common target even if Phase I and II differ.
                df_task3['ACTIVE_LINE_PASS'] = (
                    (df_task3['LINE_Gloss'] >= active_line_lsl) &
                    (df_task3['LINE_Gloss'] <= active_line_usl)
                )
                df_task3['ACTIVE_LAB_ACCEPT'] = (
                    (df_task3[lab_gloss_col] >= active_lab_lcl) &
                    (df_task3[lab_gloss_col] <= active_lab_ucl)
                )

                def wilson_lower_bound(successes, n, confidence=0.95):
                    if n <= 0:
                        return np.nan
                    z = stats.norm.ppf(1 - (1 - confidence) / 2)
                    p_hat = successes / n
                    denominator = 1 + (z ** 2 / n)
                    centre = p_hat + (z ** 2 / (2 * n))
                    margin = z * np.sqrt(
                        (p_hat * (1 - p_hat) / n) +
                        (z ** 2 / (4 * n ** 2))
                    )
                    return (centre - margin) / denominator

                def fmt_range(low, high):
                    return f"{low:.1f} ~ {high:.1f}"

                # -----------------------------------------------------
                # BASELINE / CENTER METRICS
                # -----------------------------------------------------
                n_total_task3 = len(df_task3)
                historical_lab_min = (
                    float(df_task3[lab_gloss_col].min()) if n_total_task3 > 0 else np.nan
                )
                historical_lab_max = (
                    float(df_task3[lab_gloss_col].max()) if n_total_task3 > 0 else np.nan
                )

                current_control_df = df_task3[df_task3['ACTIVE_LAB_ACCEPT']].copy()
                current_n = len(current_control_df)

                # If no historical points fall inside the active LAB limits,
                # keep center optimization visible but do not invent performance evidence.
                if current_n > 0:
                    current_successes = int(current_control_df['ACTIVE_LINE_PASS'].sum())
                    current_pass_rate = current_successes / current_n
                    current_lcb = wilson_lower_bound(current_successes, current_n)
                    current_line_sd = (
                        current_control_df['LINE_Gloss'].std(ddof=1)
                        if current_n > 1 else 0.0
                    )
                    current_line_center = float(current_control_df['LINE_Gloss'].mean())
                    current_line_median = float(current_control_df['LINE_Gloss'].median())
                    line_center_error = line_target_center - current_line_center
                    current_center_shift = current_line_center - line_target_center
                    current_center_dev = abs(line_center_error)
                    current_safety_margin = min(
                        current_line_center - active_line_lsl,
                        active_line_usl - current_line_center
                    )
                    current_actual_lab_mean = float(current_control_df[lab_gloss_col].mean())
                else:
                    current_successes = 0
                    current_pass_rate = np.nan
                    current_lcb = np.nan
                    current_line_sd = np.nan
                    current_line_center = np.nan
                    current_line_median = np.nan
                    line_center_error = np.nan
                    current_center_shift = np.nan
                    current_center_dev = np.nan
                    current_safety_margin = np.nan
                    current_actual_lab_mean = np.nan

                unique_lab_values = df_task3[lab_gloss_col].nunique()

                # Historical LAB → LINE model.
                if (
                    n_total_task3 >= 3 and
                    unique_lab_values >= 2 and
                    df_task3[lab_gloss_col].std(ddof=1) > 0 and
                    df_task3['LINE_Gloss'].std(ddof=1) > 0
                ):
                    pearson_r, pearson_p = stats.pearsonr(
                        df_task3[lab_gloss_col],
                        df_task3['LINE_Gloss']
                    )
                    task3_r2 = pearson_r ** 2
                    slope, intercept, reg_r, reg_p, reg_stderr = stats.linregress(
                        df_task3[lab_gloss_col],
                        df_task3['LINE_Gloss']
                    )
                else:
                    pearson_r = np.nan
                    pearson_p = np.nan
                    task3_r2 = np.nan
                    slope = np.nan
                    intercept = np.nan
                    reg_stderr = np.nan

                overall_pass_rate = (
                    df_task3['ACTIVE_LINE_PASS'].mean() * 100
                    if n_total_task3 > 0 else np.nan
                )

                regression_reliable = (
                    pd.notna(task3_r2) and
                    pd.notna(slope) and
                    pd.notna(intercept) and
                    task3_r2 >= task3_reverse_min_r2 and
                    abs(slope) >= task3_reverse_min_abs_slope
                )

                # -----------------------------------------------------
                # CENTER-TO-CENTER OPTIMIZATION CORE
                # -----------------------------------------------------
                required_lab_shift = np.nan
                optimized_lab_center = np.nan
                optimized_lab_lcl = np.nan
                optimized_lab_ucl = np.nan
                regression_reverse_target = np.nan

                if pd.notna(line_center_error) and regression_reliable:
                    # Primary logic requested:
                    # LINE Center Error = LINE Target Center - Current LINE Center
                    # Required LAB Shift = LINE Center Error / LAB→LINE slope
                    # Optimized LAB Center = Current LAB Control Center + Required LAB Shift
                    required_lab_shift = line_center_error / slope
                    optimized_lab_center = current_lab_center + required_lab_shift
                    optimized_lab_lcl = optimized_lab_center - current_lab_half_width
                    optimized_lab_ucl = optimized_lab_center + current_lab_half_width

                    # Secondary model check. This is shown for reference only.
                    regression_reverse_target = (line_target_center - intercept) / slope

                # -----------------------------------------------------
                # TOP KPI ROW
                # -----------------------------------------------------
                k1, k2, k3, k4, k5, k6 = st.columns(6)
                k1.metric("Coils", f"{n_total_task3}")
                k2.metric(
                    "LAB→LINE R²",
                    f"{task3_r2:.3f}" if pd.notna(task3_r2) else "N/A"
                )
                k3.metric("LINE Target Center", f"{line_target_center:.2f}")
                k4.metric(
                    "Current LINE Center",
                    f"{current_line_center:.2f}" if pd.notna(current_line_center) else "N/A"
                )
                k5.metric(
                    "LINE Center Error",
                    f"{line_center_error:+.2f}" if pd.notna(line_center_error) else "N/A",
                    help="Target LINE Center - Current LINE Center."
                )
                k6.metric(
                    "Required LAB Shift",
                    f"{required_lab_shift:+.2f}" if pd.notna(required_lab_shift) else "N/A",
                    help="LINE Center Error / LAB→LINE slope."
                )

                if pd.notna(historical_lab_min) and pd.notna(historical_lab_max):
                    st.info(
                        f"🔎 **Active limits: {active_limit_name}** | "
                        f"LINE: **{active_line_lsl:.1f} ~ {active_line_usl:.1f} GU** → Target Center: **{line_target_center:.2f} GU** | "
                        f"LAB: **{active_lab_lcl:.1f} ~ {active_lab_ucl:.1f} GU** → Control Center: **{current_lab_center:.2f} GU**  \n"
                        f"Historical LAB range: **{historical_lab_min:.1f} ~ {historical_lab_max:.1f} GU** | "
                        f"Overall LINE pass vs active limits: **{overall_pass_rate:.1f}%**"
                    )

                # -----------------------------------------------------
                # BUILD HISTORICAL CANDIDATE TABLE
                # -----------------------------------------------------
                candidate_df = pd.DataFrame()

                if n_total_task3 >= task3_min_coils and unique_lab_values >= 2:
                    grid_min = np.floor(historical_lab_min / task3_step) * task3_step
                    grid_max = np.ceil(historical_lab_max / task3_step) * task3_step
                    grid = np.arange(
                        grid_min,
                        grid_max + task3_step * 0.5,
                        task3_step
                    )
                    target_rate = task3_target_pass / 100.0
                    min_coverage_rate = task3_min_coverage / 100.0
                    candidate_rows = []

                    for i, lower in enumerate(grid[:-1]):
                        for upper in grid[i + 1:]:
                            sub = df_task3[
                                (df_task3[lab_gloss_col] >= lower) &
                                (df_task3[lab_gloss_col] <= upper)
                            ].copy()

                            n = len(sub)
                            if n < task3_min_coils:
                                continue

                            successes = int(sub['ACTIVE_LINE_PASS'].sum())
                            pass_rate = successes / n
                            wilson_lcb = wilson_lower_bound(successes, n)
                            line_std = (
                                sub['LINE_Gloss'].std(ddof=1)
                                if n > 1 else 0.0
                            )
                            line_center = float(sub['LINE_Gloss'].mean())
                            line_median = float(sub['LINE_Gloss'].median())
                            center_shift = line_center - line_target_center
                            center_dev = abs(center_shift)
                            safety_margin = min(
                                line_center - active_line_lsl,
                                active_line_usl - line_center
                            )
                            line_p05 = float(sub['LINE_Gloss'].quantile(0.05))
                            line_p95 = float(sub['LINE_Gloss'].quantile(0.95))
                            p90_width = line_p95 - line_p05
                            width = upper - lower
                            lab_center = (lower + upper) / 2.0
                            coverage = n / n_total_task3 if n_total_task3 > 0 else 0.0

                            meets_pass = pass_rate >= target_rate
                            meets_coverage = coverage >= min_coverage_rate
                            confidence_ok = (
                                wilson_lcb >= current_lcb
                                if task3_require_confidence and pd.notna(current_lcb)
                                else True
                            )
                            safety_eligible = (
                                meets_pass and meets_coverage and confidence_ok
                            )
                            centered_eligible = (
                                safety_eligible and
                                center_dev <= task3_max_center_dev
                            )

                            if center_dev <= 0.5:
                                center_status = "Centered"
                            elif center_shift > 0:
                                center_status = "Shifted High"
                            else:
                                center_status = "Shifted Low"

                            candidate_rows.append({
                                "LAB Lower": float(lower),
                                "LAB Upper": float(upper),
                                "LAB Center": float(lab_center),
                                "Width": float(width),
                                "Coils": int(n),
                                "Coverage": float(coverage),
                                "LINE Pass Rate": float(pass_rate),
                                "95% Pass LCB": float(wilson_lcb),
                                "LINE Center": float(line_center),
                                "LINE Median": float(line_median),
                                "LINE Target": float(line_target_center),
                                "Center Deviation": float(center_dev),
                                "Center Shift": float(center_shift),
                                "Center Status": center_status,
                                "Safety Margin": float(safety_margin),
                                "LINE SD": float(line_std),
                                "LINE P05": float(line_p05),
                                "LINE P95": float(line_p95),
                                "P90 Width": float(p90_width),
                                "Safety Eligible": bool(safety_eligible),
                                "Centered Eligible": bool(centered_eligible)
                            })

                    candidate_df = pd.DataFrame(candidate_rows)

                # =====================================================
                # LOGIC 1 — HISTORICAL SAFETY CONTROL
                # =====================================================
                st.markdown("### Logic 1 — Historical Safety Control")
                provisional_safe = None

                if candidate_df.empty:
                    logic1_status = "INSUFFICIENT"
                    logic1_reason = (
                        "Not enough historical data to establish a provisional LAB control range."
                    )
                else:
                    safe_candidates = candidate_df[
                        candidate_df["Safety Eligible"]
                    ].copy()

                    if safe_candidates.empty:
                        logic1_status = "NO_SAFE_RANGE"
                        logic1_reason = (
                            "No historical LAB range satisfies the selected LINE pass, coverage and confidence requirements."
                        )
                    else:
                        safe_candidates = safe_candidates.sort_values(
                            by=[
                                "Width",
                                "LINE Pass Rate",
                                "LINE SD",
                                "Safety Margin",
                                "Coverage"
                            ],
                            ascending=[False, False, True, False, False]
                        ).reset_index(drop=True)
                        provisional_safe = safe_candidates.iloc[0]
                        logic1_status = "SAFE_RANGE_FOUND"
                        logic1_reason = (
                            "Widest historical LAB band satisfying the selected safety and coverage requirements."
                        )

                if logic1_status == "SAFE_RANGE_FOUND":
                    s = provisional_safe
                    st.success(
                        f"✅ **Provisional Safe LAB Control: {s['LAB Lower']:.1f} ~ {s['LAB Upper']:.1f} GU**  \n"
                        f"LAB Center: **{s['LAB Center']:.2f} GU** | "
                        f"LINE Pass: **{s['LINE Pass Rate']*100:.1f}%** | "
                        f"Coverage: **{s['Coverage']*100:.1f}%** | "
                        f"LINE Center: **{s['LINE Center']:.2f} GU** | "
                        f"Center Deviation: **{s['Center Deviation']:.2f} GU** | "
                        f"LINE SD: **{s['LINE SD']:.2f} GU**"
                    )
                    st.caption(logic1_reason)
                elif logic1_status == "NO_SAFE_RANGE":
                    st.warning("🟡 **No Historical Safe LAB Range Found**")
                    st.write(logic1_reason)
                else:
                    st.warning("🟡 **Insufficient Evidence for Historical Safety Control**")
                    st.write(logic1_reason)

                # =====================================================
                # LOGIC 2 — CENTER-TO-CENTER OPTIMIZATION
                # =====================================================
                st.markdown("### Logic 2 — Center-to-Center Optimization")

                best_historical_center = None
                if not candidate_df.empty:
                    safe_candidates_all = candidate_df[
                        candidate_df["Safety Eligible"]
                    ].copy()
                    if not safe_candidates_all.empty:
                        best_historical_center = safe_candidates_all.sort_values(
                            by=[
                                "Center Deviation",
                                "LINE SD",
                                "Safety Margin",
                                "LINE Pass Rate",
                                "Coverage",
                                "Width"
                            ],
                            ascending=[True, True, False, False, False, False]
                        ).iloc[0]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Current LAB Control Center", f"{current_lab_center:.2f} GU")
                c2.metric("LINE Target Center", f"{line_target_center:.2f} GU")
                c3.metric(
                    "Current LINE Center",
                    f"{current_line_center:.2f} GU" if pd.notna(current_line_center) else "N/A"
                )
                c4.metric(
                    "LINE Gap to Target",
                    f"{line_center_error:+.2f} GU" if pd.notna(line_center_error) else "N/A"
                )

                if current_n == 0:
                    logic2_status = "NO_CURRENT_EVIDENCE"
                    logic2_reason = (
                        "No historical coil falls inside the active LAB control range, so the current LINE center cannot be estimated."
                    )
                    st.warning("🟡 **Current center cannot be estimated from the active LAB control band.**")
                    st.write(logic2_reason)
                elif current_center_dev <= task3_max_center_dev:
                    logic2_status = "ALREADY_CENTERED"
                    logic2_reason = (
                        f"Current LINE center is already within ±{task3_max_center_dev:.2f} GU of the LINE target center."
                    )
                    st.success(
                        f"✅ **LINE is already sufficiently centered.**  \n"
                        f"Target Center: **{line_target_center:.2f} GU** | "
                        f"Current LINE Center: **{current_line_center:.2f} GU** | "
                        f"Deviation: **{current_center_dev:.2f} GU**"
                    )
                    st.caption(logic2_reason)
                elif regression_reliable:
                    logic2_status = "SHIFT_CALCULATED"
                    logic2_reason = (
                        "The LAB→LINE relationship passes the selected R² and slope thresholds, so the LINE center gap "
                        "can be translated into a quantitative LAB center adjustment."
                    )

                    st.success(
                        f"🎯 **Optimized LAB Center: {optimized_lab_center:.2f} GU**  \n"
                        f"Current LAB Center: **{current_lab_center:.2f} GU** | "
                        f"Required LAB Shift: **{required_lab_shift:+.2f} GU**  \n"
                        f"Model-Centered LAB Band (same width as current control): "
                        f"**{optimized_lab_lcl:.2f} ~ {optimized_lab_ucl:.2f} GU**"
                    )

                    st.markdown(
                        f"""
                        **Center calculation**

                        - `LINE Target Center = (LINE LSL + LINE USL) / 2`
                          = ({active_line_lsl:.2f} + {active_line_usl:.2f}) / 2
                          = **{line_target_center:.2f} GU**
                        - `Current LAB Control Center = (LAB LCL + LAB UCL) / 2`
                          = ({active_lab_lcl:.2f} + {active_lab_ucl:.2f}) / 2
                          = **{current_lab_center:.2f} GU**
                        - `Current LINE Center = Mean(LINE output inside current LAB control)`
                          = **{current_line_center:.2f} GU**
                        - `LINE Center Error = LINE Target Center − Current LINE Center`
                          = {line_target_center:.2f} − {current_line_center:.2f}
                          = **{line_center_error:+.2f} GU**
                        - `Required LAB Shift = LINE Center Error / LAB→LINE slope`
                          = {line_center_error:+.2f} / {slope:.4f}
                          = **{required_lab_shift:+.2f} GU**
                        - `Optimized LAB Center = Current LAB Control Center + Required LAB Shift`
                          = {current_lab_center:.2f} + ({required_lab_shift:+.2f})
                          = **{optimized_lab_center:.2f} GU**
                        """
                    )

                    st.caption(
                        f"Regression check: slope = {slope:.4f} LINE GU / LAB GU, "
                        f"R² = {task3_r2:.3f}. Direct reverse-regression target = "
                        f"{regression_reverse_target:.2f} GU (reference only)."
                    )
                else:
                    logic2_status = "MODEL_WEAK"
                    r2_text = f"{task3_r2:.3f}" if pd.notna(task3_r2) else "N/A"
                    slope_text = f"{slope:.4f}" if pd.notna(slope) else "N/A"
                    logic2_reason = (
                        f"A full LAB shift is not calculated because the historical LAB→LINE model is not reliable enough "
                        f"under the selected thresholds (R²={r2_text}, slope={slope_text})."
                    )
                    st.warning("🟡 **Quantitative LAB center shift is not reliable enough yet.**")
                    st.write(logic2_reason)

                if best_historical_center is not None:
                    st.info(
                        f"📌 **Best historical safe centering evidence:** LAB "
                        f"{best_historical_center['LAB Lower']:.1f} ~ {best_historical_center['LAB Upper']:.1f} GU "
                        f"(center {best_historical_center['LAB Center']:.2f}) produced LINE center "
                        f"{best_historical_center['LINE Center']:.2f} GU, "
                        f"{best_historical_center['Center Deviation']:.2f} GU from target."
                    )

                # =====================================================
                # LOGIC 3 — CONTROLLED PILOT TOWARD OPTIMIZED CENTER
                # =====================================================
                st.markdown("### Logic 3 — Controlled Pilot Toward Optimized LAB Center")

                adaptive_status = "NOT_NEEDED"
                adaptive_reason = ""
                next_pilot_target = np.nan
                pilot_low = np.nan
                pilot_high = np.nan
                planned_shift = 0.0
                shift_direction = "Hold"
                model_based = False

                if current_n == 0:
                    adaptive_status = "UNAVAILABLE"
                    adaptive_reason = (
                        "A pilot direction cannot be calculated because the current LINE center is unavailable."
                    )

                elif current_center_dev <= task3_max_center_dev:
                    adaptive_status = "NOT_NEEDED"
                    adaptive_reason = (
                        "Current LINE center is already inside the selected centering tolerance."
                    )

                elif regression_reliable and pd.notna(required_lab_shift):
                    # Move only part of the full required shift in one pilot.
                    planned_shift = float(np.clip(
                        required_lab_shift,
                        -task3_max_step,
                        task3_max_step
                    ))
                    next_pilot_target = current_lab_center + planned_shift

                    # Keep the first pilot close to observed history.
                    allowed_low = historical_lab_min - task3_max_pilot_outside_history
                    allowed_high = historical_lab_max + task3_max_pilot_outside_history
                    next_pilot_target = float(np.clip(
                        next_pilot_target,
                        allowed_low,
                        allowed_high
                    ))
                    planned_shift = next_pilot_target - current_lab_center

                    shift_direction = (
                        "Increase LAB" if planned_shift > 0
                        else "Decrease LAB" if planned_shift < 0
                        else "Hold"
                    )
                    model_based = True
                    adaptive_status = "MODEL_BASED_PILOT"
                    adaptive_reason = (
                        f"Full center correction requires {required_lab_shift:+.2f} GU, but the next pilot is limited "
                        f"to ±{task3_max_step:.2f} GU and constrained near the historical LAB range."
                    )

                elif pd.notna(slope) and abs(slope) >= task3_reverse_min_abs_slope and pd.notna(line_center_error):
                    # Low-R²: use only the observed slope direction, never a full reverse target.
                    direction_sign = np.sign(line_center_error / slope)
                    planned_shift = float(direction_sign * task3_max_step)
                    next_pilot_target = current_lab_center + planned_shift

                    allowed_low = historical_lab_min - task3_max_pilot_outside_history
                    allowed_high = historical_lab_max + task3_max_pilot_outside_history
                    next_pilot_target = float(np.clip(
                        next_pilot_target,
                        allowed_low,
                        allowed_high
                    ))
                    planned_shift = next_pilot_target - current_lab_center

                    shift_direction = (
                        "Increase LAB" if planned_shift > 0
                        else "Decrease LAB" if planned_shift < 0
                        else "Hold"
                    )
                    adaptive_status = "DIRECTION_ONLY_PILOT"
                    adaptive_reason = (
                        "R² is below the model-based threshold, so the app does not claim a full optimized LAB target. "
                        "It only uses the fitted slope sign to choose a conservative one-step pilot direction."
                    )
                else:
                    adaptive_status = "UNAVAILABLE"
                    adaptive_reason = (
                        "The LAB→LINE slope is too weak or unavailable, so a data-supported pilot direction cannot be determined."
                    )

                if adaptive_status in ["MODEL_BASED_PILOT", "DIRECTION_ONLY_PILOT"]:
                    pilot_low = next_pilot_target - task3_pilot_half_width
                    pilot_high = next_pilot_target + task3_pilot_half_width

                if adaptive_status == "NOT_NEEDED":
                    st.success("✅ **No Additional LAB Shift Required**")
                    st.write(adaptive_reason)
                elif adaptive_status == "MODEL_BASED_PILOT":
                    st.info(
                        f"🧪 **Next Pilot LAB Target: {next_pilot_target:.2f} GU**  \n"
                        f"Pilot Range: **{pilot_low:.2f} ~ {pilot_high:.2f} GU** | "
                        f"Action: **{shift_direction} {abs(planned_shift):.2f} GU**  \n"
                        f"Full Optimized LAB Center: **{optimized_lab_center:.2f} GU** | "
                        f"Full Required Shift: **{required_lab_shift:+.2f} GU** | "
                        f"R²: **{task3_r2:.3f}** | Slope: **{slope:.4f}**"
                    )
                    st.caption(adaptive_reason)
                elif adaptive_status == "DIRECTION_ONLY_PILOT":
                    st.warning(
                        f"🧪 **Conservative Direction-Only Pilot: {next_pilot_target:.2f} GU**  \n"
                        f"Pilot Range: **{pilot_low:.2f} ~ {pilot_high:.2f} GU** | "
                        f"Action: **{shift_direction} {abs(planned_shift):.2f} GU**  \n"
                        f"LINE Target Center: **{line_target_center:.2f} GU** | "
                        f"Current LINE Center: **{current_line_center:.2f} GU**"
                    )
                    st.caption(adaptive_reason)
                else:
                    st.error("🔴 **Pilot shift cannot be calculated reliably from the available data.**")
                    st.write(adaptive_reason)

                # =====================================================
                # FINAL RECOMMENDATION
                # =====================================================
                st.markdown("### Final Task 3 Control Recommendation")

                if logic2_status == "ALREADY_CENTERED":
                    st.success(
                        f"✅ **Keep Current LAB Control: {active_lab_lcl:.1f} ~ {active_lab_ucl:.1f} GU**  \n"
                        f"Current LAB Center: **{current_lab_center:.2f} GU** | "
                        f"LINE Target Center: **{line_target_center:.2f} GU** | "
                        f"Current LINE Center: **{current_line_center:.2f} GU**"
                    )
                elif adaptive_status == "MODEL_BASED_PILOT":
                    safe_text = (
                        f"{provisional_safe['LAB Lower']:.1f} ~ {provisional_safe['LAB Upper']:.1f} GU"
                        if provisional_safe is not None else "Not established"
                    )
                    st.warning(
                        f"🎯 **Center Optimization Target**  \n"
                        f"Current LAB Control Center: **{current_lab_center:.2f} GU**  \n"
                        f"Optimized LAB Center: **{optimized_lab_center:.2f} GU** "
                        f"(required shift {required_lab_shift:+.2f} GU)  \n"
                        f"Model-Centered LAB Band: **{optimized_lab_lcl:.2f} ~ {optimized_lab_ucl:.2f} GU**  \n"
                        f"Historical Safe LAB Range: **{safe_text}**  \n"
                        f"Next Pilot: **{next_pilot_target:.2f} GU** ({pilot_low:.2f} ~ {pilot_high:.2f} GU)"
                    )
                elif provisional_safe is not None:
                    st.info(
                        f"ℹ️ **Provisional Historical Safe LAB Range: "
                        f"{provisional_safe['LAB Lower']:.1f} ~ {provisional_safe['LAB Upper']:.1f} GU**  \n"
                        f"A final center-adjusted LAB target is not released because the LAB→LINE response model "
                        f"does not yet meet the selected reliability criteria."
                    )
                else:
                    st.error(
                        "🔴 **No reliable optimized LAB control target can currently be established from the available history.**"
                    )

                # =====================================================
                # COMPARISON SUMMARY TABLE
                # =====================================================
                st.markdown("#### Comparison Summary")

                summary_rows = [{
                    "Method": "Current Active LAB Control",
                    "LAB Range / Target": f"{active_lab_lcl:.1f} ~ {active_lab_ucl:.1f}",
                    "LAB Center": current_lab_center,
                    "LAB Shift": 0.0,
                    "Coils": current_n,
                    "Coverage (%)": (
                        current_n / n_total_task3 * 100
                        if n_total_task3 > 0 else np.nan
                    ),
                    "LINE Pass (%)": (
                        current_pass_rate * 100
                        if pd.notna(current_pass_rate) else np.nan
                    ),
                    "LINE Center": current_line_center,
                    "LINE Target": line_target_center,
                    "Center Deviation": current_center_dev,
                    "LINE SD": current_line_sd,
                    "Status": "Baseline"
                }]

                if provisional_safe is not None:
                    summary_rows.append({
                        "Method": "Provisional Safe Historical Range",
                        "LAB Range / Target": (
                            f"{provisional_safe['LAB Lower']:.1f} ~ "
                            f"{provisional_safe['LAB Upper']:.1f}"
                        ),
                        "LAB Center": float(provisional_safe["LAB Center"]),
                        "LAB Shift": float(provisional_safe["LAB Center"] - current_lab_center),
                        "Coils": int(provisional_safe["Coils"]),
                        "Coverage (%)": float(provisional_safe["Coverage"]) * 100,
                        "LINE Pass (%)": float(provisional_safe["LINE Pass Rate"]) * 100,
                        "LINE Center": float(provisional_safe["LINE Center"]),
                        "LINE Target": line_target_center,
                        "Center Deviation": float(provisional_safe["Center Deviation"]),
                        "LINE SD": float(provisional_safe["LINE SD"]),
                        "Status": "Historical Safety"
                    })

                if best_historical_center is not None:
                    summary_rows.append({
                        "Method": "Best Historical Centered Evidence",
                        "LAB Range / Target": (
                            f"{best_historical_center['LAB Lower']:.1f} ~ "
                            f"{best_historical_center['LAB Upper']:.1f}"
                        ),
                        "LAB Center": float(best_historical_center["LAB Center"]),
                        "LAB Shift": float(best_historical_center["LAB Center"] - current_lab_center),
                        "Coils": int(best_historical_center["Coils"]),
                        "Coverage (%)": float(best_historical_center["Coverage"]) * 100,
                        "LINE Pass (%)": float(best_historical_center["LINE Pass Rate"]) * 100,
                        "LINE Center": float(best_historical_center["LINE Center"]),
                        "LINE Target": line_target_center,
                        "Center Deviation": float(best_historical_center["Center Deviation"]),
                        "LINE SD": float(best_historical_center["LINE SD"]),
                        "Status": "Historical Centering Evidence"
                    })

                if pd.notna(optimized_lab_center):
                    summary_rows.append({
                        "Method": "Model-Centered LAB Target",
                        "LAB Range / Target": f"{optimized_lab_lcl:.2f} ~ {optimized_lab_ucl:.2f}",
                        "LAB Center": optimized_lab_center,
                        "LAB Shift": required_lab_shift,
                        "Coils": np.nan,
                        "Coverage (%)": np.nan,
                        "LINE Pass (%)": np.nan,
                        "LINE Center": np.nan,
                        "LINE Target": line_target_center,
                        "Center Deviation": np.nan,
                        "LINE SD": np.nan,
                        "Status": "Calculated Center Target"
                    })

                if adaptive_status in ["MODEL_BASED_PILOT", "DIRECTION_ONLY_PILOT"]:
                    summary_rows.append({
                        "Method": "Next Pilot",
                        "LAB Range / Target": f"{next_pilot_target:.2f} ({pilot_low:.2f}~{pilot_high:.2f})",
                        "LAB Center": next_pilot_target,
                        "LAB Shift": planned_shift,
                        "Coils": np.nan,
                        "Coverage (%)": np.nan,
                        "LINE Pass (%)": np.nan,
                        "LINE Center": np.nan,
                        "LINE Target": line_target_center,
                        "Center Deviation": np.nan,
                        "LINE SD": np.nan,
                        "Status": (
                            "Model-Based Pilot" if model_based
                            else "Direction-Only Pilot"
                        )
                    })

                summary_df = pd.DataFrame(summary_rows)
                for c in [
                    "LAB Center",
                    "LAB Shift",
                    "Coverage (%)",
                    "LINE Pass (%)",
                    "LINE Center",
                    "LINE Target",
                    "Center Deviation",
                    "LINE SD"
                ]:
                    if c in summary_df.columns:
                        summary_df[c] = summary_df[c].round(2)

                st.dataframe(
                    summary_df,
                    use_container_width=True,
                    hide_index=True
                )

                # =====================================================
                # LAB → LINE RELATIONSHIP CHART
                # =====================================================
                st.markdown("#### LAB → LINE Relationship")

                fig_opt, ax_opt = plt.subplots(figsize=(12, 6))
                ax_opt.set_facecolor('#f2f2f2')

                pass_mask = df_task3['ACTIVE_LINE_PASS']
                fail_mask = ~df_task3['ACTIVE_LINE_PASS']

                ax_opt.scatter(
                    df_task3.loc[pass_mask, lab_gloss_col],
                    df_task3.loc[pass_mask, 'LINE_Gloss'],
                    marker='o', s=65, alpha=0.8, label='LINE Pass'
                )

                if fail_mask.any():
                    ax_opt.scatter(
                        df_task3.loc[fail_mask, lab_gloss_col],
                        df_task3.loc[fail_mask, 'LINE_Gloss'],
                        marker='X', s=85, label='LINE Outlier'
                    )

                # Active LAB limits and center.
                ax_opt.axvline(
                    active_lab_lcl,
                    linestyle='--', linewidth=1.5,
                    label=f'Active LAB Limits ({active_limit_name})'
                )
                ax_opt.axvline(active_lab_ucl, linestyle='--', linewidth=1.5)
                ax_opt.axvline(
                    current_lab_center,
                    linestyle=':', linewidth=1.8,
                    label='Current LAB Control Center'
                )

                # Active LINE limits and exact target midpoint.
                ax_opt.axhline(
                    active_line_lsl,
                    linestyle=':', linewidth=1.8,
                    label=f'Active LINE Limits ({active_limit_name})'
                )
                ax_opt.axhline(active_line_usl, linestyle=':', linewidth=1.8)
                ax_opt.axhline(
                    line_target_center,
                    linestyle='-.', linewidth=2.0,
                    label=f'LINE Target Center ({line_target_center:.2f})'
                )

                if pd.notna(current_line_center):
                    ax_opt.axhline(
                        current_line_center,
                        linestyle='--', linewidth=1.3,
                        label=f'Current LINE Center ({current_line_center:.2f})'
                    )

                if pd.notna(slope):
                    x_reg = np.linspace(
                        df_task3[lab_gloss_col].min(),
                        df_task3[lab_gloss_col].max(),
                        100
                    )
                    y_reg = intercept + slope * x_reg
                    ax_opt.plot(
                        x_reg,
                        y_reg,
                        linewidth=1.8,
                        label=f'Linear Fit (R²={task3_r2:.3f})'
                    )

                if provisional_safe is not None:
                    ax_opt.axvspan(
                        float(provisional_safe["LAB Lower"]),
                        float(provisional_safe["LAB Upper"]),
                        alpha=0.10,
                        label='Provisional Safe LAB Range'
                    )

                if pd.notna(optimized_lab_center):
                    ax_opt.axvline(
                        optimized_lab_center,
                        linestyle='-.', linewidth=2.2,
                        label=f'Optimized LAB Center ({optimized_lab_center:.2f})'
                    )
                    ax_opt.axvspan(
                        optimized_lab_lcl,
                        optimized_lab_ucl,
                        alpha=0.08,
                        label='Model-Centered LAB Band'
                    )

                if adaptive_status in ["MODEL_BASED_PILOT", "DIRECTION_ONLY_PILOT"]:
                    ax_opt.axvline(
                        next_pilot_target,
                        linestyle='--', linewidth=2.0,
                        label=f'Next Pilot LAB Target ({next_pilot_target:.2f})'
                    )

                ax_opt.set_title(
                    f"LAB Input vs LINE Output: {selected_paint}",
                    fontsize=15,
                    fontweight="bold",
                    pad=18
                )
                ax_opt.set_xlabel("LAB Input Gloss (GU)")
                ax_opt.set_ylabel("LINE Output Gloss (GU)")
                ax_opt.grid(True, alpha=0.35)
                ax_opt.legend(
                    bbox_to_anchor=(1.02, 1),
                    loc="upper left",
                    frameon=True,
                    edgecolor="black"
                )
                fig_opt.subplots_adjust(right=0.76)
                st.pyplot(fig_opt)

                # =====================================================
                # HISTORICAL CANDIDATE TABLE
                # =====================================================
                st.markdown("#### Historical Candidate LAB Range Evaluation")

                if not candidate_df.empty:
                    candidate_view = candidate_df.copy()
                    candidate_view["LAB Range"] = candidate_view.apply(
                        lambda r: fmt_range(r["LAB Lower"], r["LAB Upper"]),
                        axis=1
                    )
                    candidate_view["Coverage (%)"] = (
                        candidate_view["Coverage"] * 100
                    ).round(1)
                    candidate_view["LINE Pass (%)"] = (
                        candidate_view["LINE Pass Rate"] * 100
                    ).round(1)
                    candidate_view["95% Pass LCB (%)"] = (
                        candidate_view["95% Pass LCB"] * 100
                    ).round(1)

                    for c in [
                        "LAB Center",
                        "Width",
                        "LINE Center",
                        "LINE Median",
                        "LINE Target",
                        "Center Deviation",
                        "Center Shift",
                        "Safety Margin",
                        "LINE SD",
                        "LINE P05",
                        "LINE P95",
                        "P90 Width"
                    ]:
                        candidate_view[c] = candidate_view[c].round(2)

                    candidate_view["Safety Decision"] = np.where(
                        candidate_view["Safety Eligible"],
                        "Safe",
                        "Not Safe"
                    )
                    candidate_view["Center Decision"] = np.where(
                        candidate_view["Centered Eligible"],
                        "Centered",
                        "Not Centered"
                    )

                    candidate_view = candidate_view.sort_values(
                        by=[
                            "Safety Eligible",
                            "Centered Eligible",
                            "Center Deviation",
                            "LINE SD",
                            "Safety Margin",
                            "LINE Pass (%)",
                            "Coverage (%)",
                            "Width"
                        ],
                        ascending=[False, False, True, True, False, False, False, False]
                    )

                    show_cols = [
                        "LAB Range",
                        "LAB Center",
                        "Width",
                        "Coils",
                        "Coverage (%)",
                        "LINE Pass (%)",
                        "LINE Center",
                        "LINE Median",
                        "LINE Target",
                        "Center Deviation",
                        "Center Shift",
                        "Center Status",
                        "Safety Margin",
                        "LINE SD",
                        "LINE P05",
                        "LINE P95",
                        "P90 Width",
                        "95% Pass LCB (%)",
                        "Safety Decision",
                        "Center Decision"
                    ]

                    st.dataframe(
                        candidate_view[show_cols].head(30),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("Historical candidate scan could not be completed.")

                # =====================================================
                # METHOD SUMMARY
                # =====================================================
                with st.expander("ℹ️ Task 3 Method"):
                    st.markdown(
                        f"""
                        **Three-logics control method**

                        **Logic 1 — Historical Safety Control**
                        - Scan historical LAB input bands.
                        - Keep candidate bands that satisfy LINE pass rate, minimum historical coverage and confidence requirements.
                        - The selected provisional range is a historical safety guard band; it is not automatically the centered target.

                        **Logic 2 — Center-to-Center Optimization**
                        - Active LINE target center is fixed at the midpoint of the active LINE limits:
                          **({active_line_lsl:.2f} + {active_line_usl:.2f}) / 2 = {line_target_center:.2f} GU**.
                        - Current LAB control center is fixed at the midpoint of the active LAB limits:
                          **({active_lab_lcl:.2f} + {active_lab_ucl:.2f}) / 2 = {current_lab_center:.2f} GU**.
                        - Current LINE center is the mean LINE output of historical coils whose LAB values fall inside the active LAB control range.
                        - LINE Center Error = LINE Target Center − Current LINE Center.
                        - When the LAB→LINE model is reliable:
                          **Required LAB Shift = LINE Center Error / slope**.
                        - Optimized LAB Center = Current LAB Control Center + Required LAB Shift.
                        - The model-centered LAB band keeps the same width as the current LAB control band and shifts its center toward the calculated optimum.

                        **Logic 3 — Controlled Pilot Toward Optimized LAB Center**
                        - Do not jump directly to the full optimized center when the required movement is large.
                        - Limit each pilot to **±{task3_max_step:.2f} GU** and keep it near the historical LAB range.
                        - If R² is below the full-model threshold but slope direction remains usable, only a conservative direction-only pilot is allowed.
                        - If slope itself is too weak, Task 3 does not invent a LAB adjustment.
                        - After each pilot, append the new LAB + LINE result and rerun Task 3 so the center estimate and slope are updated.
                        """
                    )


            # TASK 4: KPI ACHIEVEMENT REPORT (independent of existing tasks)
            elif app_mode == "🎯 Task 4 - KPI Achievement Report":
                if auto_control:
                    st.subheader(f"🎯 Individual Gloss KPI — {selected_paint}")
                    show_registry_kpi(kpi_frame[kpi_frame[paint_code_col] == selected_paint], df_lab_raw, registered, batch_col, paint_code_col, date_col, lab_gloss_col)
                    st.stop()
                st.subheader(f"🎯 Gloss KPI Achievement Report — {selected_paint}")
                st.caption("管制成效評估 | Đánh giá hiệu quả kiểm soát")
                if not enable_phase2:
                    st.info("Enable Phase II and enter the actual control implementation date and limits in the sidebar.")
                elif batch_col != "TOPPAINT_BATCH_NO":
                    st.warning("Actual paint batch number is unavailable. KPI cannot use order numbers as paint batches.")
                else:
                    confirmed = st.checkbox("Confirm actual cutoff & limits", key=f"gloss_kpi_confirm_{selected_paint}")
                    before_limits={'LAB':(lab_before_lcl,lab_before_ucl),'LINE':(line_before_lcl,line_before_ucl)}
                    after_limits={'LAB':(lab_after_lcl,lab_after_ucl),'LINE':(line_after_lcl,line_after_ucl)}
                    if not confirmed:
                        st.warning("Confirm that the date and limits are actual implemented values, not automatic defaults.")
                    elif not all(np.isfinite(lim).all() and lim[0]<lim[1] for lim in after_limits.values()):
                        st.error("Invalid control limits: LCL must be less than UCL.")
                    else:
                        manual_registry=pd.DataFrame([{'Color_code':str(selected_paint).strip().upper(),'Control_Date':cutoff_date,'LAB_LCL':lab_after_lcl,'LAB_UCL':lab_after_ucl,'LINE_LCL':line_after_lcl,'LINE_UCL':line_after_ucl}])
                        show_registry_kpi(kpi_frame[kpi_frame[paint_code_col] == selected_paint],df_lab_raw,manual_registry,batch_col,paint_code_col,date_col,lab_gloss_col,manual_before=before_limits)

            # =========================================================
            # DATA TABLE SUMMARY (Always visible)
            # =========================================================
            with st.expander("📋 View Coil Data Details"):
                display_df = df_filtered[[date_col, 'Batch_Input_Date', batch_col, coil_col, 'Is_Phase_II', lab_gloss_col, line_north_col, line_south_col, 'LINE_Gloss']].copy()
                display_df['Batch_Input_Date'] = display_df['Batch_Input_Date'].dt.strftime('%Y-%m-%d')
                display_df.columns = ["Coil Prod Date", "Batch Inspect Date", "Batch Number", "Coil ID", "Uses New Limits?", "LAB Input", "LINE North", "LINE South", "LINE Avg"]
                display_df['LINE Avg'] = display_df['LINE Avg'].round(2)
                st.dataframe(display_df, use_container_width=True)
else:
    st.warning("No data found or file is missing. Please check the directory path.")
