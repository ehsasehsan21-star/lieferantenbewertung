import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lieferantenbewertung",
    page_icon="🏭",
    layout="wide"
)

# ── Data ──────────────────────────────────────────────────────────────────────
MONTHS = ["Jan","Feb","Mär","Apr","Mai","Jun","Jul","Aug","Sep","Okt","Nov","Dez"]

SUPPLIERS = {
    "Müller GmbH":        {"kategorie": "Metall",     "land": "DE", "vertrag": 480000,
        "liefertreue":      [96,97,95,94,96,97,95,62,96,97,95,94],
        "qualitaet":        [98,98,99,98,97,99,98,97,98,99,98,97],
        "reklamation":      [0.8,0.9,0.7,0.8,1.0,0.8,0.9,0.8,0.7,0.9,0.8,0.7],
        "preisabweichung":  [0.2,0.5,0.3,-0.1,0.4,0.2,0.1,0.3,0.2,0.1,0.3,0.2],
        "lieferzeit":       [5,5,6,5,5,6,5,5,6,5,5,6]},

    "Kovač d.o.o.":       {"kategorie": "Elektronik", "land": "HR", "vertrag": 320000,
        "liefertreue":      [91,92,90,89,91,92,88,87,92,93,91,90],
        "qualitaet":        [95,96,94,95,96,95,94,95,93,78,95,96],
        "reklamation":      [1.2,1.1,1.3,1.2,1.1,1.2,1.3,1.2,1.1,4.8,1.2,1.1],
        "preisabweichung":  [1.2,1.5,1.3,1.1,1.4,1.2,1.3,1.5,1.1,1.2,8.4,1.3],
        "lieferzeit":       [8,8,9,8,7,8,9,8,8,9,8,7]},

    "Nordic Parts AB":    {"kategorie": "Kunststoff", "land": "SE", "vertrag": 215000,
        "liefertreue":      [88,89,87,90,88,87,89,88,87,90,88,87],
        "qualitaet":        [97,96,97,96,97,96,97,96,97,96,97,96],
        "reklamation":      [1.5,1.4,1.6,1.5,1.4,1.5,1.6,1.5,1.4,1.5,1.6,1.5],
        "preisabweichung":  [-0.3,-0.2,-0.4,-0.3,-0.2,-0.3,-0.4,-0.3,-0.2,-0.3,-0.4,-0.3],
        "lieferzeit":       [12,11,13,12,11,12,13,12,11,12,13,12]},

    "Iberia Suministros": {"kategorie": "Metall",     "land": "ES", "vertrag": 390000,
        "liefertreue":      [93,94,92,93,91,92,93,94,93,65,91,92],
        "qualitaet":        [96,97,95,96,97,95,96,97,95,96,97,95],
        "reklamation":      [1.0,0.9,1.1,1.0,0.9,1.0,1.1,1.0,0.9,1.0,1.1,1.0],
        "preisabweichung":  [0.5,0.6,0.4,0.5,0.6,0.5,0.4,0.5,0.6,0.5,0.4,3.1],
        "lieferzeit":       [7,7,8,7,7,8,7,7,8,7,7,8]},

    "TechFlow AG":        {"kategorie": "Elektronik", "land": "CH", "vertrag": 560000,
        "liefertreue":      [97,98,96,97,98,97,96,97,98,97,96,97],
        "qualitaet":        [99,99,98,99,99,98,99,99,98,99,99,98],
        "reklamation":      [0.5,0.6,0.4,0.5,0.6,0.5,0.4,0.5,0.6,0.5,0.4,0.5],
        "preisabweichung":  [0.1,0.2,0.1,0.0,0.1,0.2,0.1,0.0,0.1,0.2,0.1,0.0],
        "lieferzeit":       [4,4,5,4,4,5,4,4,5,4,4,5]},
}

KPI_INFO = {
    "liefertreue":     {"label": "Liefertreue (%)",      "unit": "%", "higher_is_better": True,  "ziel": "≥ 95 %"},
    "qualitaet":       {"label": "Qualitätsrate (%)",     "unit": "%", "higher_is_better": True,  "ziel": "≥ 97 %"},
    "reklamation":     {"label": "Reklamationsquote (%)", "unit": "%", "higher_is_better": False, "ziel": "< 1.0 %"},
    "preisabweichung": {"label": "Preisabweichung (%)",   "unit": "%", "higher_is_better": False, "ziel": "< ±1.0 %"},
    "lieferzeit":      {"label": "Lieferzeit (Tage)",     "unit": "d", "higher_is_better": False, "ziel": "Zielwert"},
}

# ── Helper functions ──────────────────────────────────────────────────────────
def get_df(name):
    s = SUPPLIERS[name]
    return pd.DataFrame({
        "Monat": MONTHS,
        **{k: s[k] for k in KPI_INFO}
    })

def z_score(series):
    mean, std = series.mean(), series.std()
    if std == 0:
        return pd.Series([0]*len(series)), mean, std
    return (series - mean) / std, mean, std

def detect_anomalies(df):
    rows = []
    for key, info in KPI_INFO.items():
        zs, mean, std = z_score(df[key])
        for i, (z, val) in enumerate(zip(zs, df[key])):
            z_signed = -z if info["higher_is_better"] else z
            if z_signed >= 2:
                rows.append({
                    "Monat": MONTHS[i],
                    "KPI": info["label"],
                    "key": key,
                    "Wert": val,
                    "Mittelwert": round(mean, 2),
                    "Z-Score": round(z_signed, 2),
                    "Schwere": "🔴 Kritisch" if z_signed >= 3 else "🟡 Warnung",
                    "idx": i,
                })
    return pd.DataFrame(rows).sort_values("Z-Score", ascending=False) if rows else pd.DataFrame()

def score_supplier(df):
    lt = df["liefertreue"].mean()
    q  = df["qualitaet"].mean()
    r  = df["reklamation"].mean()
    p  = df["preisabweichung"].abs().mean()
    return round(lt * 0.35 + q * 0.35 + max(0, 100 - r * 15) * 0.15 + max(0, 100 - p * 10) * 0.15)

def score_color(s):
    if s >= 95: return "🟢"
    if s >= 85: return "🟡"
    return "🔴"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏭 Lieferantenbewertung")
    st.markdown("---")

    st.markdown("**Lieferant auswählen**")
    supplier_scores = {n: score_supplier(get_df(n)) for n in SUPPLIERS}
    supplier_options = [
        f"{score_color(v)}  {n}  (Score: {v})"
        for n, v in supplier_scores.items()
    ]
    selected_idx = st.radio(
        "Lieferant",
        range(len(supplier_options)),
        format_func=lambda i: supplier_options[i],
        label_visibility="collapsed"
    )
    selected_name = list(SUPPLIERS.keys())[selected_idx]
    supplier = SUPPLIERS[selected_name]

    st.markdown("---")
    st.markdown("**Ansicht**")
    view = st.radio(
        "Ansicht",
        ["📊 Übersicht", "📈 KPI-Analyse", "⚠️ Anomalien"],
        label_visibility="collapsed"
    )

# ── Load data ─────────────────────────────────────────────────────────────────
df = get_df(selected_name)
anomalies = detect_anomalies(df)
score = score_supplier(df)

# ── Header ────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(f"## {selected_name}")
    st.markdown(
        f"**Kategorie:** {supplier['kategorie']} &nbsp;|&nbsp; "
        f"**Land:** {supplier['land']} &nbsp;|&nbsp; "
        f"**Vertrag:** {supplier['vertrag']:,} €"
    )
with col_h2:
    color = "green" if score >= 95 else "orange" if score >= 85 else "red"
    st.markdown(
        f"<div style='text-align:center; padding:10px; border-radius:12px; "
        f"border: 2px solid {color};'>"
        f"<div style='font-size:11px; color:gray;'>Gesamtscore</div>"
        f"<div style='font-size:36px; font-weight:bold; color:{color};'>{score}</div>"
        f"</div>",
        unsafe_allow_html=True
    )

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 1: ÜBERSICHT
# ══════════════════════════════════════════════════════════════════════════════
if view == "📊 Übersicht":

    # KPI cards
    cols = st.columns(5)
    card_data = [
        ("🚚 Liefertreue",      f"{df['liefertreue'].mean():.1f} %",      df['liefertreue'].mean() >= 95),
        ("✅ Qualitätsrate",    f"{df['qualitaet'].mean():.1f} %",         df['qualitaet'].mean() >= 97),
        ("📋 Reklamationen",    f"{df['reklamation'].mean():.2f} %",       df['reklamation'].mean() < 1.0),
        ("💶 Preisabweichung",  f"{df['preisabweichung'].abs().mean():.2f} %", df['preisabweichung'].abs().mean() < 1.0),
        ("⚠️ Anomalien",       str(len(anomalies)),                        len(anomalies) == 0),
    ]
    for col, (label, value, good) in zip(cols, card_data):
        bg = "#d4edda" if good else "#f8d7da"
        col.markdown(
            f"<div style='background:{bg}; padding:14px; border-radius:10px; text-align:center;'>"
            f"<div style='font-size:12px; color:#555;'>{label}</div>"
            f"<div style='font-size:24px; font-weight:bold;'>{value}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    st.markdown("### Jahresverlauf — alle KPIs")
    for key, info in KPI_INFO.items():
        fig = px.area(
            df, x="Monat", y=key,
            title=f"{info['label']} — Ziel: {info['ziel']}",
            labels={key: info["label"], "Monat": ""},
        )
        fig.update_traces(line_color="#378ADD", fillcolor="rgba(55,138,221,0.1)")
        fig.update_layout(height=200, margin=dict(l=0, r=0, t=40, b=0),
                          plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Lieferantenvergleich — Gesamtscore")
    comp_df = pd.DataFrame([
        {"Lieferant": n.split()[0], "Score": v, "Farbe": "green" if v >= 95 else "orange" if v >= 85 else "red"}
        for n, v in supplier_scores.items()
    ])
    fig2 = px.bar(comp_df, x="Lieferant", y="Score", color="Farbe",
                  color_discrete_map={"green":"#1D9E75","orange":"#BA7517","red":"#A32D2D"},
                  text="Score")
    fig2.add_hline(y=95, line_dash="dash", line_color="#1D9E75", annotation_text="Ziel 95")
    fig2.add_hline(y=85, line_dash="dash", line_color="#BA7517", annotation_text="Warnung 85")
    fig2.update_layout(showlegend=False, height=280, yaxis_range=[60, 100],
                       plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 2: KPI-ANALYSE
# ══════════════════════════════════════════════════════════════════════════════
elif view == "📈 KPI-Analyse":

    kpi_choice = st.selectbox(
        "KPI auswählen",
        list(KPI_INFO.keys()),
        format_func=lambda k: KPI_INFO[k]["label"]
    )
    info = KPI_INFO[kpi_choice]
    series = df[kpi_choice]
    zs, mean, std = z_score(series)

    # Stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mittelwert (μ)",  f"{mean:.2f} {info['unit']}")
    c2.metric("Std.-Abw. (σ)",   f"{std:.2f} {info['unit']}")
    c3.metric("Minimum",         f"{series.min():.1f} {info['unit']}")
    c4.metric("Maximum",         f"{series.max():.1f} {info['unit']}")

    # Chart with anomaly bands
    warn_line = mean - 2*std if info["higher_is_better"] else mean + 2*std
    crit_line = mean - 3*std if info["higher_is_better"] else mean + 3*std

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=MONTHS, y=series,
        mode="lines+markers", name=info["label"],
        line=dict(color="#378ADD", width=2.5),
        marker=dict(
            color=["#A32D2D" if abs(z) >= 3 else "#BA7517" if abs(z) >= 2 else "#378ADD"
                   for z in ((-zs) if info["higher_is_better"] else zs)],
            size=[10 if abs(z) >= 2 else 6 for z in zs],
        )
    ))
    fig.add_hline(y=mean,      line_dash="dot",  line_color="gray",    annotation_text="μ (Mittel)")
    fig.add_hline(y=warn_line, line_dash="dash", line_color="#BA7517", annotation_text="±2σ Warnung")
    fig.add_hline(y=crit_line, line_dash="dash", line_color="#A32D2D", annotation_text="±3σ Kritisch")
    fig.update_layout(
        title=f"{info['label']} — Jahresverlauf mit Anomalie-Schwellenwerten",
        height=360, plot_bgcolor="white", paper_bgcolor="white",
        xaxis_title="", yaxis_title=info["label"]
    )
    st.plotly_chart(fig, use_container_width=True)

    # Monthly table
    st.markdown("### Monatliche Werte")
    table_df = df[["Monat", kpi_choice]].copy()
    table_df["Z-Score"] = [
        round((-z if info["higher_is_better"] else z), 2) for z in zs
    ]
    table_df["Status"] = table_df["Z-Score"].apply(
        lambda z: "🔴 Kritisch" if z >= 3 else "🟡 Warnung" if z >= 2 else "✅ Normal"
    )
    table_df.columns = ["Monat", info["label"], "Z-Score", "Status"]
    st.dataframe(table_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 3: ANOMALIEN
# ══════════════════════════════════════════════════════════════════════════════
elif view == "⚠️ Anomalien":

    n_krit = len(anomalies[anomalies["Schwere"] == "🔴 Kritisch"]) if not anomalies.empty else 0
    n_warn = len(anomalies[anomalies["Schwere"] == "🟡 Warnung"])  if not anomalies.empty else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Kritische Anomalien", n_krit)
    c2.metric("🟡 Warnungen",           n_warn)
    c3.metric("📐 Analysierte KPIs",    5)

    st.info(
        "**Methode:** Z-Score-Analyse | "
        "Warnung bei |z| ≥ 2 · Kritisch bei |z| ≥ 3 "
        "(bezogen auf den Jahresdurchschnitt des jeweiligen KPI)"
    )

    if anomalies.empty:
        st.success("✅ Keine Anomalien erkannt – alle KPIs im Normalbereich.")
    else:
        st.markdown("### Erkannte Anomalien")
        display = anomalies[["Schwere","Monat","KPI","Wert","Mittelwert","Z-Score"]].copy()
        st.dataframe(display, use_container_width=True, hide_index=True)

        # Heatmap
        st.markdown("### Anomalie-Heatmap")
        heat = pd.DataFrame(index=[i["label"] for i in KPI_INFO.values()], columns=MONTHS, data=0.0)
        for _, row in anomalies.iterrows():
            heat.loc[row["KPI"], row["Monat"]] = row["Z-Score"]

        fig_h = px.imshow(
            heat.astype(float),
            color_continuous_scale=["white", "#FAC775", "#A32D2D"],
            zmin=0, zmax=4,
            text_auto=".1f",
            aspect="auto",
            title="Z-Score je KPI und Monat (rot = kritisch)"
        )
        fig_h.update_layout(height=280, coloraxis_colorbar_title="Z-Score",
                            plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_h, use_container_width=True)
