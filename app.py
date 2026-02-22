import streamlit as st
import pandas as pd
import plotly.express as px

# 1. Page Configuration
st.set_page_config(page_title="SOC Command Center", layout="wide")

# 2. High-Visibility Professional Styling
st.markdown("""
    <style>
    /* Clean white background with high-contrast text */
    .stApp { background-color: #FFFFFF; color: #1C1E21; }
    
    /* Left Sidebar: Professional Navy */
    section[data-testid="stSidebar"] {
        background-color: #001529;
        color: white;
    }
    section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] label {
        color: white !important;
    }

    /* Metric Cards: High Contrast with Color Coding */
    div.stMetric { 
        background-color: #F0F2F5; 
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #001529;
    }

    /* Header Styling */
    h1, h2, h3 { 
        color: #001529 !important; 
        font-weight: 800;
        font-family: 'Segoe UI', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Data Loading
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("security_logs.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except:
        return None

df = load_data()

if df is not None:
    # --- LEFT SIDEBAR NAVIGATION ---
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/shield.png", width=80)
        st.title("Admin Console")
        st.markdown("---")
        
        st.subheader("📊 Data Scoping")
        # Multi-selects for precise control
        selected_threats = st.multiselect("Threat Vectors", 
                                          options=df['threat_type'].unique(), 
                                          default=df['threat_type'].unique())
        
        selected_severity = st.multiselect("Risk Level", 
                                           options=df['severity'].unique(), 
                                           default=df['severity'].unique())
        
        st.markdown("---")
        st.info("System Status: Online\nBuild: 2026.Q1")

    # Filtered Data
    filt_df = df[
        (df['threat_type'].isin(selected_threats)) & 
        (df['severity'].isin(selected_severity))
    ]

    # --- MAIN INTERFACE ---
    st.title("🔐 Enterprise Security Audit Dashboard")
    st.write("Comprehensive analysis of real-time security events and mitigation performance.")

    # --- ROW 1: KPI METRICS ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Events", len(filt_df))
    with k2:
        st.metric("Mean Confidence", f"{filt_df['confidence_score'].mean():.1f}%")
    with k3:
        st.metric("Mitigated Threats", filt_df['is_resolved'].sum())
    with k4:
        # Calculate response time avg
        avg_res = filt_df['response_time_minutes'].mean()
        st.metric("Avg Response Time", f"{avg_res:.1f} min")

    st.markdown("---")

    # --- ROW 2: DETAILED HISTOGRAM & BAR CHART ---
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📈 Threat Distribution (Histogram)")
        # Histogram showing the frequency of response times across different severities
        fig_hist = px.histogram(filt_df, x="response_time_minutes", color="severity",
                                 nbins=20, barmode="overlay",
                                 color_discrete_map={'Critical': '#D32F2F', 'High': '#EF6C00', 'Medium': '#FBC02D', 'Low': '#388E3C'},
                                 labels={'response_time_minutes': 'Response Time (min)'})
        fig_hist.update_layout(plot_bgcolor='white', paper_bgcolor='white', bargap=0.1)
        st.plotly_chart(fig_hist, use_container_width=True)
        st.caption("Analyzes the frequency of response times; overlaps show efficiency across risk levels.")

    with col_right:
        st.subheader("📊 Top Targets by Event Count (Bar Chart)")
        # Grouping data for a clear bar chart
        system_data = filt_df['affected_system'].value_counts().reset_index()
        system_data.columns = ['System', 'Incident Count']
        
        fig_bar = px.bar(system_data, x='Incident Count', y='System', 
                          orientation='h', color='Incident Count',
                          color_continuous_scale='Blues',
                          text_auto=True)
        fig_bar.update_layout(plot_bgcolor='white', paper_bgcolor='white', yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_bar, use_container_width=True)
        st.caption("Visualizes the most targeted internal systems in the current scope.")

    # --- ROW 3: DETAILED MITIGATION ANALYSIS ---
    st.markdown("---")
    st.subheader("📋 Master Incident Audit Log")
    
    # Adding a search feature specifically for the table
    search_term = st.text_input("Search Logs (IP or Hostname):")
    if search_term:
        table_df = filt_df[filt_df.apply(lambda row: search_term.lower() in str(row).lower(), axis=1)]
    else:
        table_df = filt_df

    st.dataframe(table_df.sort_values('timestamp', ascending=False), use_container_width=True)

    # --- WORK DONE SUMMARY ---
    st.markdown("---")
    st.write("### 📜 Analyst Conclusion")
    summary_col1, summary_col2 = st.columns(2)
    with summary_col1:
        st.warning(f"**Operational Risk:** {len(filt_df[filt_df['severity']=='Critical'])} Critical alerts require immediate administrative review.")
    with summary_col2:
        st.success(f"**Efficiency:** Current mitigation rate is {((filt_df['is_resolved'].sum()/len(filt_df))*100 if len(filt_df)>0 else 0):.1f}% across all vectors.")

else:
    st.error("Missing Data: Please verify 'security_logs.csv' is in the project root folder.")