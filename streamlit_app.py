import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Flight Delay Reliability Explorer (2024)", layout="wide"
)

# Light, clean visual theme
st.markdown(
    """
    <style>
    .main { background-color: #F8FAFC; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: str = "flights_top10_clean.csv") -> pd.DataFrame:
  df = pd.read_csv(path, low_memory=False)
  df["is_cancelled"] = df["is_cancelled"].astype(bool)
  df["dep_delayed_15"] = df["dep_delay"] > 15
  df["arr_delayed_15"] = df["arr_delay"] > 15
  return df


df = load_data()

st.title("Airline Reliability & Flight Delay Explorer (2024)")
st.caption(
    "Explore which airlines are truly reliable vs. only appearing reliable on"
    " average, how delays snowball across the day, and what drives delays."
)

# --- Global Filters (Top Bar) ---
with st.container():
  f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
  all_airlines = sorted(df["op_unique_carrier"].dropna().unique())
  selected_airlines = f1.multiselect(
      "Airlines (Top 10)",
      options=all_airlines,
      default=all_airlines,
      help="Filter across all views to compare specific carriers.",
  )

  top_origins = df["origin"].value_counts().head(20).index.tolist()
  selected_origin = f2.selectbox(
      "Origin Airport",
      options=["All Origins"] + sorted(top_origins),
      index=0,
  )

  min_m, max_m = int(df["month"].min()), int(df["month"].max())
  month_range = f3.slider(
      "Month Range",
      min_value=min_m,
      max_value=max_m,
      value=(min_m, max_m),
  )

  delay_stage = f4.radio(
      "Delay Stage",
      options=["Arrival Delay (ARR_DELAY)", "Departure Delay (DEP_DELAY)"],
      horizontal=True,
  )

delay_col = (
    "arr_delay" if delay_stage.startswith("Arrival") else "dep_delay"
)
delayed_15_col = (
    "arr_delayed_15" if delay_stage.startswith("Arrival") else "dep_delayed_15"
)

# Apply global filters
filtered = df[
    (df["op_unique_carrier"].isin(selected_airlines))
    & (df["month"].between(month_range[0], month_range[1]))
]
if selected_origin != "All Origins":
  filtered = filtered[filtered["origin"] == selected_origin]

if filtered.empty:
  st.warning(
      "No flights match the current filter selection. Broaden your filters."
  )
  st.stop()

# --- Aggregate Carrier Reliability Metrics ---
completed = filtered[~filtered["is_cancelled"]].copy()

total_by_carrier = (
    filtered.groupby("op_unique_carrier")
    .agg(
        total_flights=("op_unique_carrier", "count"),
        cancel_rate_pct=("is_cancelled", lambda s: s.mean() * 100),
    )
    .reset_index()
)

perf_by_carrier = (
    completed.groupby("op_unique_carrier")
    .agg(
        completed_flights=("op_unique_carrier", "count"),
        delay_15_pct=(delayed_15_col, lambda s: s.mean() * 100),
        mean_delay=(delay_col, "mean"),
        median_delay=(delay_col, "median"),
        p90_delay=(delay_col, lambda s: np.nanpercentile(s.dropna(), 90)),
        mean_air_recovery=("air_recovery_min", "mean"),
    )
    .reset_index()
)

rel_df = total_by_carrier.merge(perf_by_carrier, on="op_unique_carrier")
rel_df["mean_median_gap"] = rel_df["mean_delay"] - rel_df["median_delay"]

# --- KPI Summary Strip ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Flights", f"{len(filtered):,}")
k2.metric(
    "Avg Significant Delay (>15m)",
    f"{completed[delayed_15_col].mean() * 100:.1f}%",
)
k3.metric("Mean Delay", f"{completed[delay_col].mean():.1f} min")
k4.metric("Cancellation Rate", f"{filtered['is_cancelled'].mean() * 100:.2f}%")

st.divider()

# ==============================================================================
# SECTION 1: CORE FOCUS — AIRLINE RELIABILITY (SCATTER + MEAN VS MEDIAN)
# ==============================================================================
st.subheader(
    "1. Airline Reliability: Delay Frequency vs. Severity (True vs. Apparent"
    " Reliability)"
)
st.caption(
    "How to read: Bottom-left = lowest delay rate and lowest delay duration"
    " (most reliable). Bubble size = flight volume; color = cancellation rate."
)

col_left, col_right = st.columns([3, 2])

with col_left:
  y_metric_choice = st.radio(
      "Y-Axis Severity Metric:",
      options=["Mean Delay (min)", "Median Delay (min)"],
      horizontal=True,
      key="scatter_y_metric",
  )
  y_col = "mean_delay" if y_metric_choice.startswith("Mean") else "median_delay"

  fig_scatter = px.scatter(
      rel_df,
      x="delay_15_pct",
      y=y_col,
      size="total_flights",
      color="cancel_rate_pct",
      text="op_unique_carrier",
      color_continuous_scale="Tealrose",
      size_max=45,
      labels={
          "delay_15_pct": "Significant Delay Rate (% flights > 15 min)",
          y_col: y_metric_choice,
          "cancel_rate_pct": "Cancellation Rate (%)",
          "total_flights": "Total Flights",
          "op_unique_carrier": "Airline",
      },
      hover_data={
          "op_unique_carrier": True,
          "total_flights": ":,",
          "delay_15_pct": ":.2f",
          "mean_delay": ":.2f",
          "median_delay": ":.2f",
          "p90_delay": ":.1f",
          "cancel_rate_pct": ":.2f",
          "mean_air_recovery": ":.2f",
      },
  )

  # Quadrant reference lines (medians across airlines)
  med_x = rel_df["delay_15_pct"].median()
  med_y = rel_df[y_col].median()
  fig_scatter.add_vline(
      x=med_x, line_dash="dash", line_color="#94A3B8", opacity=0.7
  )
  fig_scatter.add_hline(
      y=med_y, line_dash="dash", line_color="#94A3B8", opacity=0.7
  )
  fig_scatter.update_traces(
      textposition="top center",
      marker=dict(line=dict(width=1, color="#1E293B")),
  )
  fig_scatter.update_layout(
      height=460,
      plot_bgcolor="white",
      margin=dict(l=20, r=20, t=30, b=20),
  )
  st.plotly_chart(fig_scatter, use_container_width=True)

with col_right:
  st.markdown("**Mean vs. Median Delay Gap (Outlier Sensitivity)**")
  st.caption(
      "A large gap between Mean and Median indicates severe tail delays that"
      " skew averages."
  )
  dumbbell_df = rel_df.sort_values("delay_15_pct", ascending=True)
  fig_gap = go.Figure()
  for _, row in dumbbell_df.iterrows():
    fig_gap.add_trace(
        go.Scatter(
            x=[row["median_delay"], row["mean_delay"]],
            y=[row["op_unique_carrier"], row["op_unique_carrier"]],
            mode="lines",
            line=dict(color="#CBD5E1", width=3),
            showlegend=False,
            hoverinfo="skip",
        )
    )
  fig_gap.add_trace(
      go.Scatter(
          x=dumbbell_df["median_delay"],
          y=dumbbell_df["op_unique_carrier"],
          mode="markers",
          name="Median Delay (min)",
          marker=dict(color="#0284C7", size=11),
      )
  )
  fig_gap.add_trace(
      go.Scatter(
          x=dumbbell_df["mean_delay"],
          y=dumbbell_df["op_unique_carrier"],
          mode="markers",
          name="Mean Delay (min)",
          marker=dict(color="#E11D48", size=11),
      )
  )
  fig_gap.update_layout(
      height=460,
      xaxis_title="Delay (minutes)",
      yaxis_title="Airline (ordered by >15m delay %)",
      plot_bgcolor="white",
      legend=dict(orientation="h", y=1.08),
      margin=dict(l=20, r=20, t=40, b=20),
  )
  st.plotly_chart(fig_gap, use_container_width=True)

st.divider()

# ==============================================================================
# SECTION 2: SNOWBALL EFFECT (HEATMAP) & DELAY CAUSES (STACKED BAR)
# ==============================================================================
c_hm, c_bar = st.columns(2)

with c_hm:
  st.subheader("2. Snowball Effect: Departure Hour × Day of Week")
  hm_data = (
      completed[completed["dep_hour"].between(5, 23)]
      .groupby(["day_of_week", "dep_hour"])[delayed_15_col]
      .mean()
      .mul(100)
      .reset_index()
  )
  day_names = {
      1: "Mon",
      2: "Tue",
      3: "Wed",
      4: "Thu",
      5: "Fri",
      6: "Sat",
      7: "Sun",
  }
  hm_data["day_name"] = hm_data["day_of_week"].map(day_names)
  hm_pivot = hm_data.pivot(
      index="day_name", columns="dep_hour", values=delayed_15_col
  )
  ordered_days = [
      d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in hm_pivot.index
  ]
  hm_pivot = hm_pivot.loc[ordered_days]

  fig_hm = px.imshow(
      hm_pivot,
      color_continuous_scale="YlOrRd",
      aspect="auto",
      labels=dict(
          x="Scheduled Departure Hour",
          y="Day of Week",
          color="Delayed >15m (%)",
      ),
  )
  fig_hm.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20))
  st.plotly_chart(fig_hm, use_container_width=True)

with c_bar:
  st.subheader("3. Delay Causes Breakdown by Airline")
  cause_cols = [
      "carrier_delay",
      "weather_delay",
      "nas_delay",
      "late_aircraft_delay",
  ]
  cause_df = (
      completed.groupby("op_unique_carrier")[cause_cols].sum().reset_index()
  )
  cause_long = cause_df.melt(
      id_vars="op_unique_carrier",
      value_vars=cause_cols,
      var_name="Cause",
      value_name="Total_Minutes",
  )
  cause_labels = {
      "carrier_delay": "Carrier",
      "weather_delay": "Weather",
      "nas_delay": "NAS / Air Traffic",
      "late_aircraft_delay": "Late Aircraft",
  }
  cause_long["Cause"] = cause_long["Cause"].map(cause_labels)

  bar_mode = st.radio(
      "Bar Scale:",
      options=["Relative Share (%)", "Total Delay Minutes"],
      horizontal=True,
      key="bar_scale_mode",
  )
  groupnorm = "percent" if bar_mode.startswith("Relative") else None

  fig_bar = px.bar(
      cause_long,
      x="op_unique_carrier",
      y="Total_Minutes",
      color="Cause",
      barnorm=groupnorm,
      color_discrete_sequence=["#0284C7", "#38BDF8", "#94A3B8", "#F59E0B"],
      labels={
          "op_unique_carrier": "Airline",
          "Total_Minutes": (
              "Share of Delay (%)"
              if groupnorm
              else "Total Delay Minutes"
          ),
      },
  )
  fig_bar.update_layout(
      height=365,
      plot_bgcolor="white",
      legend=dict(orientation="h", y=1.12),
      margin=dict(l=20, r=20, t=40, b=20),
  )
  st.plotly_chart(fig_bar, use_container_width=True)
