'''
Values are log-transformed
Single report for Filtered CRM data.
'''

from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------------------------------------------------
# Global column name constants
# --------------------------------------------------------------------------
MANU_COL = "Manufacturer Parent Company"
SALES_COL = "Commission Amount"

# --------------------------------------------------------------------------
# Optional outputs (functionality kept but disabled by default)
# Used for manuel review of the data. in case of low confidence in the clustering.
# --------------------------------------------------------------------------
SAVE_FILTERED_SALES_DATA = False
SAVE_PLOTS = False

# ------------------------------------------------------------------------------
# Define region groups here
# Keys = group names (used in filenames), values = list of regions
# ------------------------------------------------------------------------------
#
# **********No longer used in this script. but kept for reference.**************
#
# ------------------------------------------------------------------------------
REGION_GROUPS = {
    "Jonathon Brothers MS": ["MSN", "MSS"],
    "Jonathon Brothers AL": ["ALC", "ALN", "ALS"],
    "Nick Kallstrom": ["TNE", "TNC", "TNW"],
    "Mike DeMartino": ["FLC", "FLCW", "FLSW"],
    "Paul Brown": ["FLSE", "FLNE", "FLCE", "FLNW"],
    "GA": ["GAATL", "GAN", "GAS", "GAC"],
    "AR": ["AR"],
    "CA-NV-AZ-UT": ["AZ", "CAS", "CAN", "UT", "NVS", "NVN"],
    "HGC": ["HGC"],
    "N": ["N"],
    "OK": ["OK"],
    "LA": ["LA", "LAE", "LAW"],
    "LAE": ["LAE"],
    "LAW": ["LAW"],
    "NE": ["NE"],
    "SE": ["SE"],
    "SW": ["SW"],
    "W-NM": ["W", "NM"],
    
    # Add more groups as needed, e.g.:
    # "Group3_South": ["SOU", "SWC", "SEC"]
}

SALES_TEAM_GROUPS = {
    # EXAMPLES – replace with your real Sales Team names:
    "David Rodriguez": ["David Rodriguez"],
    # You can have multiple sales teams in a group, e.g.:
    # "ST - Jonathon All": ["Jonathon Brothers MS", "Jonathon Brothers AL"]
}

REGION_MANUFACTURER_GROUPS = {
    "TVT": {
        "regions": ["W", "HGC", "N", "SW", "LAE", "OK", "SE", "AR", "MSN", "LAW", "MSS", "NM", "NE"],
        "manufacturers": ["Southwire", "Minerallac", "Ammo Electric", "Reliance Controls", "Aida", "Structured Cable Products"]
    },
    "TECEx": {
        "regions": ["HGC", "LAW", "LAE", "N", "OK", "AR", "SW", "CAS", "SE", "W", "NE", "NM", "CAN", "NVN", "NVS", "LA"],
        "manufacturers": [
            "Bartec",
            "Akron",
            "Green Ignite",
            "Nemalux",
            "Macurco Inc. (TracXP)",
            "CMP",
            "E2S",
            "Eaton MTL",
            "GMI",
            "Guardian",
            "HazLoc Heaters"
        ]
    }
}


SALES_TEAM_REGION_GROUPS = {
    "Pete": {
        "regions": ["SW"],
        "sales_teams": ["SW"],
    },

    "Jerry Delso": {
        "regions": ["SW"],
        "sales_teams": ["Jerry Delso", "Jerry/Daniel"],
    },

    "Daniel Moreno": {
        "regions": ["SW"],
        "sales_teams": ["Daniel Moreno", "Jerry/Daniel"],
    },

    "Ryan Cranfill": {
        "regions": ["N"],
        "sales_teams": ["Trevor/Ryan", "Ryan Cranfill", "Taylor/Ryan", "Tyler/Ryan"],
    },

    "Tyler Evatt": {
        "regions": ["N"],
        "sales_teams": ["Tyler Evatt", "Tyler/Ryan", "Tyler/Trevor"],
    },

    "Taylor Robinson": {
        "regions": ["N"],
        "sales_teams": ["Taylor Robinson", "Taylor/Ryan", "Taylor/Trevor"],
    },

    "Brent Triplett": {
        "regions": ["HGC"],
        "sales_teams": ["Brent Triplett", "Brent/Oliver/Kevin/Rodney/Ryan", "Brent/Noemi", "Brent/Nathan"],
    },

    "Trevor Scott": {
        "regions": ["N"],
        "sales_teams": ["Trevor/Ryan", "Tyler/Trevor", "Trevor Scott", "Taylor/Trevor"],
    },

    "Greg Ellis": {
        "regions": ["OK"],
        "sales_teams": ["Greg Ellis"],
    },

    "Robert Sorbet": {
        "regions": ["HGC"],
        "sales_teams": ["Robert Sorbet", "Noemi/Robert"],
    },

    "Rodney Sydlik": {
        "regions": ["HGC"],
        "sales_teams": ["Rodney", "Brent/Oliver/Kevin/Rodney/Ryan", "Jeff/Rodney", "David/Rodney", "Noemi/Rodney"],
    },

    "David Kopinitz": {
        "regions": ["HGC"],
        "sales_teams": ["David Kopinitz", "Noemi/David/Steve L.", "David/Noemi", "Oliver/David", "Jeff/David", "David/Rodney", "David/Jeff"],
    },

    "Oliver Willingham": {
        "regions": ["HGC"],
        "sales_teams": ["Brent/Oliver/Kevin/Rodney/Ryan", "Oliver Willingham", "Oliver/Noemi", "Oliver/Kevin", "Oliver/David"],
    },

    "Noemi Holland": {
        "regions": ["HGC"],
        "sales_teams": ["Noemi/Steve", "Noemi Holland", "Oliver/Noemi", "Noemi/Jeff", "Noemi/David/Steve L.", "David/Noemi", "Noemi/Robert", "Brent/Noemi", "Noemi/Nathan", "Noemi/Rodney"],
    },

    "Jeff Shotts": {
        "regions": ["HGC"],
        "sales_teams": ["Jeff Shotts", "Noemi/Jeff", "Jeff/Mike", "Jeff/Rodney", "Jeff/Steve", "Jeff/Nathan", "Jeff/David", "David/Jeff"],
    },

    "Nathan Greaner": {
        "regions": ["HGC"],
        "sales_teams": ["Jeff/Nathan", "Brent/Nathan", "Noemi/Nathan", "Nathan Greaner"],
    },
}

# ------------------------------------------------------------------------------
# Load and clean the data (once)
# ------------------------------------------------------------------------------
df_base = pd.read_csv(
    'New Report.csv',
    encoding='cp1252',     # or encoding='latin1' (similar fallback)
    parse_dates=['Invoice Date']
)
df_base = df_base.dropna(subset=['Primary Customer ID'])
df_base = df_base[df_base['Commission Amount'] > 0]

# ------------------------------------------------------------------------------  
# Rolling 2-year window ending today (applies to ALL runs)
# ------------------------------------------------------------------------------  

# Use today's date (local time) as the end date
end_date = pd.Timestamp.today().normalize()

# Start date = the day after the same calendar date 2 years earlier
# Example: end = 2025-11-30 → start = 2023-12-01  (rolling 24 months)
start_date = end_date - pd.DateOffset(years=2) + pd.Timedelta(days=1)

print(f"Using rolling 2-year window from {start_date.date()} to {end_date.date()}")

# Filter base data by date range
df_base = df_base[
    (df_base['Invoice Date'] >= start_date) &
    (df_base['Invoice Date'] <= end_date)
]

if df_base.empty:
    print("No data found for the selected date range. Exiting.")
    exit()

'''
# (Kept for reference only - NOT used now)

# Prompt for regions and filter
user_input = input("Enter region(s), separated by commas (e.g., ALC, FLC)(Case sensitive): ").strip()
regions_to_include = [region.strip() for region in user_input.split(',') if region.strip()]
df = df[df['Customer Region'].isin(regions_to_include)]

# Handle case with no data after region filter
if df.empty:
    print("No data found for the selected region(s). Exiting.")
    exit()

# Prompt for Sales Team(s) and filter
sales_team_input = input("Enter Sales Team(s), separated by commas (or leave blank to include all): ").strip()
if sales_team_input:
    sales_teams_to_include = [team.strip() for team in sales_team_input.split(',') if team.strip()]
    df = df[df['Sales Team'].isin(sales_teams_to_include)]
'''

# ------------------------------------------------------------------------------
# Timestamp & date label (shared across groups)
# ------------------------------------------------------------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M")
date_range_label = f"{start_date.year}{start_date.month:02d}_{end_date.year}{end_date.month:02d}"

# --------------------------------------------------------------------------
# SINGLE output folder for ALL groups
# --------------------------------------------------------------------------
BASE_OUTPUT_DIR = os.path.join(os.getcwd(), "ALL_RFM_OUTPUT")
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

# Collect all low-confidence cluster separations across all groups
LOW_CONF_SUMMARY = []


# ------------------------------------------------------------------------------
# Full RFM + clustering pipeline (single filtered dataset)
# ------------------------------------------------------------------------------
def run_rfm(df, run_label: str):
    output_dir = BASE_OUTPUT_DIR

    if df.empty:
        print(f"[{run_label}] No data in the selected date range. Skipping.")
        return

    # Work on a copy to avoid messing with caller DataFrame
    df = df.copy()

    if SAVE_FILTERED_SALES_DATA:
        filtered_data_filename = os.path.join(
            output_dir,
            f'Filtered_SalesData_{run_label}_{date_range_label}_{timestamp}.csv'
        )
        df.to_csv(filtered_data_filename, index=False)
        print(f"[{run_label}] Saved filtered sales data to {filtered_data_filename}")

    # Define reference date
    today = df['Invoice Date'].max() + pd.Timedelta(days=1)

    # Create an alternate identifier for frequency
    df['Alt_ID'] = df['Invoice Number']

    # If Invoice Number is blank, use PO Number
    df.loc[df['Alt_ID'].isna() | (df['Alt_ID'] == ''), 'Alt_ID'] = df['PO Number']

    # If still blank, use synthetic fallback ID: Primary Customer ID + static date
    fallback_mask = df['Alt_ID'].isna() | (df['Alt_ID'] == '')
    df.loc[fallback_mask, 'Alt_ID'] = (
        df.loc[fallback_mask, 'Primary Customer ID'].astype(str) + '_2022-01-01'
    )

    #  Create RFM features
    rfm = df.groupby(['Primary Customer ID', 'Primary Customer']).agg({
        'Invoice Date': lambda x: (today - x.max()).days,
        'Alt_ID': 'nunique',
        'Commission Amount': 'sum'
    }).reset_index()

    rfm.columns = ['Primary Customer ID', 'Primary Customer', 'Recency', 'Frequency', 'Monetary']

    # Add Region and Sales Team back into RFM table
    customer_regions = df[['Primary Customer ID', 'Customer Region', 'Sales Team']] \
    .drop_duplicates(subset=['Primary Customer ID'])

    rfm = rfm.merge(customer_regions, on='Primary Customer ID', how='left')

    #  Apply log1p to reduce skew
    rfm_log = rfm.copy()
    rfm_log[['Recency', 'Frequency', 'Monetary']] = np.log1p(
        rfm_log[['Recency', 'Frequency', 'Monetary']]
    )

    #  Normalize the log-scaled data
    scaler = RobustScaler()
    rfm_scaled = scaler.fit_transform(rfm_log[['Recency', 'Frequency', 'Monetary']])

    #  KMeans clustering
    kmeans = KMeans(n_clusters=4, random_state=42)
    rfm_log['Cluster'] = kmeans.fit_predict(rfm_scaled)

    # Calculate cluster RFM averages
    cluster_profiles = rfm_log.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']] \
                              .mean() \
                              .sort_index()

    print(f"\n[{run_label}] Cluster RFM Averages (for manual review):\n")
    print(cluster_profiles)

    # --------------------------------------------------------------
    # Cluster-level segmentation: one unique segment per cluster
    # + confidence flag (does NOT change segments)
    # --------------------------------------------------------------
    profiles = cluster_profiles.copy()

    # Higher score = better customers (low recency, high frequency & monetary)
    profiles['Score'] = -profiles['Recency'] + profiles['Frequency'] + profiles['Monetary']

    # Rank clusters by score (best to worst)
    ranked_clusters = profiles['Score'].sort_values(ascending=False).index.tolist()

    # Desired label order from best → worst
    label_order = ["Champions", "Loyal", "Infrequent Buyers", "At Risk / Lapsed"]

    # Build mapping: cluster id → segment label (unchanged logic)
    cluster_to_segment = {}
    for i, cluster_id in enumerate(ranked_clusters):
        if i < len(label_order):
            cluster_to_segment[cluster_id] = label_order[i]
        else:
            cluster_to_segment[cluster_id] = "Other"

    # ----------------------------------------------------------
    # Confidence calculation (based on separation of scores)
    # ----------------------------------------------------------
    sorted_scores = profiles['Score'].sort_values(ascending=False)
    score_order = sorted_scores.index.tolist()

    cluster_to_conf = {}

    for i, cid in enumerate(score_order):
        if len(sorted_scores) == 1:
            # trivial case, only one cluster
            diff = float('inf')
        elif i == 0:
            # top cluster: compare to next best
            diff = sorted_scores.iloc[0] - sorted_scores.iloc[1]
        elif i == len(sorted_scores) - 1:
            # bottom cluster: compare to previous
            diff = sorted_scores.iloc[-2] - sorted_scores.iloc[-1]
        else:
            # middle clusters: nearest neighbor difference
            diff_up = sorted_scores.iloc[i-1] - sorted_scores.iloc[i]
            diff_down = sorted_scores.iloc[i] - sorted_scores.iloc[i+1]
            diff = min(diff_up, diff_down)

        # Thresholds – tweak if you like:
        # 1.5+  → High confidence
        # 0.75–1.5 → Medium
        # <0.75 → Low (flag)
        if diff >= 1.5:
            conf = "High"
        elif diff >= 0.75:
            conf = "Medium"
        else:
            conf = "Low"

        cluster_to_conf[cid] = conf

    # Attach labels & confidence to profiles for review
    profiles['Segment'] = profiles.index.map(cluster_to_segment)
    profiles['Confidence'] = profiles.index.map(cluster_to_conf)

    print(f"\n[{run_label}] Cluster Segments (by score ranking):\n")
    print(profiles[['Recency', 'Frequency', 'Monetary', 'Score', 'Segment', 'Confidence']])

    # Warn if any clusters have low confidence
    low_conf = profiles[profiles['Confidence'] == "Low"]
    if not low_conf.empty:
        print(f"\n[{run_label}] WARNING: Low-confidence separation for these clusters:")
        print(low_conf[['Score', 'Segment', 'Confidence']])

        # Add to global summary
        global LOW_CONF_SUMMARY
        for cid, row in low_conf.iterrows():
            LOW_CONF_SUMMARY.append({
                "Run": run_label,
                "Cluster": cid,
                "Score": row["Score"],
                "Segment": row["Segment"],
                "Confidence": row["Confidence"],
            })

    # Map cluster → segment + confidence back onto every customer row
    rfm_log['Segment'] = rfm_log['Cluster'].map(cluster_to_segment)
    rfm_log['Segment_Confidence'] = rfm_log['Cluster'].map(cluster_to_conf)


    # Reorder columns for readability
    ordered_cols = ['Primary Customer ID']
    if 'Primary Customer' in rfm_log.columns:
        ordered_cols.append('Primary Customer')
    if 'Customer Region' in rfm_log.columns:
        ordered_cols.append('Customer Region')
    if 'Sales Team' in rfm_log.columns:
        ordered_cols.append('Sales Team')
    ordered_cols += ['Recency', 'Frequency', 'Monetary', 'Cluster', 'Segment']
    rfm_log = rfm_log[ordered_cols]

    # Clean manufacturer names a bit
    df[MANU_COL] = df[MANU_COL].fillna("Unknown").replace("", "Unknown")

    # Total spend per customer x manufacturer
    manu_spend = (df.groupby(["Primary Customer ID", MANU_COL], as_index=False)[SALES_COL]
                    .sum()
                    .rename(columns={SALES_COL: "Manufacturer_Spend"}))

    # Keep the top 3 manufacturers per customer
    manu_top3 = (manu_spend
                 .sort_values(["Primary Customer ID", "Manufacturer_Spend"],
                              ascending=[True, False])
                 .groupby("Primary Customer ID")
                 .head(3)
                 .assign(Rank=lambda d: d.groupby("Primary Customer ID").cumcount() + 1))

    # Add share of total customer spend
    cust_total = (df.groupby("Primary Customer ID", as_index=False)[SALES_COL]
                    .sum()
                    .rename(columns={SALES_COL: "Total_Spend"}))
    manu_top3 = manu_top3.merge(cust_total, on="Primary Customer ID", how="left")
    manu_top3["Share"] = manu_top3["Manufacturer_Spend"] / manu_top3["Total_Spend"]

    # Pivot to wide columns: Top1_*, Top2_*, Top3_*
    top3_wide = manu_top3.pivot_table(
        index="Primary Customer ID",
        columns="Rank",
        values=[MANU_COL, "Manufacturer_Spend", "Share"],
        aggfunc="first"
    )

    # Flatten MultiIndex columns
    top3_wide.columns = [
        f"Top{rank}_Manufacturer" if key == MANU_COL
        else f"Top{rank}_Comm" if key == "Manufacturer_Spend"
        else f"Top{rank}_Share"
        for (key, rank) in top3_wide.columns
    ]
    top3_wide = top3_wide.reset_index()

    # Merge into your RFM output
    rfm_log = rfm_log.merge(top3_wide, on="Primary Customer ID", how="left")

    # Put the new columns at the end in a nice order
    final_top_cols = [
        "Top1_Manufacturer", "Top1_Comm", "Top1_Share",
        "Top2_Manufacturer", "Top2_Comm", "Top2_Share",
        "Top3_Manufacturer", "Top3_Comm", "Top3_Share"
    ]
    ordered_cols_final = [c for c in rfm_log.columns if c not in final_top_cols] + final_top_cols
    rfm_log = rfm_log.reindex(columns=ordered_cols_final)

    # Save the output CSV for this group
    filename = os.path.join(output_dir,
                            f'RFM_Segments_{run_label}_{date_range_label}_{timestamp}.csv')
    rfm_log.to_csv(filename, index=False)
    print(f"[{run_label}] Saved RFM segments to {filename}")

    if SAVE_PLOTS:
        sns.histplot(rfm_log['Recency'])
        sns.histplot(rfm_log['Frequency'])
        sns.histplot(rfm_log['Monetary'])
        plt.title(f'{run_label} - Recency/Frequency/Monetary (log-scaled)')
        plt.savefig(os.path.join(
            output_dir,
            f'RFM_histogram_{run_label}_{timestamp}.png'
        ))
        plt.clf()

        rfm_log.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().plot(kind='bar')
        plt.title(f'{run_label} - Log-Scaled RFM Averages per Cluster')
        plt.savefig(os.path.join(
            output_dir,
            f'RFM_cluster_averages_{run_label}_{timestamp}.png'
        ))
        plt.clf()

        print(f"[{run_label}] Plots saved.")


# ------------------------------------------------------------------------------
# Single run (Option A): df_base is assumed already filtered upstream (e.g., CRM)
# ------------------------------------------------------------------------------
RUN_LABEL = "CRM_Filtered"
print(f"\n=== Processing dataset: {RUN_LABEL} ===")
run_rfm(df_base, RUN_LABEL)
print("\nFiltered dataset processed.")

# --------------------------------------------------------------------------
# Global summary of LOW-confidence cluster separations
# --------------------------------------------------------------------------
if LOW_CONF_SUMMARY:
    summary_df = pd.DataFrame(LOW_CONF_SUMMARY)
    summary_df = summary_df.sort_values(["Run", "Score"], ascending=[True, False])

    print("\n================= LOW-CONFIDENCE SEPARATION SUMMARY =================")
    print(summary_df.to_string(index=False))
else:
    print("\nNo low-confidence separations found.")