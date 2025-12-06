import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats
from sklearn.preprocessing import MinMaxScaler

sns.set(style="whitegrid")

# -----------------------------
# Helpers to load & prepare data
# -----------------------------
@st.cache_data
def loadData(filePath: str) -> pd.DataFrame:
    df = pd.read_csv(filePath)
    return df

def cleanData(df: pd.DataFrame) -> pd.DataFrame:
    dfClean = df.copy()

    # Strip whitespace from object columns
    objCols = dfClean.select_dtypes(include="object").columns
    for col in objCols:
        dfClean[col] = dfClean[col].str.strip()

    # Convert Date to datetime
    dfClean["Date"] = pd.to_datetime(dfClean["Date"])

    return dfClean

def normalizeNumeric(dfClean: pd.DataFrame) -> pd.DataFrame:
    numCols = ["Unit", "Sales"]
    scaler = MinMaxScaler()
    dfNormValues = scaler.fit_transform(dfClean[numCols])

    dfNorm = dfClean.copy()
    dfNorm[numCols] = dfNormValues
    return dfNorm

def buildTimeSummaries(dfClean: pd.DataFrame):
    # Daily
    dailySales = dfClean.groupby("Date")["Sales"].sum().reset_index()

    # Weekly
    weeklySales = dfClean.resample("W", on="Date")["Sales"].sum().reset_index()
    weeklySales["Week"] = range(1, len(weeklySales) + 1)

    # Monthly
    monthlySales = dfClean.resample("M", on="Date")["Sales"].sum().reset_index()
    monthlySales["Month"] = monthlySales["Date"].dt.strftime("%b %Y")

    # Quarterly
    quarterlySales = dfClean.resample("Q", on="Date")["Sales"].sum().reset_index()
    quarterlySales["Quarter"] = quarterlySales["Date"].dt.to_period("Q").astype(str)

    return dailySales, weeklySales, monthlySales, quarterlySales

# -----------------------------
# Plot helpers
# -----------------------------
def plotStateGroupBar(dfClean: pd.DataFrame):
    stateGroupSales = dfClean.groupby(["State", "Group"])["Sales"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=stateGroupSales, x="State", y="Sales", hue="Group", ax=ax)
    ax.set_title("State-wise Sales by Demographic Group")
    ax.set_xlabel("State")
    ax.set_ylabel("Total Sales")
    plt.tight_layout()
    return fig

def plotGroupTotals(dfClean: pd.DataFrame):
    groupTotalSales = dfClean.groupby("Group")["Sales"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=groupTotalSales, x="Group", y="Sales", ax=ax)
    ax.set_title("Total Sales by Customer Group (All States)")
    ax.set_xlabel("Group")
    ax.set_ylabel("Total Sales")
    plt.tight_layout()
    return fig

def plotTimeSeries(dailySales, weeklySales, monthlySales, quarterlySales, granularity="Daily"):
    fig, ax = plt.subplots(figsize=(8, 4))

    if granularity == "Daily":
        sns.lineplot(data=dailySales, x="Date", y="Sales", marker="o", ax=ax)
        ax.set_title("Daily Sales")
        ax.set_xlabel("Date")
    elif granularity == "Weekly":
        sns.barplot(data=weeklySales, x="Week", y="Sales", ax=ax)
        ax.set_title("Weekly Sales")
        ax.set_xlabel("Week Number")
    elif granularity == "Monthly":
        sns.barplot(data=monthlySales, x="Month", y="Sales", ax=ax)
        ax.set_title("Monthly Sales")
        ax.set_xlabel("Month")
    else:  # Quarterly
        sns.barplot(data=quarterlySales, x="Quarter", y="Sales", ax=ax)
        ax.set_title("Quarterly Sales")
        ax.set_xlabel("Quarter")

    ax.set_ylabel("Sales")
    plt.tight_layout()
    return fig

def plotDistribution(dfClean: pd.DataFrame, col: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram + KDE
    sns.histplot(dfClean[col], kde=True, bins=15, ax=axes[0])
    meanVal = dfClean[col].mean()
    medianVal = dfClean[col].median()
    axes[0].axvline(meanVal, color="red", linestyle="--", label=f"Mean: {meanVal:.2f}")
    axes[0].axvline(medianVal, color="green", linestyle="--", label=f"Median: {medianVal:.2f}")
    axes[0].set_title(f"Histogram of {col}")
    axes[0].set_xlabel(col)
    axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=8)

    # Boxplot
    sns.boxplot(x=dfClean[col], ax=axes[1])
    axes[1].set_title(f"Boxplot of {col}")
    axes[1].set_xlabel(col)

    plt.tight_layout()
    return fig

# -----------------------------
# Streamlit UI
# -----------------------------
def main():
    st.set_page_config(page_title="AAL Q4 Sales Analysis", layout="wide")

    st.title("AAL Q4 Sales Analysis – Interactive Dashboard")

    # ----- Sidebar: file + filters -----
    st.sidebar.header("Data & Filters")

    useDefault = st.sidebar.checkbox(
        "Use default AAL Q4 CSV file",
        value=True
    )

    if useDefault:
        filePath = "AusApparalSales4thQrt2020.csv"
        dfRaw = loadData(filePath)
    else:
        uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            dfRaw = pd.read_csv(uploaded)
        else:
            st.warning("Please upload a CSV file or use the default dataset.")
            st.stop()

    dfClean = cleanData(dfRaw)
    dfNorm = normalizeNumeric(dfClean)
    dailySales, weeklySales, monthlySales, quarterlySales = buildTimeSummaries(dfClean)

    # Filters
    allStates = sorted(dfClean["State"].unique())
    stateFilter = st.sidebar.multiselect("Filter by State", allStates, default=allStates)

    allGroups = sorted(dfClean["Group"].unique())
    groupFilter = st.sidebar.multiselect("Filter by Group", allGroups, default=allGroups)

    timeChoice = st.sidebar.selectbox(
        "Time view for chart",
        ["Daily", "Weekly", "Monthly", "Quarterly"]
    )

    # Apply filters
    dfFiltered = dfClean[
        (dfClean["State"].isin(stateFilter)) &
        (dfClean["Group"].isin(groupFilter))
    ]

    dailyFiltered, weeklyFiltered, monthlyFiltered, quarterlyFiltered = buildTimeSummaries(dfFiltered)

    # ----- Tabs -----
    tabOverview, tabWrangling, tabAnalysis, tabDistributions, tabDashboard, tabReport = st.tabs(
        ["Overview", "Data Wrangling", "Data Analysis", "Distributions", "Dashboard", "Report / Insights"]
    )

    # ----------------- Overview -----------------
    with tabOverview:
        st.subheader("Project Overview")
        st.markdown(
            "This app explores AAL’s Q4 2020 apparel sales across Australia by state, "
            "customer group (Kids, Women, Men, Seniors), and time (daily to quarterly)."
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Sales", f"{dfFiltered['Sales'].sum():,.0f}")
        with col2:
            st.metric("Total Units", f"{dfFiltered['Unit'].sum():,.0f}")
        with col3:
            st.metric("States", dfFiltered['State'].nunique())
        with col4:
            st.metric("Days in Q4", dfFiltered['Date'].nunique())

        st.markdown("Preview of the filtered data:")
        st.dataframe(dfFiltered.head())

    # ----------------- Data Wrangling -----------------
    with tabWrangling:
        st.subheader("Data Wrangling & Quality Checks")

        st.markdown(
            "I first check data types, look for missing values, and make small fixes "
            "like trimming spaces and converting the Date column."
        )

        st.markdown("**Missing values per column:**")
        st.write(dfClean.isna().sum())

        st.markdown("**Sample of cleaned data (after trimming spaces and fixing dates):**")
        st.dataframe(dfClean.head())

        st.markdown(
            "No missing values or non-positive Units/Sales were found, so I did not "
            "have to drop or impute any rows. If there were nulls, I would either "
            "drop a few bad rows or fill them using mean/median depending on the situation."
        )

    # ----------------- Data Analysis -----------------
    with tabAnalysis:
        st.subheader("Descriptive Statistics & Group Comparisons")

        numCols = ["Unit", "Sales"]
        descriptiveStats = pd.DataFrame({
            "Mean": dfClean[numCols].mean(),
            "Median": dfClean[numCols].median(),
            "Std Dev": dfClean[numCols].std()
        })
        modeValues = pd.Series(
            [stats.mode(dfClean[col], keepdims=True)[0][0] for col in numCols],
            index=numCols,
            name="Mode"
        )
        descriptiveStats["Mode"] = modeValues

        st.markdown("**Summary statistics for Unit and Sales:**")
        st.dataframe(descriptiveStats)

        groupSales = dfClean.groupby("Group")["Sales"].sum().reset_index()
        groupSalesSorted = groupSales.sort_values(by="Sales", ascending=False)

        st.markdown("**Sales by customer group (sorted):**")
        st.dataframe(groupSalesSorted)

        highestGroup = groupSalesSorted.iloc[0]
        lowestGroup = groupSalesSorted.iloc[-1]

        st.markdown(
            f"- Highest sales group: **{highestGroup['Group']}** with `{highestGroup['Sales']:,}` in sales\n"
            f"- Lowest sales group: **{lowestGroup['Group']}** with `{lowestGroup['Sales']:,}` in sales"
        )

        st.markdown("**Weekly, monthly, and quarterly sales reports (filtered):**")
        st.write("Weekly sales")
        st.dataframe(weeklyFiltered)

        st.write("Monthly sales")
        st.dataframe(monthlyFiltered)

        st.write("Quarterly sales")
        st.dataframe(quarterlyFiltered)

    # ----------------- Distributions -----------------
    with tabDistributions:
        st.subheader("Distributions of Unit and Sales")

        st.markdown("These plots show how Unit and Sales values are spread out, including skewness and outliers.")

        st.markdown("**Unit Distribution**")
        figUnit = plotDistribution(dfClean, "Unit")
        st.pyplot(figUnit)

        st.markdown("**Sales Distribution**")
        figSales = plotDistribution(dfClean, "Sales")
        st.pyplot(figSales)

    # ----------------- Dashboard -----------------
    with tabDashboard:
        st.subheader("Sales Dashboard")

        colA, colB = st.columns(2)

        with colA:
            st.markdown("**State-wise Sales by Demographic Group**")
            figStateGroup = plotStateGroupBar(dfFiltered)
            st.pyplot(figStateGroup)

        with colB:
            st.markdown("**Total Sales by Customer Group**")
            figGroupTotals = plotGroupTotals(dfFiltered)
            st.pyplot(figGroupTotals)

        st.markdown("**Time-based view (based on your selection in the sidebar):**")
        figTime = plotTimeSeries(
            dailyFiltered, weeklyFiltered, monthlyFiltered, quarterlyFiltered,
            granularity=timeChoice
        )
        st.pyplot(figTime)

        st.markdown(
            "I use Seaborn for the charts because it works nicely with Pandas "
            "and makes statistical plots easy to read with very little code."
        )

    # ----------------- Report / Insights -----------------
    with tabReport:
        st.subheader("Report & Insights")

        st.markdown("#### Key Takeaways")
        st.markdown(
            "- **Men** appear as the strongest sales group overall, while one of the other groups "
            "(often Seniors) contributes the least and might need more focused programs.\n"
            "- Some states clearly generate higher sales than others, so expansion efforts can first target these "
            "proven markets while weaker states are treated as test beds for new campaigns.\n"
            "- Sales are steady early in the quarter, dip around mid-quarter, and then pick up strongly in December, "
            "which suggests that marketing and inventory should ramp up ahead of the holiday period."
        )

        st.markdown("#### How to Use This App")
        st.markdown(
            "Use the filters on the left to focus on specific states or customer groups, and switch the time view "
            "between daily, weekly, monthly, and quarterly. This makes it easier for the Sales & Marketing team to "
            "spot patterns and plan state-wise promotions or group-specific offers."
        )

        st.markdown("#### Personal Learning Reflection")
        st.markdown(
            "Building this small app helped me connect EDA, data wrangling, groupby logic, and visualization into one "
            "flow that someone else can actually interact with. I am still learning, but putting the analysis into a "
            "GUI made the whole project feel more real and also forced me to keep the code and explanations simple."
        )

if __name__ == "__main__":
    main()
