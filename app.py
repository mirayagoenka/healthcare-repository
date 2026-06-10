import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ── Global config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Cost Predictor",
    page_icon="🏥",
    layout="wide",
)

# Palette
ACCENT   = "#E05C5C"
BLUE     = "#4A90D9"
BG_CARD  = "#F7F9FC"

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    import os, pathlib
    # 1. Try local file (bundled alongside app.py)
    local = pathlib.Path(__file__).parent / "insurance.csv"
    if local.exists():
        return pd.read_csv(local)
    # 2. Fall back to GitHub
    url = (
        "https://raw.githubusercontent.com/stedy/"
        "Machine-Learning-with-R-datasets/master/insurance.csv"
    )
    return pd.read_csv(url)

@st.cache_data
def prepare_model_data(df):
    df_enc = df.copy()
    df_enc["smoker"]  = (df_enc["smoker"]  == "yes").astype(int)
    df_enc["sex"]     = (df_enc["sex"]     == "male").astype(int)
    region_dummies    = pd.get_dummies(df_enc["region"], prefix="region", drop_first=True)
    df_enc = pd.concat([df_enc.drop("region", axis=1), region_dummies], axis=1)
    return df_enc

@st.cache_resource
def train_model(df_enc):
    feature_cols = [c for c in df_enc.columns if c != "charges"]
    X = df_enc[feature_cols]
    y = df_enc["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "r2":  r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "feature_cols": feature_cols,
    }
    return model, metrics, X_test, y_test, y_pred

# ── Sidebar navigation ─────────────────────────────────────────────────────────
st.sidebar.image(
    "https://img.icons8.com/emoji/96/hospital-emoji.png", width=60
)
st.sidebar.title("Healthcare Cost Predictor")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📋 Business Case & Data", "📊 Data Visualization", "🤖 Prediction"],
)

df = load_data()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Business Case & Data
# ══════════════════════════════════════════════════════════════════════════════
if page == "📋 Business Case & Data":

    st.title("🏥 Predicting Healthcare Insurance Costs")
    st.markdown("### Can we estimate what a patient will be charged — before they visit?")

    st.markdown("---")

    # ── The Problem ────────────────────────────────────────────────────────────
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("🔍 The Business Problem")
        st.markdown(
            """
            Healthcare costs in the United States are notoriously unpredictable.
            For **insurance companies**, underpricing a policy means financial loss;
            overpricing drives customers away. For **patients**, surprise medical bills
            are one of the leading causes of personal bankruptcy.

            **Our goal:** build a transparent, data-driven model that predicts
            an individual's annual insurance charges based on key personal factors —
            giving insurers a fairer pricing tool and giving patients advance visibility
            into their likely costs.
            """
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        for label, val in [
            ("🇺🇸 Americans underinsured", "≈ 40 million"),
            ("💸 Avg annual premium (family)", "$22,000+"),
            ("📈 Cost increase since 2000", "+300%"),
        ]:
            st.metric(label, val)

    st.markdown("---")

    # ── Why Linear Regression? ─────────────────────────────────────────────────
    st.subheader("🧠 Why Linear Regression?")
    st.markdown(
        """
        Insurance pricing is fundamentally a **continuous estimation** problem.
        Linear regression is ideal here because:

        - It is **interpretable** — actuaries and regulators can audit every coefficient.
        - Prior research confirms a largely **linear relationship** between
          age, BMI, smoking status and medical costs.
        - It produces a direct dollar-value output with quantifiable uncertainty.
        - It serves as the **industry baseline** model before more complex approaches.
        """
    )

    st.markdown("---")

    # ── Dataset ────────────────────────────────────────────────────────────────
    st.subheader("📂 The Dataset")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows (patients)", f"{len(df):,}")
    col2.metric("Features", str(df.shape[1] - 1))
    col3.metric("Source", "Kaggle / Brett Lantz")

    st.markdown("#### Column Dictionary")
    col_info = pd.DataFrame({
        "Column":      ["age", "sex", "bmi", "children", "smoker", "region", "charges"],
        "Type":        ["Numeric", "Categorical", "Numeric", "Numeric", "Categorical", "Categorical", "Numeric"],
        "Description": [
            "Age of the primary policyholder (18–64)",
            "Biological sex of the policyholder",
            "Body Mass Index — proxy for body fat (kg/m²)",
            "Number of dependents covered by the plan",
            "Whether the policyholder is a smoker",
            "US residential region (NE, NW, SE, SW)",
            "🎯 TARGET — Annual medical charges billed ($)",
        ],
    })
    st.dataframe(col_info, use_container_width=True, hide_index=True)

    st.markdown("#### Raw Data Sample")
    st.dataframe(df.sample(10, random_state=1).reset_index(drop=True), use_container_width=True)

    st.markdown("#### Descriptive Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)

    st.markdown("---")
    st.caption(
        "Dataset: *Medical Cost Personal Dataset* · "
        "Brett Lantz, Machine Learning with R (2013) · "
        "Public domain via Kaggle."
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Data Visualization
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Visualization":

    st.title("📊 Data Visualization")
    st.markdown("Exploring what drives insurance costs — and by how much.")
    st.markdown("---")

    sns.set_theme(style="whitegrid", palette="muted")

    # ── Row 1: Distribution + Smoking ─────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribution of Charges")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["charges"], bins=40, kde=True, color=BLUE, ax=ax)
        ax.set_xlabel("Annual Charges ($)")
        ax.set_ylabel("Count")
        ax.axvline(df["charges"].mean(), color=ACCENT, linestyle="--",
                   label=f"Mean: ${df['charges'].mean():,.0f}")
        ax.legend()
        st.pyplot(fig)
        plt.close()
        st.markdown(
            "**Insight:** Charges are right-skewed — most patients cluster under "
            "\\$15k, but a long tail of high-cost cases pulls the mean to "
            f"**\\${df['charges'].mean():,.0f}**. This signals the importance of "
            "identifying high-risk individuals early."
        )

    with col2:
        st.subheader("Smokers vs Non-Smokers")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x="smoker", y="charges", data=df,
                    palette={"yes": ACCENT, "no": BLUE}, ax=ax)
        ax.set_xlabel("Smoker")
        ax.set_ylabel("Annual Charges ($)")
        medians = df.groupby("smoker")["charges"].median()
        st.pyplot(fig)
        plt.close()
        ratio = medians["yes"] / medians["no"]
        st.markdown(
            f"**Insight:** Smokers pay a median of **\\${medians['yes']:,.0f}** vs "
            f"**\\${medians['no']:,.0f}** for non-smokers — **{ratio:.1f}× more**. "
            "Smoking is by far the single strongest cost driver in the dataset."
        )

    st.markdown("---")

    # ── Row 2: Age scatter + BMI scatter ──────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Age vs Charges (by Smoking Status)")
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = {"yes": ACCENT, "no": BLUE}
        for smoke_val, grp in df.groupby("smoker"):
            ax.scatter(grp["age"], grp["charges"],
                       c=colors[smoke_val], label=smoke_val,
                       alpha=0.5, s=20)
        ax.set_xlabel("Age")
        ax.set_ylabel("Annual Charges ($)")
        ax.legend(title="Smoker")
        st.pyplot(fig)
        plt.close()
        st.markdown(
            "**Insight:** Two distinct bands emerge — smokers (red) sit at a "
            "consistently higher charge level regardless of age, while charges "
            "for non-smokers increase more gradually with age."
        )

    with col2:
        st.subheader("BMI vs Charges (by Smoking Status)")
        fig, ax = plt.subplots(figsize=(6, 4))
        for smoke_val, grp in df.groupby("smoker"):
            ax.scatter(grp["bmi"], grp["charges"],
                       c=colors[smoke_val], label=smoke_val,
                       alpha=0.5, s=20)
        ax.set_xlabel("BMI")
        ax.set_ylabel("Annual Charges ($)")
        ax.legend(title="Smoker")
        st.pyplot(fig)
        plt.close()
        st.markdown(
            "**Insight:** For smokers, there's a sharp jump in charges above BMI 30 "
            "(obesity threshold), suggesting a dangerous interaction effect between "
            "smoking and obesity that drives extreme medical costs."
        )

    st.markdown("---")

    # ── Row 3: Correlation heatmap + Region boxplot ────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Correlation Heatmap")
        df_num = df.copy()
        df_num["smoker"]  = (df_num["smoker"]  == "yes").astype(int)
        df_num["sex"]     = (df_num["sex"]     == "male").astype(int)
        corr = df_num[["age", "sex", "bmi", "children", "smoker", "charges"]].corr()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=-1, vmax=1, ax=ax, square=True)
        st.pyplot(fig)
        plt.close()
        st.markdown(
            "**Insight:** `smoker` has the highest correlation with charges (0.79), "
            "followed by `age` (0.30) and `bmi` (0.20). Sex and number of children "
            "have minimal linear impact."
        )

    with col2:
        st.subheader("Charges by Region")
        fig, ax = plt.subplots(figsize=(6, 4))
        order = df.groupby("region")["charges"].median().sort_values(ascending=False).index
        sns.boxplot(x="region", y="charges", data=df,
                    order=order, palette="Set2", ax=ax)
        ax.set_xlabel("Region")
        ax.set_ylabel("Annual Charges ($)")
        st.pyplot(fig)
        plt.close()
        region_means = df.groupby("region")["charges"].mean().sort_values(ascending=False)
        top_region = region_means.index[0]
        st.markdown(
            f"**Insight:** The **{top_region}** region has the highest average charges "
            f"(\\${region_means.iloc[0]:,.0f}). Regional differences are moderate "
            "compared to the smoking effect, but still matter for pricing."
        )

    st.markdown("---")

    # ── Row 4: Children barplot ───────────────────────────────────────────────
    st.subheader("Average Charges by Number of Children")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    child_avg = df.groupby("children")["charges"].mean().reset_index()
    sns.barplot(x="children", y="charges", data=child_avg, color=BLUE, ax=ax)
    ax.set_xlabel("Number of Children / Dependents")
    ax.set_ylabel("Average Annual Charges ($)")
    for i, row in child_avg.iterrows():
        ax.text(i, row["charges"] + 150, f"${row['charges']:,.0f}", ha="center", fontsize=9)
    st.pyplot(fig)
    plt.close()
    st.markdown(
        "**Insight:** Having 1–3 children slightly raises average charges, but the "
        "effect plateaus and even reverses at 4–5 children — likely because larger "
        "families tend to be younger, healthier policyholders who spread the cost."
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Prediction
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Prediction":

    st.title("🤖 Insurance Cost Predictor")
    st.markdown(
        "Enter a patient's profile below and our linear regression model "
        "will estimate their annual insurance charges."
    )
    st.markdown("---")

    df_enc = prepare_model_data(df)
    model, metrics, X_test, y_test, y_pred = train_model(df_enc)

    # ── Model metrics banner ───────────────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{metrics['r2']:.3f}",
              help="Fraction of variance explained. 1.0 = perfect.")
    m2.metric("Mean Abs. Error", f"${metrics['mae']:,.0f}",
              help="Average prediction error in dollars.")
    m3.metric("Training samples", f"{int(len(df_enc) * 0.8):,}")

    st.markdown("---")

    # ── Input form ────────────────────────────────────────────────────────────
    st.subheader("🧑 Patient Profile")
    col1, col2, col3 = st.columns(3)

    with col1:
        age      = st.slider("Age", 18, 64, 35)
        bmi      = st.slider("BMI", 15.0, 55.0, 28.0, step=0.5)
    with col2:
        children = st.selectbox("Number of Children", [0, 1, 2, 3, 4, 5], index=0)
        sex      = st.radio("Sex", ["Female", "Male"])
    with col3:
        smoker   = st.radio("Smoker", ["No", "Yes"])
        region   = st.selectbox(
            "Region", ["northeast", "northwest", "southeast", "southwest"]
        )

    # ── Build feature vector ───────────────────────────────────────────────────
    sex_val    = 1 if sex    == "Male" else 0
    smoker_val = 1 if smoker == "Yes"  else 0
    region_nw  = 1 if region == "northwest"  else 0
    region_se  = 1 if region == "southeast"  else 0
    region_sw  = 1 if region == "southwest"  else 0

    # Feature order must match training: age, sex, bmi, children, smoker,
    # region_northwest, region_southeast, region_southwest
    input_df = pd.DataFrame([[age, sex_val, bmi, children, smoker_val,
                               region_nw, region_se, region_sw]],
                             columns=metrics["feature_cols"])

    prediction = model.predict(input_df)[0]
    prediction = max(prediction, 0)   # charges can't be negative

    st.markdown("---")

    # ── Prediction result ──────────────────────────────────────────────────────
    st.subheader("💰 Predicted Annual Insurance Charges")

    pred_col, gauge_col = st.columns([1, 2])
    with pred_col:
        st.markdown(
            f"""
            <div style='background:{BG_CARD}; border-left: 6px solid {ACCENT};
                        padding:24px; border-radius:8px; text-align:center;'>
                <p style='font-size:16px; color:#555; margin:0;'>Estimated Cost</p>
                <p style='font-size:48px; font-weight:700; color:{ACCENT}; margin:4px 0;'>
                    ${prediction:,.0f}
                </p>
                <p style='font-size:13px; color:#888;'>per year</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        monthly = prediction / 12
        st.info(f"≈ **${monthly:,.0f} / month**")

    with gauge_col:
        # Contextualise against dataset
        low  = df["charges"].quantile(0.25)
        med  = df["charges"].median()
        high = df["charges"].quantile(0.75)

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(["25th pct", "Median", "75th pct", "Your Patient"],
                [low, med, high, prediction],
                color=[BLUE, BLUE, BLUE, ACCENT])
        ax.set_xlabel("Annual Charges ($)")
        for i, v in enumerate([low, med, high, prediction]):
            ax.text(v + 200, i, f"${v:,.0f}", va="center", fontsize=9)
        ax.set_title("Prediction vs Dataset Benchmarks")
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # ── Feature importance (coefficients) ─────────────────────────────────────
    st.subheader("🔬 What Drives the Prediction?")
    st.markdown("Standardised coefficients show each feature's relative impact on charges.")

    coef_df = pd.DataFrame({
        "Feature":     metrics["feature_cols"],
        "Coefficient": model.coef_,
    }).sort_values("Coefficient", key=abs, ascending=True)

    # Friendly labels
    label_map = {
        "age":              "Age",
        "sex":              "Sex (Male=1)",
        "bmi":              "BMI",
        "children":         "# Children",
        "smoker":           "Smoker",
        "region_northwest": "Region: Northwest",
        "region_southeast": "Region: Southeast",
        "region_southwest": "Region: Southwest",
    }
    coef_df["Feature"] = coef_df["Feature"].map(label_map).fillna(coef_df["Feature"])

    fig, ax = plt.subplots(figsize=(8, 4))
    colors_bar = [ACCENT if c > 0 else BLUE for c in coef_df["Coefficient"]]
    ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors_bar)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient ($ change per unit increase)")
    ax.set_title("Linear Regression Coefficients")
    st.pyplot(fig)
    plt.close()

    st.markdown(
        f"""
        **Reading the chart:**
        - **Smoker** has the largest positive coefficient — being a smoker adds
          roughly **\\${model.coef_[4]:,.0f}** to the predicted annual charges.
        - **Age** contributes **\\${model.coef_[0]:,.0f}** per additional year.
        - **BMI** adds **\\${model.coef_[2]:,.0f}** per BMI point.
        - Regional and sex effects are comparatively small.
        """
    )

    st.markdown("---")

    # ── Actual vs Predicted scatter ────────────────────────────────────────────
    st.subheader("🎯 Model Accuracy — Actual vs Predicted")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_test, y_pred, alpha=0.4, color=BLUE, s=20, label="Test patients")
    lims = [0, max(y_test.max(), y_pred.max()) * 1.05]
    ax.plot(lims, lims, color=ACCENT, linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual Charges ($)")
    ax.set_ylabel("Predicted Charges ($)")
    ax.set_title(f"Actual vs Predicted  |  R² = {metrics['r2']:.3f}  |  MAE = ${metrics['mae']:,.0f}")
    ax.legend()
    st.pyplot(fig)
    plt.close()

    st.markdown(
        "The model captures the broad trend well (R² ≈ 0.78), but under-predicts "
        "some extreme high-cost cases — expected for a linear model without "
        "interaction terms. For a production system, adding a smoker×BMI interaction "
        "term significantly improves accuracy for those outliers."
    )

    st.markdown("---")
    st.caption("Model: Ordinary Least Squares · Scikit-Learn 1.x · Train/Test split 80/20 · Random state 42")
