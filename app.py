import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from groq import Groq


from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

st.set_page_config(
    page_title="AI Retail Analytics",
    page_icon="📊",
    layout="wide"
)
# =========================
# INITIALIZE GROQ CLIENT
# =========================

# client = Groq(
#     api_key=os.getenv("GROQ_API_KEY")
# )

# =========================
# PAGE TITLE
# =========================

st.title("AI Retail Analytics Dashboard")

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("data/cleaned/cleaned_superstore.csv")

# Convert dates
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date'] = pd.to_datetime(df['Ship Date'])

# =========================
# BUSINESS CONTEXT FOR AI
# =========================

business_context = f"""

Total Sales: {df['Sales'].sum()}

Total Profit: {df['Profit'].sum()}

Top Region:
{df.groupby('Region')['Sales'].sum().sort_values(ascending=False).head(1)}

Top Category:
{df.groupby('Category')['Sales'].sum().sort_values(ascending=False).head(1)}

Average Profit Margin:
{df['Profit Margin'].mean()}

"""

# =========================
# SIDEBAR FILTERS
# =========================

st.sidebar.title("AI Retail Analytics")

st.sidebar.header("Filter Dashboard")

selected_region = st.sidebar.multiselect(
    "Select Region",
    options=df['Region'].unique(),
    default=df['Region'].unique()
)

selected_category = st.sidebar.multiselect(
    "Select Category",
    options=df['Category'].unique(),
    default=df['Category'].unique()
)

filtered_df = df[
    (df['Region'].isin(selected_region)) &
    (df['Category'].isin(selected_category))
]

# =========================
# KPI SECTION
# =========================

total_sales = filtered_df['Sales'].sum()
total_profit = filtered_df['Profit'].sum()
total_orders = filtered_df.shape[0]

st.subheader("Business KPIs")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Sales", f"${total_sales:,.2f}")

with col2:
    st.metric("Total Profit", f"${total_profit:,.2f}")

with col3:
    st.metric("Total Orders", total_orders)

# =========================
# SALES BY CATEGORY
# =========================

st.subheader("Sales by Category")

category_sales = filtered_df.groupby('Category')['Sales'].sum()

fig, ax = plt.subplots(figsize=(8,5))

category_sales.plot(kind='bar', ax=ax)

plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Sales")

st.pyplot(fig)

# =========================
# SALES BY REGION
# =========================

st.subheader("Sales by Region")

region_sales = filtered_df.groupby('Region')['Sales'].sum()

fig2, ax2 = plt.subplots(figsize=(8,5))

region_sales.plot(kind='bar', ax=ax2)

plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales")

st.pyplot(fig2)

# =========================
# TOP 10 PRODUCTS
# =========================

st.subheader("Top 10 Products")

top_products = filtered_df.groupby('Product Name')['Sales'].sum().sort_values(ascending=False).head(10)

fig3, ax3 = plt.subplots(figsize=(12,6))

top_products.plot(kind='bar', ax=ax3)

plt.title("Top 10 Products by Sales")
plt.xlabel("Product")
plt.ylabel("Sales")

plt.xticks(rotation=75)

st.pyplot(fig3)

# =========================
# MONTHLY SALES TREND
# =========================

st.subheader("Monthly Sales Trend")

monthly_sales = filtered_df.groupby('Month Name')['Sales'].sum()

fig4, ax4 = plt.subplots(figsize=(12,6))

monthly_sales.plot(kind='line', marker='o', ax=ax4)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

st.pyplot(fig4)

# =========================
# PROFIT BY REGION
# =========================

st.subheader("Profit by Region")

region_profit = filtered_df.groupby('Region')['Profit'].sum()

fig5, ax5 = plt.subplots(figsize=(8,5))

region_profit.plot(kind='bar', ax=ax5)

plt.title("Profit by Region")
plt.xlabel("Region")
plt.ylabel("Profit")

st.pyplot(fig5)

# =========================
# TOP CUSTOMERS
# =========================

st.subheader("Top Customers")

top_customers = filtered_df.groupby('Customer Name')['Sales'].sum().sort_values(ascending=False).head(10)

st.dataframe(top_customers)

# =========================
# AI BUSINESS ASSISTANT
# =========================

st.subheader("AI Business Assistant")

user_question = st.text_input("Ask Business Question")

if st.button("Generate AI Insight"):

    if user_question.strip() != "":

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": f"""
                    You are an AI business analyst.

                    Use the following business data:

                    {business_context}
                    """
                },
                {
                    "role": "user",
                    "content": user_question
                }
            ],
            model="llama-3.1-8b-instant"
        )

        response = chat_completion.choices[0].message.content

        st.write(response)

    else:
        st.warning("Please enter a question.")



        st.markdown("""
### AI-Powered Retail Analytics Dashboard

This dashboard provides:
- Sales Analysis
- Profit Insights
- Customer Analytics
- Machine Learning Predictions
- AI Business Recommendations
""")
        col1, col2 = st.columns(2)

with col1:
    st.pyplot(fig)

with col2:
    st.pyplot(fig2)

    st.markdown("---")
st.caption("Built using Python, Streamlit, PostgreSQL, Machine Learning, and Groq LLM")