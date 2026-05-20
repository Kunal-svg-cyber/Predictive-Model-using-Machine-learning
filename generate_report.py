from fpdf import FPDF
import os

class PDF(FPDF):
    def header(self):
        self.set_font("helvetica", "B", 12)
        self.cell(0, 10, "E-Commerce Customer Behavior ML Project", border=False, ln=True, align="C")
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def chapter_title(self, title):
        self.set_font("helvetica", "B", 16)
        self.set_text_color(0, 51, 102)
        self.cell(0, 10, title, ln=True, align="L")
        self.set_text_color(0, 0, 0)
        self.ln(5)

    def chapter_body(self, text):
        self.set_font("helvetica", "", 11)
        self.multi_cell(0, 6, text)
        self.ln(5)

def generate_report():
    pdf = PDF()
    pdf.alias_nb_pages()
    pdf.add_page()

    # Title Page
    pdf.set_font("helvetica", "B", 24)
    pdf.ln(40)
    pdf.cell(0, 15, "Final Project Report", ln=True, align="C")
    pdf.set_font("helvetica", "I", 14)
    pdf.cell(0, 10, "Predictive Modeling for Customer Engagement", ln=True, align="C")
    pdf.ln(20)
    pdf.set_font("helvetica", "", 12)
    pdf.cell(0, 8, "Phase: Capstone Submission", ln=True, align="C")
    pdf.ln(50)
    pdf.add_page()

    # Problem Statement
    pdf.chapter_title("1. Problem Statement")
    prob_text = (
        "The goal of this project was to design and implement a machine learning solution capable of "
        "analyzing user data (such as browsing history, purchase records, and click behavior) to predict "
        "customer preferences, classify churn risk, and suggest personalized recommendations. By doing so, "
        "the e-commerce platform can provide actionable insights for enhancing user engagement and maximizing "
        "customer lifetime value."
    )
    pdf.chapter_body(prob_text)

    # Dataset Description
    pdf.chapter_title("2. Dataset Description")
    ds_text = (
        "We generated and processed a comprehensive synthetic dataset to simulate real-world e-commerce interactions. "
        "The dataset was meticulously cleaned (handling missing values, deduplication, and IQR outlier capping). "
        "It consists of three core tables merged into a master matrix:\n"
        "- Users: Demographics (Age, Gender).\n"
        "- Sessions: Behavioral logs (Pages Visited, Session Duration, Clicks, Cart Additions).\n"
        "- Orders: Transactional history (Order Amount, Product Categories).\n\n"
        "Advanced feature engineering produced critical variables such as RFM (Recency, Frequency, Monetary) "
        "scores and Category Affinity values."
    )
    pdf.chapter_body(ds_text)

    # EDA Findings Summary
    pdf.chapter_title("3. EDA Findings Summary")
    eda_text = (
        "Exploratory Data Analysis revealed several critical patterns:\n"
        "- Conversion Rate: The platform observes a ~20% natural conversion rate per session.\n"
        "- Device Trends: Desktop users generally spend 50% more time per session compared to mobile users.\n"
        "- Engagement Correlation: There is a strong positive correlation between 'Pages Visited' and 'Made Purchase', "
        "validating that engaged browsing directly translates to revenue.\n"
        "- Revenue Drivers: Specific categories (e.g., Electronics) significantly outpace others in average order value."
    )
    pdf.chapter_body(eda_text)
    
    if os.path.exists('reports/8_session_engagement.png'):
        pdf.image('reports/8_session_engagement.png', w=140)
        pdf.ln(5)

    pdf.add_page()

    # Model Performance Comparison Table
    pdf.chapter_title("4. Predictive Modeling Performance")
    pdf.chapter_body(
        "For Churn Prediction (defined as >90 days inactive), we performed GridSearchCV across three algorithms. "
        "To prevent target leakage, explicit Recency indicators were omitted."
    )
    
    # Table Header
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(50, 8, "Model", border=1)
    pdf.cell(40, 8, "Accuracy", border=1)
    pdf.cell(40, 8, "F1-Score", border=1)
    pdf.cell(40, 8, "AUC-ROC", border=1, ln=True)
    
    # Table Body
    pdf.set_font("helvetica", "", 11)
    pdf.cell(50, 8, "Logistic Regression", border=1)
    pdf.cell(40, 8, "73.3%", border=1)
    pdf.cell(40, 8, "0.32", border=1)
    pdf.cell(40, 8, "0.73", border=1, ln=True)
    
    pdf.cell(50, 8, "XGBoost", border=1)
    pdf.cell(40, 8, "73.3%", border=1)
    pdf.cell(40, 8, "0.42", border=1)
    pdf.cell(40, 8, "0.72", border=1, ln=True)
    
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(50, 8, "Random Forest (Best)", border=1)
    pdf.cell(40, 8, "78.0%", border=1)
    pdf.cell(40, 8, "0.50", border=1)
    pdf.cell(40, 8, "0.79", border=1, ln=True)
    
    pdf.ln(10)
    if os.path.exists('reports/churn/2_roc_curve.png'):
        pdf.image('reports/churn/2_roc_curve.png', w=120)

    pdf.add_page()

    # Key Business Insights
    pdf.chapter_title("5. Key Business Insights (SHAP)")
    insights_text = (
        "Using SHAP (SHapley Additive exPlanations) to interpret our winning Random Forest model, we identified "
        "the definitive drivers behind customer churn:\n\n"
        "1. Purchase Frequency: The historical volume of purchases is the strongest anchor. Users with 0 or 1 historical "
        "purchases have a massive probability of churning.\n"
        "2. Age Demographics: Certain older segments show a statistically higher risk of going dormant, requiring targeted outreach.\n"
        "3. Session Duration & Page Visits: Short session durations combined with low page visits heavily flag a user "
        "as at-risk for churn, indicating a lack of current interest.\n"
        "4. Cart Abandonment: High abandonment rates without subsequent purchases signal friction in the checkout process."
    )
    pdf.chapter_body(insights_text)
    
    if os.path.exists('reports/shap/1_shap_summary.png'):
        pdf.image('reports/shap/1_shap_summary.png', w=140)

    pdf.add_page()

    # Recommendations
    pdf.chapter_title("6. Recommendations & Action Plan")
    recs_text = (
        "Based on our predictive models and segmentation, we recommend the following strategic actions:\n\n"
        "- Deploy Hybrid Recommendations: Roll out the TruncatedSVD Collaborative Filter for returning users to "
        "increase Average Order Value, while relying on the Category Affinity Fallback for new users to solve the "
        "Cold Start problem.\n"
        "- Targeted Retention Campaigns: Utilize the Churn Prediction Engine to automatically identify 'At-Risk' users "
        "(predicted probability > 50%) and trigger automated discount emails before they surpass the 90-day inactivity threshold.\n"
        "- Optimize Desktop Experience: Since desktop users spend 50% more time on the platform, ensure the high-ticket "
        "items (like Electronics) are heavily promoted on desktop layouts.\n"
        "- Reward 'Champions': According to the K-Means segmentation, the 'Champions' cluster drives the majority of "
        "Monetary value. Enroll them in a VIP loyalty tier to prevent competitor defection."
    )
    pdf.chapter_body(recs_text)

    # Save
    pdf.output("final_report.pdf")

if __name__ == "__main__":
    print("Generating Final PDF Report...")
    generate_report()
    print("Report saved successfully as 'final_report.pdf'")
