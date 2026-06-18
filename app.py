import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
import plotly.graph_objects as go
from streamlit_lottie import st_lottie
from fpdf import FPDF
import requests
from datetime import datetime
import psycopg2
import numpy as np
import io

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Enterprise Churn DSS",
    page_icon="📊",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
.main {
    background-color: #0b0e14;
}
[data-testid="stMetric"] {
    background-color: #A8CCEA;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #30363d;
    box-shadow: 0 4px 6px rgba(0,0,0,0.3);
}
[data-testid="stMetricValue"] {
    color: #101417;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# POSTGRESQL CONNECTION (Render Cloud Database)
# =========================================================
@st.cache_resource
def init_db_connection():
    try:
        # استخدام الرابط السحابي التابع لـ Render مباشرة
        db_url = "postgresql://db_user:TcVjGOGP5WHbF4BaTS2Ax9GU4avC8dcC@dpg-d8pn6qp194ac739g6be0-a.ohio-postgres.render.com/customer_churn_db_3glr"
        
        conn = psycopg2.connect(db_url)
        return conn
    except Exception as e:
        st.error(f"Database Connection Error: {e}")
        return None

conn = init_db_connection()

if conn is not None:
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS customer_predictions (
        id SERIAL PRIMARY KEY,
        prediction_time TIMESTAMP,
        tenure INTEGER,
        monthly_charge FLOAT,
        referrals INTEGER,
        dependents INTEGER,
        contract VARCHAR(50),
        internet_service VARCHAR(50),
        online_security VARCHAR(50),
        payment_method VARCHAR(50),
        billing VARCHAR(50),
        churn_probability FLOAT,
        prediction_status VARCHAR(20),
        customer_segment VARCHAR(50),
        confidence FLOAT,
        estimated_loss FLOAT
    )
    """)
    conn.commit()

# =========================================================
# ADVANCED RULE-BASED EXPERT ENGINE (Dynamic Configuration)
# =========================================================

def generate_local_expert_analysis(prob, tenure, monthly_charge, contract, high_threshold, medium_threshold):
    if prob >= (high_threshold / 100.0):
        risk_level = "High"
    elif prob >= (medium_threshold / 100.0):
        risk_level = "Medium"
    else:
        risk_level = "Low"
    
    summary = f"### 🧠 Executive Decision Summary ({risk_level} Churn Risk)\n\n"
    
    if risk_level == "High":
        summary += f"🔴 **Churn Diagnosis:** The machine learning model identified a critical churn probability of **{prob:.1%}** (exceeding your enterprise {high_threshold}% risk threshold).\n\n"
        summary += f"⚠️ **Customer Profile:** The client's dynamic profile reveals high volatility due to high core expenses (**${monthly_charge:.2f}/mo**) and a flexible contract loop.\n\n"
        summary += f"💸 **Financial Impact:** Taking no retention measures represents an immediate contractual revenue leakage estimated at **${monthly_charge * 12:.2f}** over the next 12 cycles.\n\n"
        summary += "🎯 **Strategic Retention Action 1:** Immediate high-priority account escalation required.\n\n"
        summary += "🎯 **Strategic Retention Action 2:** Proactively offer a dedicated onboarding support pathway."
        
    elif risk_level == "Medium":
        summary += f"🟡 **Churn Diagnosis:** This profile exhibits a moderate churn variance of **{prob:.1%}** (positioned within your {medium_threshold}% - {high_threshold}% buffer zone).\n\n"
        summary += f"📈 **Lifecycle Phase:** With a current tenure standing of **{tenure} months**, the customer has entered a critical evaluation lifecycle phase.\n\n"
        summary += f"💸 **Financial Impact:** Moderate asset exposure. Annual recurring revenue at risk scales to **${monthly_charge * 12:.2f}**.\n\n"
        summary += "🎯 **Strategic Retention Action 1:** Trigger automated CRM outreach.\n\n"
        summary += "🎯 **Strategic Retention Action 2:** Deploy a contextual satisfaction survey."
        
    else:
        summary += f"🟢 **Churn Diagnosis:** Highly resilient customer matrix with a nominal churn risk of **{prob:.1%}** (well below your management threshold of {medium_threshold}%).\n\n"
        summary += f"🔒 **Stability Link:** Long-term structural alignment observed over a tenure of **{tenure} monthsfactory**.\n\n"
        summary += "🎯 **Strategic Retention Action:** Maintain standard operational posture.\n\n"
        summary += "📢 **Margin Protection:** Do not dilute profit margins with unprompted discounts."
        
    return summary

# =========================================================
# LOAD LOTTIE ANIMATIONS
# =========================================================
def load_lottie(url):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            return r.json()
        return None
    except:
        return None

warning_animation = load_lottie("https://assets9.lottiefiles.com/packages/lf20_qp1q7mct.json")
success_animation = load_lottie("https://assets10.lottiefiles.com/packages/lf20_jbrw3hcz.json")

# =========================================================
# LOAD MODEL ASSETS
# =========================================================
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("xgb_churn_model.pkl")
        columns = joblib.load("model_columns.pkl")
        explainer = shap.TreeExplainer(model)
        return model, columns, explainer
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None, None, None

model, model_columns, explainer = load_assets()

# =========================================================
# SHAP HTML COMPONENT
# =========================================================
def st_shap(plot, height=None):
    shap_html = f"""
    <head>{shap.getjs()}</head>
    <body>{plot.html()}</body>
    """
    components.html(shap_html, height=height)

# =========================================================
# PDF REPORT GENERATION
# =========================================================
def generate_pdf(status, prob, segment, recommendations, estimated_loss):
    try:
        pdf = FPDF()
        pdf.add_page()
        effective_width = pdf.w - 2 * pdf.l_margin
        clean_segment = segment.replace("🟢", "").replace("🟡", "").replace("🔴", "").strip()

        pdf.set_font("Arial", 'B', 18)
        pdf.cell(effective_width, 12, txt="Customer Churn DSS Report", ln=True, align='C')
        pdf.ln(10)

        pdf.set_font("Arial", size=12)
        pdf.cell(effective_width, 10, txt=f"Prediction Status: {status}", ln=True)
        pdf.cell(effective_width, 10, txt=f"Churn Risk: {prob * 100:.2f}%", ln=True)
        pdf.cell(effective_width, 10, txt=f"Customer Segment: {clean_segment}", ln=True)
        pdf.cell(effective_width, 10, txt=f"Estimated Annual Revenue Loss: ${estimated_loss:.2f}", ln=True)
        pdf.ln(10)

        pdf.set_font("Arial", 'B', 14)
        pdf.cell(effective_width, 10, txt="Recommendations", ln=True)
        pdf.set_font("Arial", size=11)

        if recommendations:
            for rec in recommendations:
                clean_rec = rec.encode('ascii', 'ignore').decode('ascii')
                pdf.multi_cell(effective_width, 8, txt=f"- {clean_rec}")
        else:
            pdf.multi_cell(effective_width, 8, txt="No immediate action required.")

        pdf.output("customer_report.pdf")
        return True
    except Exception as e:
        st.error(f"PDF Error: {e}")
        return False

# =========================================================
# SESSION STATE INITIALIZATION
# =========================================================
if "input_encoded" not in st.session_state:
    st.session_state.input_encoded = None
if "history" not in st.session_state:
    st.session_state.history = []
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_results" not in st.session_state:
    st.session_state.current_results = None

# =========================================================
# LOGIN PAGE
# =========================================================
if not st.session_state.logged_in:
    st.markdown("""
    <style>
    .login-box {
        background-color: #101417;
        padding: 40px;
        border-radius: 20px;
        border: 1px solid #31CCF6;
        box-shadow: 0px 0px 20px rgba(0,0,0,0.4);
        margin-top: 100px;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<div class='login-box'>", unsafe_allow_html=True)
        st.title("Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        login_btn = st.button("Login", use_container_width=True)

        if login_btn:
            if username == "admin" and password == "123":
                st.session_state.logged_in = True
                st.success("Login Successful")
                st.rerun()
            else:
                st.error("Invalid Username or Password")
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# =========================================================
# ADVANCED CORPORATE SIDEBAR ECOSYSTEM
# =========================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3208/3208560.png", width=90)
    st.title("Enterprise DSS")
    st.caption("v4.0 | Batch Processing Active")
    st.divider()
    
    st.markdown("### 👤 Active Analyst")
    st.caption("Logged in as: **admin_corporate**")
    st.caption("Role: **Senior Risk Manager**")
    st.divider()
    
    high_threshold = 70
    medium_threshold = 30
    st.divider()
    
    st.markdown("### 🔌 System Infrastructure")
    if conn is not None:
        st.success("🟢 PostgreSQL Connected")
    else:
        st.error("🔴 PostgreSQL Disconnected")
    st.success("🟢 XGBoost Core Active")
    st.success("🟢 Batch Mode Engine")
    st.divider()
    
    if st.button("🚪 Logout from Session", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.current_results = None
        st.session_state.input_encoded = None
        st.success("Logged out successfully.")
        st.rerun()

# =========================================================
# MAIN MONITORING KPIs
# =========================================================
if conn is not None:
    try:
        query_stats = "SELECT * FROM customer_predictions"
        stats_df = pd.read_sql(query_stats, conn)
        
        if len(stats_df) > 0:
            total_predictions = len(stats_df)
            h_thresh_val = high_threshold / 100.0
            m_thresh_val = medium_threshold / 100.0
            
            low_risk = len(stats_df[stats_df["churn_probability"] < m_thresh_val])
            medium_risk = len(stats_df[(stats_df["churn_probability"] >= m_thresh_val) & (stats_df["churn_probability"] < h_thresh_val)])
            high_risk = len(stats_df[stats_df["churn_probability"] >= h_thresh_val])

            stats_df["risk_value"] = stats_df["churn_probability"] * stats_df["monthly_charge"] * 12
            revenue_at_risk = stats_df["risk_value"].sum()
            expected_loss = revenue_at_risk
            churn_pressure_index = stats_df["churn_probability"].mean()

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Revenue at Risk 💰", f"${revenue_at_risk:,.2f}")
            k2.metric("Expected Loss 📉", f"${expected_loss:,.2f}")
            k3.metric("High Risk Customers ⚠️", high_risk)
            k4.metric("Churn Pressure Index 🧠", f"{churn_pressure_index:.2%}")

            k5, k6, k7 = st.columns(3)
            k5.metric("Low Risk Customers 🟢", low_risk)
            k6.metric("Medium Risk Customers 🟡", medium_risk)
            k7.metric("Total Predictions 📊", total_predictions)
        else:
            st.info("ℹ️ System initialized. Database is currently awaiting data records.")
    except Exception as db_err:
        st.warning(f"Could not load historical dashboard statistics: {db_err}")

# =========================================================
# INTERFACE TABS
# =========================================================
tab1, tab2 = st.tabs([
    "📋 Decision Support",
    "🔍 Explainability (SHAP)"
])

# =========================================================
# TAB 1: DECISION SUPPORT SYSTEM ENGINE
# =========================================================
with tab1:
    analysis_mode = st.radio(
        "🛠️ Choose Analysis Mode / اختر طريقة التحليل:",
        ["👤 Single Customer Entry (عميل منفرد)", "📂 Bulk Batch Upload (قائمة عملاء عبر ملف)"],
        horizontal=True
    )

    if analysis_mode == "👤 Single Customer Entry (عميل منفرد)":
        st.subheader("Single Customer Entry")
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                tenure = st.slider("Tenure (Months)", 0, 72, 12)
                monthly_charge = st.number_input("Monthly Charge ($)", 0.0, 200.0, 65.0)
                referrals = st.number_input("Referrals", 0, 20, 0)
                dependents = st.number_input("Dependents", 0, 10, 0)
            with c2:
                contract = st.selectbox("Contract", ["Month-to-Month", "One Year", "Two Year"])
                internet = st.selectbox("Internet Service", ["Fiber Optic", "DSL", "No"])
                security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                payment = st.selectbox("Payment Method", ["Bank Withdrawal", "Credit Card", "Mailed Check"])
                billing = st.selectbox("Paperless Billing", ["No", "Yes"])

            submit = st.form_submit_button("🚀 Run Analysis", use_container_width=True)

        if submit:
            input_df = pd.DataFrame([{
                'Tenure in Months': tenure,
                'Number of Referrals': referrals,
                'Number of Dependents': dependents,
                'Monthly Charge': monthly_charge,
                'Contract': contract,
                'Online Security': security,
                'Paperless Billing': billing,
                'Payment Method': payment,
                'Internet Service': internet
            }])

            encoded = pd.get_dummies(input_df)
            for col in model_columns:
                if col not in encoded.columns:
                    encoded[col] = 0

            st.session_state.input_encoded = encoded[model_columns]
            prob = float(model.predict_proba(st.session_state.input_encoded)[0][1])
            status = "CHURN" if prob > 0.5 else "STAY"
            confidence = abs(prob - 0.5) * 200

            if prob < (medium_threshold / 100.0):
                segment = "🟢 Loyal Customer"
            elif prob < (high_threshold / 100.0):
                segment = "🟡 Medium Risk"
            else:
                segment = "🔴 Critical Customer"

            estimated_loss = monthly_charge * 12
            ret_cost = 50 if prob >= (high_threshold / 100.0) else 25 if prob >= (medium_threshold / 100.0) else 10

            recs = []
            if monthly_charge > 80: recs.append("Offer lower-tier package.")
            if tenure < 6: recs.append("Customer onboarding follow-up.")
            if referrals == 0: recs.append("Launch referral campaign.")
            if prob >= (high_threshold / 100.0): recs.append("Escalate to retention team.")
            if contract == "Month-to-Month": recs.append("Offer annual contract discount.")
            if not recs: recs.append("No immediate intervention required.")

            st.session_state.history.append({"Time": datetime.now().strftime("%H:%M:%S"), "Risk": round(prob, 3), "Status": status, "Segment": segment})

            expert_report = generate_local_expert_analysis(prob, tenure, monthly_charge, contract, high_threshold, medium_threshold)

            st.session_state.current_results = {
                "prob": prob, "status": status, "confidence": confidence, "segment": segment,
                "estimated_loss": estimated_loss, "ret_cost": ret_cost, "recs": recs, "expert_report": expert_report,
                "tenure": tenure, "monthly_charge": monthly_charge, "contract": contract, "referrals": referrals,
                "dependents": dependents, "internet": internet, "security": security, "payment": payment, "billing": billing
            }

            if conn is not None:
                try:
                    cursor.execute("""
                    INSERT INTO customer_predictions (
                        prediction_time, tenure, monthly_charge, referrals, dependents,
                        contract, internet_service, online_security, payment_method, billing,
                        churn_probability, prediction_status, customer_segment, confidence, estimated_loss
                    ) VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """, (int(tenure), float(monthly_charge), int(referrals), int(dependents), str(contract), str(internet), str(security), str(payment), str(billing), float(prob), str(status), str(segment), float(confidence), float(estimated_loss)))
                    conn.commit()
                    st.rerun()
                except Exception as db_ins_err:
                    st.warning(f"Database sync skipped: {db_ins_err}")

# =========================================================
    # 📂 قسم التحليل الجماعي المعدل (استبدل هذا الجزء فقط في كودك القديم)
    # =========================================================
    else:
        st.subheader("📂 Bulk Customer Batch Processing")
        uploaded_file = st.file_uploader("Upload Customers File / اختر ملف البيانات", type=["csv"])
        
        if uploaded_file is not None:
            try:
                # 1. قراءة الملف المرفوع
                batch_df = pd.read_csv(uploaded_file)
                st.success("✅ تم تحميل الملف بنجاح.")
                
                run_batch = st.button("⚡ Execute Batch Analysis", use_container_width=True)
                
                if run_batch:
                    # 2. إنشاء مصفوفة فارغة بكافة الأعمدة الدقيقة التي يتوقعها الموديل
                    prepared_df = pd.DataFrame(columns=model_columns)
                    
                    # 3. دمج بيانات العميل تلقائياً وتعبئة الأعمدة الناقصة بـ 0
                    prepared_df = pd.concat([prepared_df, batch_df], axis=0).fillna(0)
                    
                    # 4. التأكد من الترتيب الصحيح للأعمدة ونوع البيانات المتوافق مع نموذج Logistic Regression / XGBoost
                    final_batch_encoded = prepared_df[model_columns].astype(float)
                    
                    # 5. حساب التنبؤات والاحتمالات لكافة الأسطر دفعة واحدة
                    batch_probs = model.predict_proba(final_batch_encoded)[:, 1]
                    
                    predictions_log = []
                    progress_bar = st.progress(0)
                    
                    # 6. بناء جدول النتائج لعرضه وتخزينه
                    for idx, row in batch_df.iterrows():
                        prob_val = float(batch_probs[idx])
                        status_val = "CHURN" if prob_val > 0.5 else "STAY"
                        
                        # تحديد الشريحة بناءً على العتبات المحددة في الشريط الجانبي
                        if prob_val >= (high_threshold / 100.0):
                            seg_val = "🔴 Critical"
                        elif prob_val >= (medium_threshold / 100.0):
                            seg_val = "🟡 Medium"
                        else:
                            seg_val = "🟢 Loyal"
                        
                        # جلب قيم الأعمدة الأساسية للعرض (إذا لم تكن موجودة يضع 0)
                        tenure_val = row.get('Tenure in Months', row.get('tenure', 0))
                        charge_val = row.get('Monthly Charge', row.get('monthly_charge', 0))
                        
                        predictions_log.append({
                            "Customer ID": idx + 1,
                            "Tenure (Months)": tenure_val,
                            "Monthly Charge ($)": charge_val,
                            "Churn Probability": f"{prob_val:.2%}",
                            "Status": status_val,
                            "Segment": seg_val
                        })
                        progress_bar.progress((idx + 1) / len(batch_df))
                        
                    # 7. عرض جدول النتائج النهائي للمستخدم
                    st.subheader("📊 Output Results Preview")
                    results_df = pd.DataFrame(predictions_log)
                    st.dataframe(results_df, use_container_width=True)
                    
            except Exception as file_err:
                st.error(f"حدث خطأ أثناء معالجة الملف: {file_err}")

    # =========================================================
    # 👤 آلية العرض لنتائج العميل المنفرد
    # =========================================================
    if analysis_mode == "👤 Single Customer Entry (عميل منفرد)" and st.session_state.current_results is not None:
        res = st.session_state.current_results
        current_prob = res["prob"]
        
        if current_prob < (medium_threshold / 100.0):
            live_segment = "🟢 Loyal Customer"
            live_cost = 10
        elif current_prob < (high_threshold / 100.0):
            live_segment = "🟡 Medium Risk"
            live_cost = 25
        else:
            live_segment = "🔴 Critical Customer"
            live_cost = 50

        live_report = generate_local_expert_analysis(current_prob, res["tenure"], res["monthly_charge"], res["contract"], high_threshold, medium_threshold)
        
        st.write("---")
        st.subheader("🎯 Diagnostic Evaluation")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", res["status"], f"{current_prob:.1%}")
        m2.metric("AI Confidence", f"{res['confidence']:.1f}%")
        m3.metric("Segment (Live Updates)", live_segment)

        st.progress(current_prob)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=current_prob * 100,
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#1f77b4"},
                'steps': [
                    {'range': [0, medium_threshold], 'color': "green"},
                    {'range': [medium_threshold, high_threshold], 'color': "yellow"},
                    {'range': [high_threshold, 100], 'color': "red"}
                ]
            }
        ))
        gauge.update_layout(template="plotly_dark", height=300)
        st.plotly_chart(gauge, use_container_width=True)

        if warning_animation is not None and current_prob >= (high_threshold / 100.0):
            st_lottie(warning_animation, height=180)
        elif success_animation is not None and current_prob < (high_threshold / 100.0):
            st_lottie(success_animation, height=180)

        st.subheader("Financial Impact Analysis")
        b1, b2 = st.columns(2)
        b1.metric("Potential Annual Loss", f"${res['estimated_loss']:,.2f}")
        b2.metric("Recommended Budget (Live)", f"${live_cost}")

        st.subheader("🧠 Executive Strategic Analysis")
        st.info(live_report)

        # =========================================================
        # 🎛️ Strategic What-If Simulation Workspace
        # =========================================================
        st.write("---")
        st.subheader("🎛️ Strategic What-If Simulation Workspace")
        st.markdown("💡 *استخدم لوحة المحاكاة بالأسفل لتجربة حلول إدارية فورية للعميل وملاحظة مدى انخفاض نسبة المغادرة الناتجة عن الذكاء الاصطناعي:*")
        
        sim_c1, sim_c2, sim_c3 = st.columns(3)
        with sim_c1: sim_tenure = st.slider("Simulated Tenure (Months)", 0, 72, int(res["tenure"]), key="sim_t")
        with sim_c2: sim_charge = st.slider("Simulated Monthly Charge ($)", 0.0, 200.0, float(res["monthly_charge"]), key="sim_c")
        with sim_c3: sim_contract = st.selectbox("Simulated Contract Type", ["Month-to-Month", "One Year", "Two Year"], index=["Month-to-Month", "One Year", "Two Year"].index(res["contract"]), key="sim_con")
            
        sim_df = pd.DataFrame([{
            'Tenure in Months': sim_tenure, 'Number of Referrals': res["referrals"], 'Number of Dependents': res["dependents"],
            'Monthly Charge': sim_charge, 'Contract': sim_contract, 'Online Security': res["security"],
            'Paperless Billing': res["billing"], 'Payment Method': res["payment"], 'Internet Service': res["internet"]
        }])
        
        sim_encoded = pd.get_dummies(sim_df)
        for col in model_columns:
            if col not in sim_encoded.columns: sim_encoded[col] = 0
                
        sim_prob = float(model.predict_proba(sim_encoded[model_columns])[0][1])
        
        sc1, sc2 = st.columns(2)
        sc1.metric("Original Churn Risk", f"{current_prob:.2%}")
        risk_diff = sim_prob - current_prob
        sc2.metric(label="Simulated Churn Risk (After Strategy)", value=f"{sim_prob:.2%}", delta=f"{risk_diff:.2%}", delta_color="inverse")
        
        if sim_prob < current_prob:
            st.success(f"🎉 **حل استراتيجي ناجح:** تعديل هذه المعطيات سيؤدي إلى خفض احتمالية مغادرة العميل بمقدار **{abs(risk_diff):.1%}**!")
        else:
            st.warning("⚠️ **تنبيه:** هذا التعديل المقترح لم يقلل من مخاطر مغادرة العميل، يرجى تجربة استراتيجية أخرى.")

        st.write("---")
        st.subheader("📋 Actionable Business Recommendations")
        for r in res["recs"]: st.info(r)

        st.subheader("📄 Report Export Station")
        if generate_pdf(res["status"], current_prob, live_segment, res["recs"], res["estimated_loss"]):
            try:
                with open("customer_report.pdf", "rb") as f:
                    st.download_button("📥 Download Corporate PDF Report", data=f, file_name=f"Churn_Report_{datetime.now().strftime('%Y%m%d')}.pdf", mime="application/pdf", use_container_width=True)
            except FileNotFoundError:
                st.error("Generated PDF report file was misplaced.")

    if len(st.session_state.history) > 0:
        st.write("---")
        st.subheader("📜 Session Prediction History")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

    if conn is not None:
        try:
            st.write("---")
            st.subheader("🗄️ Relational PostgreSQL Records Log")
            query = "SELECT * FROM customer_predictions ORDER BY id DESC LIMIT 50"
            db_df = pd.read_sql(query, conn)
            st.dataframe(db_df, use_container_width=True)

            if len(db_df) > 0:
                st.subheader("📊 Enterprise Analytics & Trend Workspace")
                g1, g2 = st.columns(2)
                
                with g1:
                    risk_counts = db_df["prediction_status"].value_counts()
                    fig = go.Figure(data=[go.Pie(labels=risk_counts.index, values=risk_counts.values, hole=.4)])
                    fig.update_layout(title_text="Risk Category Distribution", template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True)
                
                with g2:
                    db_df["prediction_time"] = pd.to_datetime(db_df["prediction_time"])
                    db_df["date"] = db_df["prediction_time"].dt.date
                    trend_df = db_df.groupby("date").size()
                    trend_fig = go.Figure()
                    trend_fig.add_trace(go.Scatter(x=trend_df.index, y=trend_df.values, mode='lines+markers', line=dict(color='#31CCF6')))
                    trend_fig.update_layout(title="Volume Analysis Trend Line", template="plotly_dark")
                    st.plotly_chart(trend_fig, use_container_width=True)
        except Exception as pane_err:
            st.caption(f"Historical charts rendering paused: {pane_err}")

# =========================================================
# TAB 2: EXPLAINABILITY ECOSYSTEM (SHAP WORKSPACE)
# =========================================================
with tab2:
    if st.session_state.input_encoded is not None:
        st.subheader("🔍 Model Explainability Matrix")
        shap_values = explainer.shap_values(st.session_state.input_encoded)

        shap_importance = np.abs(shap_values[0])
        top_feature_index = np.argmax(shap_importance)
        top_feature = st.session_state.input_encoded.columns[top_feature_index]
        top_value = st.session_state.input_encoded.iloc[0, top_feature_index]

        st.error(f"🔥 Primary Risk Driver Identified: **{top_feature}** (Observed Value: {top_value})")

        st.subheader("Local Interpretability: SHAP Force Plot")
        st_shap(shap.force_plot(explainer.expected_value, shap_values[0], st.session_state.input_encoded.iloc[0, :]), height=140)

        st.divider()
        st.subheader("Structural Factor Decomposition: SHAP Waterfall Plot")
        plt.style.use('dark_background')
        fig_wf, ax_wf = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values[0], base_values=explainer.expected_value, data=st.session_state.input_encoded.iloc[0], feature_names=st.session_state.input_encoded.columns.tolist()
            ), show=False, max_display=10
        )
        ax_wf.tick_params(colors='white', labelsize=10)
        fig_wf.patch.set_facecolor('#0b0e14')
        st.pyplot(fig_wf)
    else:
        st.info("💡 Diagnostic feature matrix is vacant. Please execute an analysis on a single customer first to view SHAP graphs.")

# =========================================================
# FOOTER SYSTEM
# =========================================================
st.divider()
st.caption("Enterprise AI Decision Support System | Powered by XGBoost Core & Batch Processing Engine | PostgreSQL Enterprise Cluster Sync")