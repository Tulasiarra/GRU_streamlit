import streamlit as st
import pandas as pd
from src.inference import evaluate_gru_sentiment

# 1. Initialize Web App Configurations
st.set_page_config(page_title="GRU Optimization Engine", page_icon="⚙️", layout="wide")

# Modern styling overrides for metrics and display boxes
st.markdown("""
    <style>
    div[data-testid="stMetricValue"] { font-size: 2.1rem; font-weight: 700; color: #0284c7; }
    .stTextArea textarea { font-size: 1.1rem; }
    .insight-box { background-color: #f0f9ff; border-left: 5px solid #0284c7; padding: 15px; border-radius: 4px; }
    </style>
    """, unsafe_allow_html=True)

# 2. Interactive Sidebar Technical Tracking Parameter Panel
st.sidebar.header("⚙️ Architecture Properties")
st.sidebar.markdown("---")
st.sidebar.text_input("Gated Core Variant", value="Gated Recurrent Unit (GRU)", disabled=True)
st.sidebar.text_input("Active Gating Matrix", value="Reset & Update Gates Only", disabled=True)
st.sidebar.text_input("Structural State Matrix", value="Hidden State Matrix (h_t)", disabled=True)
st.sidebar.warning("⚡ Engine Note: The explicit Cell State track (c_t) is removed in GRU, reducing network parameter overhead by ~33% compared to classic LSTMs.")

# 3. Main Layout Headers
st.title("⚡ High-Efficiency Sequence Processor (GRU Framework)")
st.write("Deploys a streamlined gating network that minimizes training latency while retaining long-range structural text memory profiles.")
st.markdown("---")

col_left, col_right = st.columns([1.2, 1], gap="large")

with col_left:
    st.subheader("📥 Input String Ingestion")
    st.markdown("Provide a test sequence to route through the GRU hidden state tracker:")
    
    user_input = st.text_area(
        "Enter test sentence review:", 
        value="This new framework is highly streamlined, fast, and optimized.",
        height=140
    )
    
    execute_gru = st.button("EXECUTE FAST INFERENCE", type="primary", use_container_width=True)

with col_right:
    st.subheader("📊 Gated Recurrent Unit Engine Output")
    
    if execute_gru:
        if user_input.strip() == "":
            st.warning("Execution error: Text workspace area cannot be empty.")
        else:
            with st.spinner("Processing sequences through Keras GRU hidden gates..."):
                # Call our updated Keras inference engine
                prob_score = evaluate_gru_sentiment(user_input)
                
            if prob_score is None:
                st.error("🚨 System Failure: Weights matrix (.h5 format) missing. Run 'python src/training.py' inside your terminal first.")
            else:
                m1, m2 = st.columns(2)
                sentiment_label = "POSITIVE VALUE MATCH" if prob_score >= 0.5 else "NEGATIVE VALUE MATCH"
                confidence = prob_score if prob_score >= 0.5 else (1.0 - prob_score)
                
                with m1:
                    st.metric(label="Calculated GRU Sentiment", value=sentiment_label)
                with m2:
                    st.metric(label="Sigmoid Accuracy Index", value=f"{confidence:.2%}")
                    
                st.progress(prob_score, text=f"Sigmoid Boundary Layer Score: {prob_score:.4f}")
                
                # Presentation talking points block
                st.markdown("---")
                st.markdown("""
                <div class='insight-box'>
                <h3>💡 Presentation Talking Points: GRU vs LSTM</h3>
                When defending this module to your evaluators, highlight these direct mechanical advantages:
                <ul>
                    <li><b>Parameter Compression:</b> By combining the cell state and hidden state into a single tracking vector ($h_t$), GRU handles long dependencies with fewer moving mathematical parts.</li>
                    <li><b>Gating Efficiency:</b> It drop standard LSTMs down from three gates to just two (the <b>Reset Gate</b> which drops out dated history, and the <b>Update Gate</b> which decides what to remember).</li>
                    <li><b>Computational Edge:</b> Fewer matrix multiplications mean less memory utilization per training epoch, making it highly optimal for lightweight edge deployment environments.</li>
                </ul>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("System Engine idling. Trigger a streamlined inference pass to check outputs.")