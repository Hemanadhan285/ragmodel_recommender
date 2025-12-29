import streamlit as st
import time
import os
import sys
from datetime import datetime

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from app.embeddings_service import encode_single
from app.chroma_client import query_topk, get_collection
from app.mongo_client import (
    insert_kb_entry, get_kb_entries, log_query, 
    get_history, get_kb_entry_by_name, get_db
)
from app.llm_reasoner import reason_against_candidates
from app.query_analyzer import analyze_query_features, boost_scores_by_features
from app.hybrid_scoring import hybrid_fusion, apply_confidence_boost

st.set_page_config(
    page_title="RAG Architecture Recommender",
    page_icon="🤖",
    layout="wide"
)

# Session state defaults
if "settings" not in st.session_state:
    st.session_state.settings = {
        "w_embed": 0.5,
        "w_llm": 0.5,
        "top_k": 5,
        "enable_boosting": True,
        "adaptive_weights": True  # NEW: Enable adaptive weighting
    }

if "show_correction_form" not in st.session_state:
    st.session_state["show_correction_form"] = False

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .intent-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        background-color: #667eea;
        color: white;
        font-size: 0.9rem;
        margin: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🤖 RAG Architecture Recommender</div>', unsafe_allow_html=True)
st.markdown("**AI-powered recommendation system using Semantic Search + LLM Reasoning**")

# Sidebar
page = st.sidebar.selectbox("📄 Page", ["🏠 Main", "🔍 Explorer", "📊 History", "⚙️ Settings"])

# Get ChromaDB collection
collection = get_collection("kb_collection")

# ====================================================================
# MAIN PAGE
# ====================================================================
if page == "🏠 Main":
    st.header("Describe Your RAG Problem")

    with st.form("recommend_form"):
        problem = st.text_area(
            "Problem Statement",
            height=150,
            placeholder="Example: I need a chatbot that can understand images uploaded by users and remember conversation history..."
        )

        col1, col2 = st.columns(2)
        
        with col1:
            domain = st.selectbox(
                "Domain",
                ["General", "Legal", "Medical", "Finance", "Technical", "Research", "Education"]
            )
        
        with col2:
            top_k = st.slider(
                "Number of Candidates",
                3, 10,
                value=st.session_state.settings.get("top_k", 5),
                help="How many architectures to evaluate. More = comprehensive but slower."
            )

        # Advanced settings (collapsible)
        with st.expander("⚙️ Advanced Settings"):
            col_a, col_b = st.columns(2)
            with col_a:
                acc = st.slider("Accuracy Importance", 0.0, 1.0, 0.7, step=0.05)
            with col_b:
                speed = st.slider("Speed Requirement", 0.0, 1.0, 0.5, step=0.05)
            
            adaptive_mode = st.checkbox(
                "Use Adaptive Weighting",
                value=st.session_state.settings.get("adaptive_weights", True),
                help="Automatically adjust embedding vs LLM weights based on query type"
            )

        submit = st.form_submit_button("🚀 Get Recommendation", use_container_width=True, type="primary")

    # Process recommendation
    if submit and problem and problem.strip():
        progress = st.progress(0)
        status = st.empty()

        try:
            # STEP 1: Analyze features with intent detection
            status.text("🔍 Analyzing query intent and features...")
            progress.progress(10)
            features = analyze_query_features(problem)
            
            # Display detected intent
            primary_intent = features.get('primary_intent', 'simple')
            intent_confidence = features.get('intent_confidence', 0.5)
            
            intent_col1, intent_col2 = st.columns([3, 1])
            with intent_col1:
                st.info(
                    f"**🎯 Detected Intent:** `{primary_intent.upper()}` "
                    f"(Confidence: {intent_confidence*100:.0f}%)\n\n"
                    f"{'✅ Multimodal content' if features['is_multimodal'] else ''} "
                    f"{'✅ Memory needed' if features['needs_memory'] else ''} "
                    f"{'✅ High accuracy required' if features['needs_accuracy'] else ''} "
                    f"{'✅ Complex reasoning' if features['needs_reasoning'] else ''}"
                )
            
            time.sleep(0.3)

            # STEP 2: Semantic search
            status.text("🔎 Performing semantic vector search...")
            progress.progress(30)
            chroma_items = query_topk(collection, problem, top_k=int(top_k))
            status.text(f"Found {len(chroma_items)} similar architectures")
            progress.progress(50)
            time.sleep(0.2)

            # Prepare candidates
            candidates = []
            candidate_names = []
            candidate_sims = []

            for it in chroma_items:
                m = it.get("metadata", {})
                name = m.get("name", it.get("id"))
                candidate_names.append(name)

                distance = it.get("score", 0.0)
                similarity = 1.0 / (1.0 + distance)
                candidate_sims.append(similarity)

                entry = get_kb_entry_by_name(name)
                if entry:
                    candidates.append(entry)
                else:
                    candidates.append({
                        "name": name,
                        "description": m.get("description", ""),
                        "mechanism": m.get("mechanism", ""),
                        "keywords": m.get("keywords", "").split(", ")
                    })

            if not candidates:
                st.warning("⚠️ No similar architectures found. Try different keywords or seed the knowledge base.")
                progress.empty()
                status.empty()
            else:
                # STEP 3: LLM reasoning
                status.text("🤖 Running LLM deep reasoning analysis...")
                progress.progress(70)
                llm_out = reason_against_candidates(problem, candidates, top_k=int(top_k))
                status.text("✅ LLM reasoning complete")
                progress.progress(85)
                time.sleep(0.2)

                # STEP 4: Hybrid fusion with adaptive weights
                status.text("⚖️ Computing hybrid scores...")
                progress.progress(90)
                
                embed_items = [
                    {"name": name, "score": sim} 
                    for name, sim in zip(candidate_names, candidate_sims)
                ]
                llm_items = llm_out.get("architecture_scores", [])

                # Use adaptive or manual weights
                if adaptive_mode:
                    hybrid_results = hybrid_fusion(
                        embed_items, llm_items,
                        w_embed=0.5, w_llm=0.5,
                        features=features  # Pass features for adaptive weighting
                    )
                else:
                    w_embed = st.session_state.settings["w_embed"]
                    w_llm = st.session_state.settings["w_llm"]
                    hybrid_results = hybrid_fusion(
                        embed_items, llm_items,
                        w_embed=w_embed, w_llm=w_llm,
                        features=None
                    )

                # STEP 5: Feature-based boosting
                if st.session_state.settings.get("enable_boosting", True):
                    status.text("⚡ Applying intelligent boosting...")
                    hybrid_results = boost_scores_by_features(hybrid_results, features)
                
                # STEP 6: Confidence boost for strong matches
                hybrid_results = apply_confidence_boost(hybrid_results, features)

                # Save result to session state
                st.session_state["latest_result"] = {
                    "hybrid": hybrid_results,
                    "problem": problem,
                    "domain": domain,
                    "features": features,
                    "llm_flags": {
                        "is_multimodal": llm_out.get("is_multimodal", False),
                        "has_memory_need": llm_out.get("has_memory_need", False),
                        "needs_reasoning": llm_out.get("needs_reasoning", False),
                        "complexity_score": llm_out.get("complexity_score", 0.0)
                    }
                }

                progress.progress(100)
                status.text("✨ Analysis complete!")
                time.sleep(0.3)
                progress.empty()
                status.empty()

                # Log to history
                try:
                    log_query({
                        "problem": problem,
                        "domain": domain,
                        "recommended": hybrid_results[0]["name"] if hybrid_results else None,
                        "confidence": hybrid_results[0]["final_score"] * 100 if hybrid_results else 0,
                        "primary_intent": primary_intent,
                        "intent_confidence": intent_confidence,
                        "all_scores": hybrid_results,
                        "timestamp": datetime.utcnow()
                    })
                except Exception as e:
                    print(f"Failed to log query: {e}")

        except Exception as e:
            st.error(f"❌ Analysis failed: {e}")
            import traceback
            st.code(traceback.format_exc())
            progress.empty()
            status.empty()

    # Display results
    if "latest_result" in st.session_state:
        result = st.session_state["latest_result"]
        hybrid_results = result.get("hybrid", [])
        features = result.get("features", {})

        if not hybrid_results:
            st.error("❌ No recommendations available.")
        else:
            st.markdown("---")
            best = hybrid_results[0]
            recommended_name = best["name"]
            confidence = best["final_score"] * 100

            # Top recommendation card
            st.success(f"### 🏆 Recommended: **{recommended_name}**")

            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            
            col1.metric(
                label="Overall Confidence",
                value=f"{confidence:.1f}%",
                help="Final score after fusion + boosting"
            )
            
            col2.metric(
                label="Semantic Match",
                value=f"{best.get('embed_score', 0.0)*100:.1f}%",
                help="Vector similarity score"
            )
            
            col3.metric(
                label="LLM Reasoning",
                value=f"{best.get('llm_score', 0.0)*100:.1f}%",
                help="LLM analysis score"
            )
            
            col4.metric(
                label="Intent Match",
                value=f"{features.get('intent_confidence', 0.5)*100:.0f}%",
                help="Confidence in detected intent"
            )

            # Reasoning
            st.markdown("### 💡 Why This Architecture?")
            reasoning = best.get('reasoning', 'Selected based on hybrid analysis.')
            st.info(reasoning, icon="💡")

            # Weights used (if available)
            if "weights_used" in best:
                weights = best["weights_used"]
                st.caption(
                    f"📊 Weights used: Embeddings={weights['embed']:.2f}, "
                    f"LLM={weights['llm']:.2f}"
                )

            # Tabs
            tab1, tab2, tab3, tab4 = st.tabs([
                "📋 Details",
                "✅ Strengths & ⚠️ Weaknesses",
                "🔄 Alternatives",
                "📐 Architecture"
            ])

            with tab1:
                entry = get_kb_entry_by_name(recommended_name)
                if entry:
                    st.markdown(f"**Description:** {entry.get('description', '')}")
                    st.markdown(f"**Mechanism:** {entry.get('mechanism', '')}")
                    st.markdown(f"**Keywords:** {', '.join(entry.get('keywords', []))}")

            with tab2:
                entry = get_kb_entry_by_name(recommended_name)
                if entry:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**✅ Strengths**")
                        for s in entry.get('strengths', []):
                            st.markdown(f"- {s}")
                    with c2:
                        st.markdown("**⚠️ Weaknesses**")
                        for w in entry.get('weaknesses', []):
                            st.markdown(f"- {w}")

            with tab3:
                st.markdown("**🔄 Alternative Options:**")
                for i, alt in enumerate(hybrid_results[1:4], 2):
                    with st.expander(f"{i}. {alt['name']} ({alt['final_score']*100:.1f}%)"):
                        st.write(alt.get('reasoning', 'No reasoning available'))

            with tab4:
                entry = get_kb_entry_by_name(recommended_name)
                if entry and entry.get('ascii_diagram'):
                    st.code(entry['ascii_diagram'], language='text')

            # Feedback
            st.markdown("---")
            st.markdown("### 📝 Was this recommendation helpful?")

            st.session_state["last_result"] = {
                "problem": result.get("problem"),
                "recommended": recommended_name,
                "confidence": confidence
            }

            col_yes, col_no = st.columns(2)

            if col_yes.button("✅ Yes, accurate!", key="yes_feedback"):
                try:
                    log_query({
                        **st.session_state.get("last_result", {}),
                        "feedback": "positive",
                        "timestamp": datetime.utcnow()
                    })
                    st.success("✅ Feedback saved! Thank you.")
                except Exception as e:
                    st.error(f"❌ Failed to save feedback: {e}")

            if col_no.button("❌ Wrong recommendation", key="no_feedback"):
                st.session_state["show_correction_form"] = True
                st.rerun()

            # Correction form
            if st.session_state.get("show_correction_form", False):
                st.markdown("### 🔧 Help us improve")
                with st.form("correction_form"):
                    all_archs = [e['name'] for e in get_kb_entries()]
                    correct = st.selectbox("Correct architecture:", all_archs)
                    comment = st.text_area("What was wrong? (optional)")
                    
                    if st.form_submit_button("Submit Correction"):
                        try:
                            log_query({
                                **st.session_state.get("last_result", {}),
                                "feedback": "correction",
                                "correct": correct,
                                "comment": comment,
                                "timestamp": datetime.utcnow()
                            })
                            
                            # Add to correct architecture's examples
                            db = get_db()
                            db.kb.update_one(
                                {"name": correct},
                                {"$addToSet": {"example_queries": result.get("problem")}}
                            )
                            
                            st.success("✅ Correction saved! System will improve.")
                            st.session_state["show_correction_form"] = False
                            st.rerun()
                        except Exception as e:
                            st.error(f"❌ Failed to save: {e}")

# ====================================================================
# EXPLORER
# ====================================================================
elif page == "🔍 Explorer":
    st.header("Architecture Knowledge Base")
    
    entries = get_kb_entries()
    st.write(f"**Total architectures:** {len(entries)}")
    
    # Search filter
    search = st.text_input("🔍 Search architectures", "")
    
    filtered = entries
    if search:
        filtered = [
            e for e in entries 
            if search.lower() in e['name'].lower() or 
               search.lower() in e.get('description', '').lower()
        ]
    
    for entry in filtered:
        with st.expander(f"**{entry['name']}**"):
            st.markdown(entry.get('description', ''))
            st.markdown(f"**Keywords:** {', '.join(entry.get('keywords', []))}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Strengths:**")
                for s in entry.get('strengths', []):
                    st.markdown(f"- {s}")
            with col2:
                st.markdown("**Weaknesses:**")
                for w in entry.get('weaknesses', []):
                    st.markdown(f"- {w}")

# ====================================================================
# HISTORY
# ====================================================================
elif page == "📊 History":
    st.header("Recommendation History")
    
    history = get_history(50)
    st.write(f"**Showing {len(history)} recent queries**")
    
    for h in history:
        with st.expander(
            f"{h.get('timestamp', '')} - {h.get('problem', '')[:60]}..."
        ):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Recommended:** {h.get('recommended', '')}")
                st.write(f"**Domain:** {h.get('domain', 'N/A')}")
            with col2:
                st.write(f"**Confidence:** {h.get('confidence', 0):.1f}%")
                st.write(f"**Feedback:** {h.get('feedback', 'None')}")
            
            if h.get('primary_intent'):
                st.write(f"**Intent:** {h.get('primary_intent')}")

# ====================================================================
# SETTINGS
# ====================================================================
elif page == "⚙️ Settings":
    st.header("System Settings")
    
    with st.form("settings"):
        st.markdown("### Hybrid Scoring Weights")
        
        adaptive = st.checkbox(
            "Enable Adaptive Weighting",
            value=st.session_state.settings["adaptive_weights"],
            help="Automatically adjust weights based on query type"
        )
        
        if not adaptive:
            w_embed = st.slider(
                "Embedding Weight",
                0.0, 1.0,
                st.session_state.settings["w_embed"],
                step=0.05
            )
            w_llm = 1.0 - w_embed
            st.write(f"LLM Weight: {w_llm:.2f}")
        else:
            w_embed = 0.5
            w_llm = 0.5
            st.info("Weights will be calculated dynamically based on query characteristics")
        
        st.markdown("### Features")
        enable_boosting = st.checkbox(
            "Enable feature-based score boosting",
            value=st.session_state.settings["enable_boosting"]
        )
        
        top_k_setting = st.slider(
            "Default number of candidates",
            3, 10,
            st.session_state.settings["top_k"]
        )
        
        if st.form_submit_button("💾 Save Settings"):
            st.session_state.settings["w_embed"] = w_embed
            st.session_state.settings["w_llm"] = w_llm
            st.session_state.settings["enable_boosting"] = enable_boosting
            st.session_state.settings["top_k"] = top_k_setting
            st.session_state.settings["adaptive_weights"] = adaptive
            st.success("✅ Settings saved!")



            # streamlit run app/streamlit_app.py