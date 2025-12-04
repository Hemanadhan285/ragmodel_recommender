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
from app.mongo_client import insert_kb_entry, get_kb_entries, log_query, get_history, get_kb_entry_by_name, get_db
from app.llm_reasoner import reason_against_candidates
from app.query_analyzer import analyze_query_features, boost_scores_by_features
from app.hybrid_scoring import hybrid_fusion

st.set_page_config(page_title="RAG Architecture Recommender", layout="wide")

# Session state defaults
if "settings" not in st.session_state:
    st.session_state.settings = {
        "w_embed": 0.5,
        "w_llm": 0.5,
        "top_k": 5,
        "enable_boosting": True
    }

if "show_correction_form" not in st.session_state:
    st.session_state["show_correction_form"] = False

st.title("RAG Architecture Recommender - Semantic Search + LLM")

# Sidebar
page = st.sidebar.selectbox("Page", ["Main", "Explorer", "History", "Settings"])

# Get ChromaDB collection (do NOT reset here)
collection = get_collection("kb_collection")

# ====================================================================
# MAIN PAGE - form for recommendation
# ====================================================================
if page == "Main":
    st.header("Describe Your Problem")

    with st.form("recommend_form"):
        problem = st.text_area(
            "Problem Statement",
            height=150,
            placeholder="Example: I need a chatbot that remembers user conversations and provides personalized responses..."
        )

        domain = st.selectbox("Domain",
            ["General", "Legal", "Medical", "Finance", "Technical", "Research", "Education"])

        col1, col2, col3 = st.columns(3)

        with col1:
            acc = st.slider(
                "Accuracy Importance",
                0.0, 1.0, 0.7, step=0.05,
                help="Higher accuracy prioritizes architectures like Self-RAG, Graph RAG, and Memory-Augmented RAG. Use HIGH for critical systems."
            )

        with col2:
            speed = st.slider(
                "Speed Requirement",
                0.0, 1.0, 0.5, step=0.05,
                help="Higher speed prioritizes lightweight RAGs. Use HIGH for chatbots or real-time systems."
            )

        with col3:
            top_k = st.number_input(
                "Candidate Count",
                3, 10, value=st.session_state.settings.get("top_k", 5),
                help="How many architectures should be evaluated? Higher = more options but slower. Lower = focused results."
            )

        st.caption("""
        **Why candidates?**  
        Semantic search finds the top architectures based on vector similarity.  
        These *candidates* are then passed to the LLM for deeper reasoning.  
        Choosing 5–7 gives the best balance of variety + speed.
        """)

        submit = st.form_submit_button("Get Recommendation", use_container_width=True)

    # When user submits, compute and store result in session_state (so UI persists)
    if submit and problem and problem.strip():
        progress = st.progress(0)
        status = st.empty()

        try:
            # STEP 1: Analyze features
            status.text("Analyzing query features...")
            progress.progress(10)
            features = analyze_query_features(problem)

            st.info(
                f"**Detected features:** " +
                f"{'Memory needed, ' if features['needs_memory'] else ''}" +
                f"{'High accuracy needed, ' if features['needs_accuracy'] else ''}" +
                f"{'Complex reasoning needed, ' if features['needs_reasoning'] else ''}" +
                f"{'Multimodal, ' if features['is_multimodal'] else ''}" +
                f"Complexity: {features['complexity_score']:.2f}"
            )
            time.sleep(0.2)

            # STEP 2: Semantic search
            status.text("Semantic vector search (NOT keywords!)...")
            progress.progress(30)
            chroma_items = query_topk(collection, problem, top_k=int(top_k))
            status.text(f"Found {len(chroma_items)} semantically similar architectures")
            progress.progress(50)
            time.sleep(0.2)

            # Prepare candidate lists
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

            # If no candidates, save an empty indicator and show message later
            if not candidates:
                st.warning("No semantically similar architectures found. Try increasing candidate count or seeding the KB.")
                # store the "no results" state so UI can display helpful message
                st.session_state["latest_result"] = {
                    "hybrid": [],
                    "problem": problem,
                    "domain": domain,
                    "features": features
                }
                # cleanup progress
                progress.empty()
                status.empty()
            else:
                # STEP 3: LLM reasoning
                status.text("LLM deep reasoning analysis...")
                progress.progress(70)
                llm_out = reason_against_candidates(problem, candidates, top_k=int(top_k))
                status.text("LLM reasoning complete")
                progress.progress(85)
                time.sleep(0.2)

                # STEP 4: Hybrid fusion
                status.text("Computing hybrid scores...")
                progress.progress(90)
                embed_items = [{"name": name, "score": sim} 
               for name, sim in zip(candidate_names, candidate_sims)]

                llm_items = llm_out.get("architecture_scores", [])

                w_embed = st.session_state.settings["w_embed"]
                w_llm = st.session_state.settings["w_llm"]

                hybrid_results = hybrid_fusion(embed_items, llm_items, w_embed=w_embed, w_llm=w_llm)

                # STEP 5: feature-based boosting
                if st.session_state.settings.get("enable_boosting", True):
                    status.text("Applying intelligent boosting...")
                    hybrid_results = boost_scores_by_features(hybrid_results, features)

                # --- Multimodal fallback: ensure correct recommendation for image queries
                if features.get("is_multimodal", False):
                    names_lower = [r.get("name", "").lower() for r in hybrid_results]
                    if not any("multimodal" in n or "image" in n or "vision" in n for n in names_lower):
                        # Create high-confidence fallback entry
                        highest = max((r.get("final_score", 0.0) for r in hybrid_results), default=0.7)
                        fallback = {
                            "name": "Multimodal RAG",
                            "final_score": max(0.92, highest * 0.98),
                            "embed_score": 0.0,
                            "llm_score": 0.95,
                            "reasoning": "Injected fallback because query requests image/vision handling."
                        }
                        hybrid_results.append(fallback)
                        hybrid_results.sort(key=lambda x: x["final_score"], reverse=True)

                # Save full result into session state (so it persists across reruns)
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
                status.text("Analysis complete!")
                time.sleep(0.3)
                progress.empty()
                status.empty()

                # Persist a history entry (brief)
                try:
                    log_query({
                        "problem": problem,
                        "domain": domain,
                        "recommended": hybrid_results[0]["name"] if hybrid_results else None,
                        "confidence": hybrid_results[0]["final_score"] * 100 if hybrid_results else 0,
                        "all_scores": hybrid_results,
                        "timestamp": datetime.utcnow()
                    })
                except Exception:
                    # Don't block UI if logging fails
                    pass

        except Exception as e:
            # show error and ensure no crash
            st.error(f"Analysis failed: {e}")
            progress.empty()
            status.empty()

    # ---------------------------
    # DISPLAY RESULTS & FEEDBACK
    # ---------------------------
    if "latest_result" in st.session_state:
        result = st.session_state["latest_result"]
        hybrid_results = result.get("hybrid", [])
        problem = result.get("problem", "")
        domain = result.get("domain", "")

        if not hybrid_results:
            st.error("No recommendations available. Try re-seeding the KB or increasing candidate count.")
        else:
            # top result
            best = hybrid_results[0]
            recommended_name = best["name"]
            confidence = best["final_score"] * 100

            st.success(f"### Recommended: **{recommended_name}**")

            # Confidence + scores
            col1, col2, col3 = st.columns(3)

            col1.metric(
                label="Confidence",
                value=f"{confidence:.1f}%",
                help="Final score after hybrid fusion + boosting."
            )

            col2.metric(
                label="Embedding Score",
                value=f"{best.get('embed_score', 0.0)*100:.1f}%",
                help="Semantic similarity between your query and architecture description."
            )

            col3.metric(
                label="LLM Score",
                value=f"{best.get('llm_score', 0.0)*100:.1f}%",
                help="How well the architecture matches the problem based on LLM reasoning."
            )

            st.markdown("### 💡 Why This Architecture?")
            st.info(
                best.get('reasoning', 'Selected based on hybrid similarity + LLM reasoning + feature boosting.'),
                icon="💡"
            )

            # Tabs with details
            tab1, tab2, tab3, tab4 = st.tabs([
                "Details",
                "Strengths & Weaknesses",
                "Alternatives",
                "Architecture Diagram"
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
                        st.markdown("**Strengths**")
                        for s in entry.get('strengths', []):
                            st.markdown(f"- {s}")
                    with c2:
                        st.markdown("**Weaknesses**")
                        for w in entry.get('weaknesses', []):
                            st.markdown(f"- {w}")

            with tab3:
                st.markdown("**Other Options:**")
                for alt in hybrid_results[1:4]:
                    st.markdown(f"- **{alt['name']}** ({alt['final_score']*100:.1f}% confidence)")

            with tab4:
                entry = get_kb_entry_by_name(recommended_name)
                if entry and entry.get('ascii_diagram'):
                    st.code(entry['ascii_diagram'], language='mermaid')

            # === FEEDBACK SECTION ===
            st.markdown("---")
            st.markdown("### Was this recommendation helpful?")

            # ensure last_result available for logging
            st.session_state["last_result"] = {
                "problem": problem,
                "recommended": recommended_name,
                "confidence": confidence
            }

            col_yes, col_no = st.columns(2)

            # YES - accurate
            if col_yes.button("Yes, accurate!", key="yes_feedback"):
                try:
                    payload = {
                        **st.session_state.get("last_result", {}),
                        "feedback": "positive",
                        "timestamp": datetime.utcnow()
                    }

                    if "problem" not in payload:
                        st.error("No active recommendation found. Please generate a result first.")
                    else:
                        log_query(payload)
                        st.success("Feedback saved! Thank you.")

                except Exception as e:
                    st.error(f"Failed to save feedback: {e}")

            # NO - wrong recommendation → show correction form
            if col_no.button("Wrong recommendation", key="no_feedback"):
                st.session_state["show_correction_form"] = True
                # rerun so the form appears immediately
                st.rerun()

            # Correction form (shown after NO)
            if st.session_state.get("show_correction_form", False):
                st.markdown("### Help us correct the architecture")

                with st.form("correction_form"):
                    all_archs = [e['name'] for e in get_kb_entries()]
                    correct = st.selectbox("Correct architecture", all_archs)
                    comment = st.text_area("What was wrong? (optional)")

                    submit_btn = st.form_submit_button("Submit Correction")

                    if submit_btn:
                        try:
                            last = st.session_state.get("last_result", {})
                            if "problem" not in last:
                                st.error("No recommendation found to correct.")
                            else:
                                payload = {
                                    **last,
                                    "feedback": "correction",
                                    "correct": correct,
                                    "comment": comment,
                                    "timestamp": datetime.utcnow()
                                }
                                log_query(payload)

                                # Add query to correct architecture's example queries
                                try:
                                    db = get_db()
                                    db.kb.update_one(
                                        {"name": correct},
                                        {"$addToSet": {"example_queries": last['problem']}}
                                    )
                                except Exception:
                                    # non-fatal
                                    pass

                                st.success("Correction saved! System will improve.")
                                st.session_state["show_correction_form"] = False
                                # rerun so that form hides
                                st.rerun()

                        except Exception as e:
                            st.error(f"Failed to save correction: {e}")

# ====================================================================
# EXPLORER
# ====================================================================
elif page == "Explorer":
    st.header("Architecture Explorer")

    entries = get_kb_entries()
    st.write(f"Total architectures: {len(entries)}")

    for entry in entries:
        with st.expander(f"**{entry['name']}**"):
            st.markdown(entry.get('description', ''))
            st.markdown(f"**Keywords:** {', '.join(entry.get('keywords', []))}")
            st.markdown(f"**Example queries:** {len(entry.get('example_queries', []))} examples")

# ====================================================================
# HISTORY
# ====================================================================
elif page == "History":
    st.header("Recommendation History")

    history = get_history(50)
    st.write(f"Showing {len(history)} recent recommendations")

    for h in history:
        with st.expander(f"{h.get('timestamp', '')} - {h.get('problem', '')[:80]}..."):
            st.write(f"**Recommended:** {h.get('recommended', '')}")
            st.write(f"**Confidence:** {h.get('confidence', 0):.1f}%")
            st.write(f"**Feedback:** {h.get('feedback', 'None')}")

# ====================================================================
# SETTINGS
# ====================================================================
elif page == "Settings":
    st.header("Settings")

    with st.form("settings"):
        st.markdown("### Hybrid Scoring Weights")
        w_embed = st.slider("Embedding Weight", 0.0, 1.0,
                           st.session_state.settings["w_embed"], step=0.05)
        w_llm = 1.0 - w_embed
        st.write(f"LLM Weight: {w_llm:.2f}")

        st.markdown("### Features")
        enable_boosting = st.checkbox("Enable feature-based score boosting",
                                     value=st.session_state.settings["enable_boosting"])

        top_k_setting = st.slider("Number of candidates", 3, 10,
                                 st.session_state.settings["top_k"])

        if st.form_submit_button("Save Settings"):
            st.session_state.settings["w_embed"] = w_embed
            st.session_state.settings["w_llm"] = w_llm
            st.session_state.settings["enable_boosting"] = enable_boosting
            st.session_state.settings["top_k"] = top_k_setting
            st.success("Settings saved!")
