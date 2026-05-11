import time
import streamlit as st
from data_loader import initialize_clinical_dataset
from model_inference import EdgeClinicalScribe

# -----------------------------------------------------------------------------
# Application Configuration & Environment
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MedGemma Foundations: Edge-Native Scribe",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------------------------------------------------------
# Resource Initialization
# -----------------------------------------------------------------------------
@st.cache_resource
def load_inference_engine() -> EdgeClinicalScribe:
    """
    Instantiates the quantized EdgeClinicalScribe.
    Utilizes Streamlit resource caching to prevent redundant neural network
    initialization overhead across browser session reloads.
    """
    return EdgeClinicalScribe(model_identifier="google/gemma-2-2b-it")


# -----------------------------------------------------------------------------
# Primary User Interface Matrix
# -----------------------------------------------------------------------------
def execute_application_lifecycle():
    """
    Orchestrates the Streamlit frontend presentation layer and manages
    the asynchronous inference loop for clinical text summarization.
    """
    st.title("MedGemma Foundations: Edge-Native Inference")
    st.markdown("### Autonomous SOAP Note Synthesis via Quantized Generation")

    # Initialize core dependencies
    inference_engine = load_inference_engine()
    clinical_records = initialize_clinical_dataset()

    if not clinical_records:
        st.error("Critical Failure: Unable to establish data pipeline connection.")
        return

    # -------------------------------------------------------------------------
    # Sidebar Navigation & Custom Input Selection
    # -------------------------------------------------------------------------
    st.sidebar.header("Data Source Selection")

    # Toggle between the static database and live input
    input_mode = st.sidebar.radio("Select Input Mode:", ["MTSamples Database", "Live Custom Dictation"])

    if input_mode == "MTSamples Database":
        selected_record_index = st.sidebar.slider(
            "Select Patient Transcript Vector",
            min_value=1,
            max_value=len(clinical_records),
            value=1
        ) - 1
        active_record = clinical_records[selected_record_index]
    else:
        # Render a text area for custom input if the user selects "Live Custom Dictation"
        st.sidebar.markdown("---")
        custom_text = st.sidebar.text_area(
            "Paste Raw Dictation Here:",
            value="The patient is a 45-year-old female presenting with a 3-day history of acute migraine. Vitals are stable. Plan is to prescribe Sumatriptan 50mg and follow up in 2 weeks.",
            height=250
        )
        active_record = {
            "specialty": "Custom/Live Input",
            "transcription": custom_text
        }

    # -------------------------------------------------------------------------
    # Display raw input data
    # -------------------------------------------------------------------------
    st.markdown("#### Raw Clinical Dictation")
    st.info(active_record["transcription"])

    # Execution Trigger
    if st.button("Initialize Parallel State Forking Inference", type="primary"):
        processing_container = st.empty()
        progress_bar = st.progress(0.0, text="Initializing Quantized Weights into VRAM...")

        start_timestamp = time.time()

        try:
            # Begin asynchronous inference
            stream_iterator, inference_thread = inference_engine.execute_streaming_inference(
                active_record["transcription"]
            )

            accumulated_output = ""
            token_count = 0

            # Dynamic terminal output for streaming tokens to prevent UI blocking
            for new_token in stream_iterator:
                accumulated_output += new_token
                token_count += 1

                # Update UI periodically to optimize rendering performance
                if token_count % 5 == 0:
                    # Approximation algorithm for progress bar
                    progress_metric = min(token_count / 400.0, 0.99)
                    progress_bar.progress(
                        progress_metric,
                        text=f"Applying Entropy Constraints... (Token Volume: {token_count})"
                    )
                    processing_container.text(f"Latent Output Stream: {accumulated_output[-60:]}")

            # Ensure background thread terminates safely
            inference_thread.join()

            execution_latency = time.time() - start_timestamp
            progress_bar.progress(1.0, text="Inference Cycle Complete. Executing Structural Parsing.")
            processing_container.empty()

            # Structural Parsing via regex abstraction
            structured_soap = inference_engine.parse_soap_structure(accumulated_output)

            st.success(f"Synthesis Terminated. Total Execution Latency: {execution_latency:.2f} seconds.")

            # Render output metrics into clinical dashboard format
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Subjective")
                st.write(structured_soap.get("Subjective", "Data extraction failed."))
                st.subheader("Assessment")
                st.write(structured_soap.get("Assessment", "Data extraction failed."))
            with col2:
                st.subheader("Objective")
                st.write(structured_soap.get("Objective", "Data extraction failed."))
                st.subheader("Plan")
                st.write(structured_soap.get("Plan", "Data extraction failed."))

        except Exception as application_error:
            st.error(f"Inference Engine Fault: {str(application_error)}")


if __name__ == "__main__":
    execute_application_lifecycle()