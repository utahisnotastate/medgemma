# Edge-Native Clinical Scribe: Localized EHR Summarization using Quantized LLMs

**Student Name:** Utah Hans

## 1. Problem Statement
Physicians experience high administrative burdens due to the time required to document patient encounters in Electronic Health Records (EHR). While cloud-based Large Language Models (LLMs) can automate summarizing raw clinical dictations into structured Subjective, Objective, Assessment, and Plan (S.O.A.P.) notes, they also present significant limitations. Transmitting sensitive patient data to external cloud servers introduces data privacy risks and regulatory compliance challenges. Furthermore, cloud-dependent architectures rely on continuous network availability. This project demonstrates a localized, edge-native inference engine that successfully summarizes medical dictations entirely on local hardware, ensuring data privacy and offline capability.

## 2. Data Set Description
To simulate realistic clinical environments without utilizing protected health information (PHI), this project ingests the open-source `harishnair04/mtsamples` dataset from the Hugging Face hub. This dataset contains thousands of transcribed medical dictations categorized by medical specialty. In this implementation, the `data_loader.py` module dynamically fetches the data, drops rows with empty values, and loads a diverse subset of the first 150 records. This provides a comprehensive baseline for testing the model across various disciplines, such as surgery, orthopedics, and neurology.

## 3. Analyzed Technology
The core of this project relies on the following technology stack:
*   **Inference Model:** `google/gemma-2-2b-it` (A 2-billion parameter instruction-tuned model).
*   **Quantization (BitsAndBytes):** To run this model on consumer hardware, 4-bit Normal Float (NF4) quantization is applied. This compresses the neural network weights to 4 bits, reducing the GPU VRAM requirement from approximately 10GB to under 2GB.
*   **PyTorch:** Serves as the underlying deep learning framework to map the quantized weights to the local NVIDIA GPU.
*   **Streamlit:** Provides the interactive user interface, utilizing Python's threading library to prevent the UI from freezing during the asynchronous text generation process.
*   **Deterministic Post-Processing:** Instead of forcing the LLM to format data as a JSON object, the model generates natural language. A Python Regular Expression (Regex) layer then parses the output into a S.O.A.P. dictionary for UI rendering.

## 4. Installation and Configuration
These steps guarantee reproducibility in a Windows environment using an NVIDIA GPU. The architecture relies on highly specific dependency matrices to avoid C++ compiler collisions.

### Prerequisites:
*   Windows Operating System.
*   Python 3.11 installed.
*   An NVIDIA GPU with CUDA compatibility (CUDA 11.8 drivers recommended).
*   A Hugging Face account with access granted to the `google/gemma-2-2b-it` repository.

### Step-by-Step Installation:
1.  **Initialize Virtual Environment:** Create and activate a Python virtual environment to isolate the project dependencies.
2.  **Install Core Libraries:** Run the following command to install the required presentation and quantization libraries:
    ```bash
    pip install streamlit==1.32.0 pandas==2.2.1 datasets==2.18.0 accelerate==0.28.0 bitsandbytes==0.43.0
    ```
3.  **Install the Transformers Framework:** The Gemma 2 architecture requires a modern version of the Hugging Face transformers library. Run:
    ```bash
    pip install transformers>=4.42.4
    ```
4.  **Install Synchronized PyTorch Framework:** To ensure GPU acceleration and prevent Windows `fbgemm.dll` errors, install the specific CUDA-enabled PyTorch 2.5.1 wheel alongside its exact Torchvision counterpart:
    ```bash
    pip install torch==2.5.1+cu118 torchvision==0.20.1+cu118 --index-url https://download.pytorch.org/whl/cu118
    ```
5.  **Authenticate with Hugging Face:** Open the terminal and run:
    ```bash
    huggingface-cli login
    ```
    Paste your user access token when prompted to authenticate the download of the gated model weights.

## 5. Execution Steps
To run the application and reproduce the demonstration:
1.  Ensure the four project files (`app.py`, `data_loader.py`, `model_inference.py`, `requirements.txt`) are located in the same directory.
2.  Open the terminal, ensure the virtual environment is active, and execute:
    ```bash
    streamlit run app.py
    ```
3.  A local server will boot at `http://localhost:8501`.
4.  **To test batch data:** Select "MTSamples Dataset" on the sidebar, use the slider to select a transcript, and click "Initialize Local Edge Inference."
5.  **To test zero-shot generation:** Select "Live Custom Dictation" on the sidebar, type a novel clinical scenario into the text box, and click the initialization button.

## 6. Results
The implementation successfully demonstrates the viability of edge-native clinical summarization. The system downloaded the dataset, localized the model weights, and processed clinical dictations entirely on local hardware. The generated output successfully extracted the relevant medical data and categorized it into the appropriate S.O.A.P. sections, maintaining an operational footprint of less than 2GB of VRAM.

## 7. What Worked
*   **Threading and Streaming:** Executing the PyTorch generate function within a distinct background thread, combined with the `TextIteratorStreamer`, successfully prevented the Streamlit interface from locking up during processing.
*   **Regex Structural Parsing:** Relying on regular expressions to extract the S.O.A.P. components from natural language headers proved to be a highly resilient method for structuring the final frontend dashboard.
*   **Dual-Input Interface:** The architecture successfully handled both static dataset extraction and dynamic, zero-shot custom text inputs without requiring a model reload.

## 8. What Did Not Work (and Why)
*   **Probabilistic JSON Generation:** Initially, the system prompt instructed the model to output the medical data as a strict JSON object. This failed entirely. The 2-billion parameter model struggled to allocate its limited reasoning capacity to both medical extraction and mathematical syntax simultaneously. This resulted in hallucinated syntax, infinite generation loops, and parser crashes. This was resolved by shifting to the Regex post-processing method described above.
*   **Default Dependency Installation:** Running a standard `pip install torch` resulted in generic CPU versions or unstable Windows binaries, leading to `WinError 126 (fbgemm.dll)` and `torchvision::nms` mismatch crashes. This failure occurred because PyTorch requires its internal C++ binaries to match exactly with the Torchvision extension. This was resolved by implementing strict version locking (`torch==2.5.1+cu118` and `torchvision==0.20.1+cu118`) via the dedicated PyTorch index URL.

## 9. Lessons Learned
*   **The Necessity of MLOps:** Deploying deep learning models requires rigorous attention to dependency management. Ensuring the compatibility matrix between the OS, CUDA drivers, PyTorch core, and Hugging Face libraries is as critical as the neural network code itself.
*   **Generative vs. Deterministic Formatting:** Small-parameter edge models are highly capable of natural language synthesis but poor at strict coding syntax. Relieving the LLM of formatting duties and delegating that task to deterministic Python logic (Regex) drastically improves speed and application stability.
*   **Edge AI Viability:** With standard 4-bit quantization, running viable generative AI on consumer-grade hardware is highly practical, offering a realistic solution for privacy-centric healthcare software.
