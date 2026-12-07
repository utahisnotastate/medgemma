import re
import torch
from threading import Thread
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from typing import Dict


class EdgeClinicalScribe:
    """
    A localized, edge-native inference engine designed for Clinical Summarization.
    Utilizes INT4 quantization to minimize memory footprint while maintaining
    high-fidelity extraction of SOAP note parameters.
    """

    def __init__(self, model_identifier: str = "google/gemma-2-2b-it"):
        # Golden Master Dec 2026: prefer MedGemma 2 E4B when HF access is granted
        # (see MEDGEMMA2_UPGRADE.md). Default remains Gemma 2 2B-IT for offline demos.
        self.model_identifier = model_identifier
        self.tokenizer = None
        self.language_model = None
        self._initialize_quantized_engine()

    def _initialize_quantized_engine(self) -> None:
        """
        Loads the underlying neural network into local GPU memory utilizing
        4-bit Normal Float (NF4) quantization to stay below 2GB VRAM constraints.
        """
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16
            )

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_identifier)
            self.language_model = AutoModelForCausalLM.from_pretrained(
                self.model_identifier,
                quantization_config=quantization_config,
                device_map="auto"
            )
        except Exception as error:
            raise RuntimeError(f"Failed to initialize edge hardware: {str(error)}")

    def construct_system_prompt(self, raw_transcript: str) -> str:
        """
        Constructs a rigorous instruction set forcing the model to adhere
        to a deterministic SOAP structure.
        """
        return (
            "You are a clinician-facing draft scribe — NOT a diagnostic system. "
            "Process the transcription into a SOAP draft for human review only. "
            "Never claim a diagnosis, never invent findings, never use entertainment/TV sources.\n\n"
            "Format your output EXACTLY with these headers:\n"
            "SUBJECTIVE:\n[Insert text]\n\n"
            "OBJECTIVE:\n[Insert text]\n\n"
            "ASSESSMENT:\n[Insert text]\n\n"
            "PLAN:\n[Insert text]\n\n"
            "Do not invent or add external information. Use only the provided text.\n\n"
            f"TRANSCRIPTION:\n{raw_transcript}\n\nSOAP NOTE:"
        )

    def execute_streaming_inference(self, raw_transcript: str) -> tuple[TextIteratorStreamer, Thread]:
        """
        Executes the prompt through the quantized model, returning a streamer
        object for real-time user interface updates.
        """
        formatted_prompt = self.construct_system_prompt(raw_transcript)
        input_tensors = self.tokenizer(formatted_prompt, return_tensors="pt").to("cuda")

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        # We enforce strict generation parameters to minimize hallucination
        generation_parameters = dict(
            **input_tensors,
            streamer=streamer,
            max_new_tokens=512,
            temperature=0.1,  # Highly deterministic output
            top_p=0.85,  # Restrict vocabulary choice to most likely clinical terms
            repetition_penalty=1.1
        )

        inference_thread = Thread(target=self.language_model.generate, kwargs=generation_parameters)
        inference_thread.start()

        return streamer, inference_thread

    def parse_soap_structure(self, raw_generated_text: str) -> Dict[str, str]:
        """
        Extracts the four SOAP components from the raw text block using regular expressions.
        Ensures a clean data structure for the frontend.
        """
        parsed_data = {
            "Subjective": "No data extracted.",
            "Objective": "No data extracted.",
            "Assessment": "No data extracted.",
            "Plan": "No data extracted."
        }

        try:
            # DOTALL allows regex to capture multi-line paragraphs cleanly
            sub_match = re.search(r'SUBJECTIVE:?(.*?)(?=OBJECTIVE:|ASSESSMENT:|PLAN:|$)', raw_generated_text,
                                  re.IGNORECASE | re.DOTALL)
            obj_match = re.search(r'OBJECTIVE:?(.*?)(?=ASSESSMENT:|PLAN:|$)', raw_generated_text,
                                  re.IGNORECASE | re.DOTALL)
            ast_match = re.search(r'ASSESSMENT:?(.*?)(?=PLAN:|$)', raw_generated_text, re.IGNORECASE | re.DOTALL)
            pln_match = re.search(r'PLAN:?(.*?)(?=$)', raw_generated_text, re.IGNORECASE | re.DOTALL)

            if sub_match: parsed_data["Subjective"] = sub_match.group(1).strip()
            if obj_match: parsed_data["Objective"] = obj_match.group(1).strip()
            if ast_match: parsed_data["Assessment"] = ast_match.group(1).strip()
            if pln_match: parsed_data["Plan"] = pln_match.group(1).strip()

        except Exception:
            pass  # Fallback to default dictionary values if formatting completely fails

        return parsed_data