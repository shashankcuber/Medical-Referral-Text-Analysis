import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, AutoModelForImageTextToText
from huggingface_hub import HfApi, login, hf_hub_url
from huggingface_hub.utils import RepositoryNotFoundError, GatedRepoError, LocalTokenNotFoundError
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from PIL import Image
import gc
import re
import json
import os

# Set environment variable for more detailed CUDA error reporting
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


class MedicalReferralAnalyzer:
    def __init__(self):
        self.ocr_model = None
        self.llm_processor = None  # Changed from tokenizer to processor
        self.llm_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_save_path = "./saved_model"
        self.model_id = "google/medgemma-4b-it" # Define model_id here
        self.token = "<HUGGING_FACE_TOKEN>"  # Replace with your Hugging Face token


    def load_ocr_model(self):
        """Load DocTR OCR model"""
        print("Loading DocTR OCR model...")
        self.ocr_model = ocr_predictor(pretrained=True)
        print("OCR model loaded successfully")

    def load_llm_model(self):
        """Load ungated model for text analysis"""
        print("Loading model...")

        save_path_medgemma = os.path.join(self.model_save_path, self.model_id.replace("/", "_")) # Use self.model_id

        # Ensure the save directory exists
        if not os.path.exists(self.model_save_path):
            os.makedirs(self.model_save_path)

        loaded_from_saved = False

        try:
            print(f"Trying {self.model_id}...") # Use self.model_id
            if os.path.exists(save_path_medgemma) and os.listdir(save_path_medgemma):
                print(f"Loading {self.model_id} model from saved path: {save_path_medgemma}") # Use self.model_id

                # Use AutoProcessor and AutoModelForImageTextToText
                self.llm_processor = AutoProcessor.from_pretrained(save_path_medgemma, token=self.token, trust_remote_code=True)
                self.llm_model = AutoModelForImageTextToText.from_pretrained(
                    save_path_medgemma,
                    token=self.token,
                    torch_dtype=torch.bfloat16, # Use bfloat16 as in working example
                    device_map="auto", # Use auto device map
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )


                print(f"{self.model_id} model loaded successfully from saved path") # Use self.model_id
                loaded_from_saved = True
            else:
                print(f"Saved {self.model_id} model not found. Downloading from Hugging Face: {self.model_id}") # Use self.model_id


                # Use AutoProcessor and AutoModelForImageTextToText
                self.llm_processor = AutoProcessor.from_pretrained(self.model_id, token=self.token, trust_remote_code=True)
                self.llm_model = AutoModelForImageTextToText.from_pretrained(
                    self.model_id,
                    token=self.token,
                    torch_dtype=torch.bfloat16, # Use bfloat16 as in working example
                    device_map="auto", # Use auto device map
                    trust_remote_code=True,
                    low_cpu_mem_usage=True
                )

                print(f"{self.model_id} model downloaded successfully") # Use self.model_id
                # Save the downloaded model
                print(f"Saving {self.model_id} model to: {save_path_medgemma}") # Use self.model_id
                self.llm_processor.save_pretrained(save_path_medgemma) # Save processor
                self.llm_model.save_pretrained(save_path_medgemma)
                print(f"{self.model_id} model saved successfully") # Use self.model_id

        except Exception as e:
            print(f"Error loading LLM model: {e}") # More informative error message
            self.llm_model = None # Ensure model is None if loading fails
            self.llm_processor = None # Ensure processor is None if loading fails


        # Removed pad_token logic as it's not needed for ImageTextToText model in this usage
        # if self.llm_tokenizer and self.llm_tokenizer.pad_token is None:
        #     self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        if self.llm_model:
            print(f"Model device: {next(self.llm_model.parameters()).device}")
            print(f"GPU memory used: {torch.cuda.memory_allocated() / 1e9:.1f} GB")


    def extract_text_from_image(self, image_path):
        """Extract text from image using DocTR"""
        print("Extracting text from image...")
        doc = DocumentFile.from_images(image_path)
        result = self.ocr_model(doc)

        # Extract text from all pages and blocks
        extracted_text = ""
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        extracted_text += word.value + " "
                    extracted_text += "\n"
                extracted_text += "\n"

        print("Text extraction completed")
        return extracted_text.strip()

    def correct_ocr_errors(self, text):
        """Apply OCR error corrections with known medical terms"""
        # Fix common OCR punctuation and spacing issues
        text = re.sub(r'Dr\s+([A-Z])', r'Dr. \1', text)  # "Dr Smith" -> "Dr. Smith"
        text = re.sub(r'Dr\.{2,}', 'Dr.', text)  # Multiple dots -> single dot
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces -> single space

        # Fix common character confusions
        char_fixes = {
            'l1': 'll',  # OCR often confuses 1 with l
            '0O': 'O',   # Zero with O confusion
            'rn': 'm',   # rn often misread as m
            'vv': 'w',   # vv often should be w
            'ii': 'll',  # ii might be ll
        }

        # Apply character fixes
        for pattern, replacement in char_fixes.items():
            if len(pattern) == 2:
                text = text.replace(pattern, replacement)

        return text

    def improve_ocr_quality(self, text):
        """Apply general OCR improvement techniques without hardcoded names"""
        # Use the correct_ocr_errors method
        return self.correct_ocr_errors(text)

    def truncate_response(self, response, max_words=10):
        """Aggressively truncate verbose responses"""
        # Remove questions and explanatory text
        response = re.sub(r'\?[^.]*', '', response)
        response = re.sub(r'Unfortunately[^.]*\.', '', response, flags=re.IGNORECASE)
        response = re.sub(r'Can you provide[^.]*\.', '', response, flags=re.IGNORECASE)
        response = re.sub(r'Chief Complaint:', '', response, flags=re.IGNORECASE)

        # Split into sentences and take first meaningful one
        sentences = [s.strip() for s in re.split(r'[.!]', response) if s.strip()]
        if sentences:
            first_sentence = sentences[0]
            words = first_sentence.split()
            if len(words) <= max_words:
                return first_sentence
            else:
                return ' '.join(words[:max_words])

        # Fallback word truncation
        words = response.split()
        return ' '.join(words[:max_words])

    def clean_doctor_name(self, raw_response):
        """Extract and clean doctor name with general OCR improvements"""
        # Apply general OCR improvements (not name-specific)
        improved = self.improve_ocr_quality(raw_response)

        # Remove common filler phrases more aggressively
        cleaned = re.sub(r'(Based on|According to|The referring doctor is|The referee doctor is|Looking at|Please)', '', improved, flags=re.IGNORECASE)
        cleaned = re.sub(r'(the (?:given|following) medical referral letter text,?)', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s+(The|This|the|this|and|is|was|will|would|should|can|may).*$', '', cleaned, flags=re.IGNORECASE)

        # Extract doctor name patterns
        doctor_patterns = [
            r'Dr\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',  # Dr. First Last
            r'([A-Z][a-z]+\s+[A-Z][a-z]+)(?:\s*,?\s*M\.?D\.?)?',  # First Last, MD
        ]

        for pattern in doctor_patterns:
            matches = re.findall(pattern, cleaned)
            if matches:
                # Return the first clean name found
                name = matches[0].strip()
                # Remove any trailing punctuation or extra words
                name = re.sub(r'[,.].*', '', name)
                return f"Dr. {name}" if not name.startswith('Dr') else name

        # Fallback: return first few words if no pattern matched, but truncate
        words = cleaned.strip().split()[:2]
        result = ' '.join(words) if words else "Not found"
        return result if "Dr." in result else "Not found"

    def clean_patient_info(self, raw_response):
        """Extract and clean patient information"""
        # Apply general OCR improvements
        improved = self.improve_ocr_quality(raw_response)

        # Look for name and ID patterns
        name_match = re.search(r'["\']?([A-Z][a-z]+\s+[A-Z][a-z]+)["\']?', improved)
        id_match = re.search(r'["\']?(\d{6,})["\']?', improved)

        name = name_match.group(1) if name_match else "Not found"
        patient_id = id_match.group(1) if id_match else "Not found"

        return f"Name: {name}, ID: {patient_id}"

    def clean_condition_response(self, raw_response):
        """Clean patient condition response aggressively"""
        # Remove questions, explanations, and verbose content
        cleaned = re.sub(r'\?[^.]*\.?', '', raw_response)
        cleaned = re.sub(r'Unfortunately[^.]*\.', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'Can you provide[^.]*\.', '', cleaned, flags=re.IGNORECASE)
        # cleaned = re.sub(r'Chief Complaint:\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'(The severity of.*)', '', cleaned, flags=re.DOTALL)
        cleaned = re.sub(r'(Explanation:.*)', '', cleaned, flags=re.DOTALL)
        cleaned = re.sub(r'(Based on.*?text,?\s*)', '', cleaned, flags=re.IGNORECASE)

        # Extract main condition - keep it very concise
        return self.truncate_response(cleaned, max_words=6)

    def clean_next_steps_response(self, raw_response):
        """Clean next steps response and remove doctor name repetitions"""
        # Remove doctor names and referring information
        cleaned = re.sub(r'(Consultant:|Referring Doctor:)[^.]*', '', raw_response, flags=re.IGNORECASE)
        cleaned = re.sub(r'Dr\.?\s+[A-Z][a-z]+\s+[A-Z][a-z]+', '', cleaned)
        cleaned = re.sub(r'\s+(The|This|the|this|and|is|was|will|would|should|can|may).*$', '', cleaned, flags=re.IGNORECASE)

        # Focus on action words and consultation types
        action_words = ['consultation', 'referral', 'assessment', 'evaluation', 'review', 'examination']
        words = cleaned.split()

        # Keep words that are actions or medical terms
        filtered_words = []
        for word in words:
            if any(action in word.lower() for action in action_words) or word.lower() in ['routine', 'urgent', 'specialist']:
                filtered_words.append(word)

        result = ' '.join(filtered_words[:4])  # Max 4 relevant words
        return result if result else "Consultation requested"



    def generate_response(self, prompt, image_path=None, max_length=512):
        """Generate response using the loaded model with confidence scoring"""
        if self.llm_model is None or self.llm_processor is None: # Use processor
            print("LLM model or processor not loaded.")
            return "Error: Model not loaded", 0.0

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

        if image_path:
            try:
                image = Image.open(image_path)
                messages[0]["content"].append({"type": "image", "image": image})
            except FileNotFoundError:
                print(f"Error: Image file not found at {image_path}")
                return "Error: Image file not found", 0.0
            except Exception as e:
                print(f"Error loading image: {e}")
                return f"Error loading image: {e}", 0.0


        try:
            inputs = self.llm_processor.apply_chat_template( # Use processor
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            ).to(self.llm_model.device, dtype=torch.bfloat16) # Use model device and bfloat16

            input_len = inputs["input_ids"].shape[-1]


            with torch.inference_mode():
                generation = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=0.1,
                    do_sample=True,
                    output_scores=True,
                    return_dict_in_generate=True
                )

            # Calculate confidence from token probabilities
            if hasattr(generation, 'scores') and generation.scores: # Use generation.scores
                # Get probabilities for generated tokens
                token_probs = []
                for score in generation.scores: # Use generation.scores
                    probs = torch.softmax(score, dim=-1)
                    max_prob = torch.max(probs).item()
                    token_probs.append(max_prob)

                # Average confidence across all generated tokens
                confidence = sum(token_probs) / len(token_probs) if token_probs else 0.5
            else:
                confidence = 0.5  # Default confidence if scores not available

            response = self.llm_processor.decode(generation.sequences[0][input_len:], skip_special_tokens=True) # Decode generated sequence, excluding input
            return response, confidence

        except Exception as e:
            print(f"Error during text generation: {e}")
            return f"Error during text generation: {e}", 0.0


    def calculate_extraction_confidence(self, raw_response, cleaned_response):
        """Calculate confidence score for extracted information"""
        confidence_score = 0.5  # Base confidence

        # Higher confidence if we found specific patterns
        if "Dr." in cleaned_response and "Not found" not in cleaned_response:
            confidence_score += 0.3
        elif cleaned_response != "Not found":
            confidence_score += 0.1

        # Higher confidence for longer, more detailed responses
        if len(raw_response.split()) > 3:
            confidence_score += 0.1

        # Lower confidence for very generic responses
        generic_indicators = ["not found", "unclear", "unable to", "cannot determine", "consultation requested"]
        if any(indicator in cleaned_response.lower() for indicator in generic_indicators):
            confidence_score -= 0.2

        # Cap between 0 and 1
        return max(0.0, min(1.0, confidence_score))

    def get_confidence_level(self, confidence):
        """Convert numerical confidence to descriptive level"""
        if confidence >= 0.8:
            return "HIGH"
        elif confidence >= 0.6:
            return "MEDIUM"
        elif confidence >= 0.4:
            return "LOW"
        else:
            return "VERY LOW"

    def analyze_referral_letter(self, extracted_text, image_path, apply_post_processing=True):
        """Analyze the referral letter text with improved prompts and optional post-processing"""
        results = {}
        confidences = {}
        warnings = []
        # Apply OCR corrections to the entire text if needed (still useful for text-based prompts)
        corrected_text = self.correct_ocr_errors(extracted_text)
        # Question 1: Referring doctor with much more explicit prompt
       
        prompt1_real=f"""
        Give me the following details from the medical referral letter: {corrected_text}

        1.The name of the sending doctor of the referral letter?
        2.The name of the receiving doctor of the referral letter?
        3.What is the name of the patient?
        For the above three questions if no human name is detected then say not found

        4.What is the Identification Number of the patient being discussed in the referral letter?
        5.What is the main medical problem of the patient?
        6.What type of consultation is required?
        If you are not sure about any of the above answers please mention it.
        """
        

        raw_referring, model_conf1 = self.generate_response(prompt1_real, max_length=200) # Pass image_path
        if apply_post_processing:
            results["referring_doctor"] = self.clean_doctor_name(raw_referring)
        else:
            results["referring_doctor"] = raw_referring
        confidences["referring_doctor"] = self.calculate_extraction_confidence(raw_referring, results["referring_doctor"]) * model_conf1


        # Calculate overall confidence
        # overall_confidence = self.calculate_overall_confidence(confidences, has_validation_error=has_error)

        return results, confidences, warnings

    def process_referral_letter(self, image_path, apply_post_processing=True):
        """Main function to process a referral letter image with optional post-processing"""
        try:
            # Load models if not already loaded
            if self.ocr_model is None:
                self.load_ocr_model()
            if self.llm_model is None:
                self.load_llm_model()

            # Check if LLM model was loaded successfully
            if self.llm_model is None:
                print("LLM model could not be loaded. Cannot proceed with analysis.")
                return None


            # Extract text from image
            extracted_text = self.extract_text_from_image(image_path) # OCR is not needed if using ImageTextToText model directly on image
            # print("####################OCR RAW OUTPUT  in process_referral_letter #################")
            # print(extracted_text)
            # print("###################################")
            # Analyze the text and image
            print("Analyzing referral letter...")
            # Pass a dummy empty string for extracted_text as the image is used directly
            results, confidences, warnings = self.analyze_referral_letter(extracted_text, image_path, apply_post_processing)


            # Display results with improved formatting
            print("\n" + "="*60)
            print("REFERRAL LETTER ANALYSIS RESULTS")
            print("="*60)

            print(f"   {results['referring_doctor']}")
            print(f"   Confidence: {confidences['referring_doctor']:.2f}")

            # Display warnings if any
            if warnings:
                print("\n" + "!"*60)
                print("VALIDATION WARNINGS:")
                for warning in warnings:
                    print(f"   {warning}")
                print("!"*60)

            # print("\n" + "="*60)
            # print(f"OVERALL CONFIDENCE: {overall_confidence:.2f} ({self.get_confidence_level(overall_confidence)})")
            # print("="*60)

            return results, confidences, warnings

        except Exception as e:
            print(f"Error processing referral letter: {e}")
            return None

    def cleanup(self):
        """Clean up memory"""
        if self.llm_model is not None:
            del self.llm_model
        if self.llm_processor is not None: # Use processor
            del self.llm_processor
        if self.ocr_model is not None:
            del self.ocr_model
        torch.cuda.empty_cache()
        gc.collect()

# Usage example
def run_inference(image_path, apply_post_processing=True):
    # Initialize analyzer
    analyzer = MedicalReferralAnalyzer()

    # Process referral letter (replace with your image path)
    try:
        # Example with post-processing disabled
        print("\n--- Analyzing without Post-processing ---")
        results, confidence, warnings = analyzer.process_referral_letter(image_path, apply_post_processing=False)


    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Clean up memory
        analyzer.cleanup()

# Uncomment the line below to run the analysis
if __name__ == "__main__":
    image_path = "./medical_referral_images/05_Follow-up_Specialist_Referral.png"  # Change this to your image path
    run_inference(image_path, apply_post_processing=True)