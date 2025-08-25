import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import platform

class EndpointHandler():
    def __init__(self, path=""):
        """
        Initializes the model and tokenizer. This method is run once when the endpoint starts.
        """
        model_id = os.environ.get("HF_MODEL_ID", path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading model: {model_id} on device: {self.device}")

        # Load the tokenizer from the model repository
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # --- FIX for Mac MPS Error ---
        # Check if running on macOS (Darwin) and load the model accordingly.
        # This allows local testing on a Mac without affecting production performance on Linux/CUDA.
        if platform.system() == "Darwin":
            print("macOS detected. Loading model on CPU to avoid MPS issues.")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            self.model.to("cpu")
        else:
            # This is the standard, optimized path for production on a GPU server.
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto"
            )
        
        print("Model and tokenizer loaded successfully.")

    def __call__(self, data):
        """
        This method is run for every incoming request.
        
        Args:
            data (dict): A dictionary containing the request payload.
                         - "inputs" (str): The prompt to send to the model.
                         - "parameters" (dict, optional): Generation parameters.
        
        Returns:
            list: A list containing a dictionary with the generated text.
        """
        try:
            # Extract prompt and generation parameters from the payload
            prompt = data.pop("inputs")
            parameters = data.pop("parameters", {})

            # Format the prompt using the model's required chat template
            messages = [{"role": "user", "content": prompt}]
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            # Tokenize the formatted prompt and move to the active device
            # For local Mac testing, this will be 'cpu'. For production, 'cuda'.
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.model.device)
            
            # Generate the model's response
            outputs = self.model.generate(**inputs, **parameters)
            
            # Decode the generated tokens into a clean string
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            return [{"generated_text": generated_text}]

        except Exception as e:
            # In case of an error, log it and return a descriptive error message
            import traceback
            traceback.print_exc()
            return [{"error": str(e)}]