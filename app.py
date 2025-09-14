import streamlit as st
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

@st.cache_resource
def load_model(model_dir, base_tokenizer):
    """
    Loads the fine-tuned model and tokenizer from the specified directories.
    This function is cached to prevent reloading on every run.
    """
    try:
        tok = AutoTokenizer.from_pretrained(base_tokenizer)
        tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(model_dir)
        m.to("cpu")
        return m, tok
    except Exception as e:
        st.error(f"Error loading model: {e}. Please ensure the model checkpoint exists at '{model_dir}'.")
        st.stop()
        return None, None

# --- Main App Configuration ---

MODEL_DIR = "./output/model/checkpoint-15"
BASE_TOKENIZER = "distilgpt2"
model, tokenizer = load_model(MODEL_DIR, BASE_TOKENIZER)

st.set_page_config(page_title="Recycle Assistant", layout="centered")
st.title("Recycle Assistant")
st.subheader("How can I help you recycle?")



prompt = st.text_area("Enter your question or item:", value="How to recycle batteries?", height=100)



if st.button("Get Recycling Info"):
    if not prompt:
        st.warning("Please enter a question or item.")
    else:
        try:
            with st.spinner("Thinking..."):
                inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
                
                
                gen_kwargs = dict(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    max_new_tokens=120,
                    min_length=inputs["input_ids"].shape[1] + 30,
                    do_sample=True,
                    top_k=50,
                    top_p=0.95,
                    temperature=0.7,
                    num_return_sequences=6,
                    pad_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.05,
                )
                
                with torch.no_grad():
                    outputs = model.generate(**gen_kwargs)

                decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                candidates = []

                for text in decoded:
                    text_norm = re.sub(r'\s+', ' ', text).strip()
                    if text_norm.lower().startswith(prompt.lower()):
                        continuation = text_norm[len(prompt):].strip()
                    else:
                        continuation = re.sub(re.escape(prompt), '', text_norm, flags=re.IGNORECASE).strip()
                    
                   
                    if len(continuation.split()) >= 10:
                        candidates.append(continuation)

                if candidates:
                    best = max(candidates, key=lambda s: len(s))
                    st.success("Here's the best suggestion:")
                    st.write(best)
                else:
                    st.warning("No adequate continuation found. Try rephrasing your question.")
        
        except Exception as e:
            st.error(f"An error occurred during generation: {e}")


