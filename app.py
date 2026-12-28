
import streamlit as st
import torch

from model.gpt import GPTLanguageModel
from tokenizer.char_tokenizer import CharTokenizer


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MiniGPT",
    page_icon="🤖",
    layout="centered"
)

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# LOAD IMPROVED MODEL
# ==========================================

@st.cache_resource
def load_model():

    # Load training text
    with open("data/input.txt", "r", encoding="utf-8") as file:
        text = file.read()

    # Create tokenizer
    tokenizer = CharTokenizer(text)

    # Load improved checkpoint
    checkpoint = torch.load(
        "model/improved_model.pt",
        map_location=device,
        weights_only=True
    )

    # Support both checkpoint formats
    state_dict = (
        checkpoint["model_state_dict"]
        if "model_state_dict" in checkpoint
        else checkpoint
    )

    # Create GPT model
    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        n_embd=128,
        num_heads=4,
        num_layers=4,
        dropout=0.1
    ).to(device)

    # Load trained weights
    model.load_state_dict(state_dict)

    # Set evaluation mode
    model.eval()

    return model, tokenizer


# ==========================================
# HANDLE MODEL LOADING
# ==========================================

try:
    model, tokenizer = load_model()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.write(f"**Device:** {device.upper()}")

    st.success("Improved model loaded!")

    temperature = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=1.5,
        value=0.5,
        step=0.1
    )

    top_k = st.slider(
        "Top-K",
        min_value=1,
        max_value=65,
        value=20
    )

    max_tokens = st.slider(
        "Maximum new characters",
        min_value=50,
        max_value=500,
        value=300,
        step=50
    )

    st.divider()

    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()


# ==========================================
# MAIN APPLICATION
# ==========================================

st.title("🤖 MiniGPT")

st.caption(
    "A character-level GPT text generator "
    "built from scratch using PyTorch."
)

st.success(
    f"Model loaded successfully on {device.upper()}!"
)

st.info(
    "This model generates Shakespeare-style text. "
    "It is a text generator, not an instruction-following chatbot."
)


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# USER INPUT AND TEXT GENERATION
# ==========================================

prompt = st.chat_input(
    "Enter a Shakespeare-style prompt..."
)

if prompt:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    try:

        # Convert prompt into token IDs
        input_ids = tokenizer.encode(prompt)

        # Create input tensor
        input_tensor = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=device
        )

        # Generate text
        with st.chat_message("assistant"):

            with st.spinner("MiniGPT is generating..."):

                with torch.no_grad():

                    generated = model.generate(
                        input_tensor,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k
                    )

                # Extract generated continuation
                generated_tokens = generated[0].tolist()

                continuation = tokenizer.decode(
                    generated_tokens[len(input_ids):]
                )

                st.markdown(continuation)

        # Save assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": continuation
        })

    except KeyError:

        st.error(
            "Your prompt contains characters "
            "not present in the training vocabulary."
        )

    except Exception as error:

        st.error(f"Generation failed: {error}")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "MiniGPT | PyTorch | Tiny Shakespeare | "
    "Transformer Architecture | CUDA"
)
