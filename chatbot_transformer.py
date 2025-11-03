# ==========================
# 🤖 Simple BlenderBot Chatbot
# Built using Hugging Face Transformers
# ==========================

from transformers import BlenderbotTokenizer, BlenderbotForConditionalGeneration

# --------------------------
# Step 1: Load the Model
# --------------------------
print("⏳ Loading the chatbot model... Please wait...")

# We'll use Facebook’s smaller version of BlenderBot (good balance of size and quality)
model_name = "facebook/blenderbot-400M-distill"

# Load the tokenizer (handles text-to-numbers and back)
tokenizer = BlenderbotTokenizer.from_pretrained(model_name)

# Load the pre-trained model itself
model = BlenderbotForConditionalGeneration.from_pretrained(model_name)

print("✅ Chatbot model loaded successfully!\n")


# --------------------------
# Step 2: Create a reply function
# --------------------------
def get_reply(user_message):
    """
    Takes the user's message and returns the chatbot's reply.
    """
    # Turn text into tokens (so the model can understand it)
    inputs = tokenizer(user_message, return_tensors="pt")

    # Let the model generate a response (up to 120 tokens long)
    reply_ids = model.generate(**inputs, max_length=120)

    # Convert tokens back to readable text
    reply_text = tokenizer.decode(reply_ids[0], skip_special_tokens=True)

    return reply_text


# --------------------------
# Step 3: Simple chat loop (terminal version)
# --------------------------
print("🤖 Chatbot is ready! Type 'quit' anytime to stop.\n")

while True:
    user_input = input("You: ")

    # Stop if user types a quit word
    if user_input.lower() in ["quit", "exit", "bye"]:
        print("Chatbot: Goodbye! 👋 Take care!")
        break

    try:
        # Get chatbot's answer
        bot_reply = get_reply(user_input)
        print("Chatbot:", bot_reply)
    except Exception as e:
        print("⚠️ Oops, something went wrong:", e)


# --------------------------
# Step 4 (Optional): Web chat using Gradio
# --------------------------
try:
    import gradio as gr

    # Define how Gradio will talk to our chatbot
    def chat_interface(message):
        return get_reply(message)

    # Create a simple web interface
    gr.Interface(
        fn=chat_interface,
        inputs="text",
        outputs="text",
        title="💬 Friendly Transformer Chatbot",
        description="Built with BlenderBot (by Facebook) and Hugging Face Transformers.",
    ).launch()

except ImportError:
    print("\n💡 Tip: Want to chat in your browser? Install Gradio with:")
    print("   pip install gradio")
