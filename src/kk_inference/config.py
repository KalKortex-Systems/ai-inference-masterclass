"""Everything the experiments share: the model, its exact revision and the prompts."""

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# Pinned commit on the Hugging Face Hub, so every run loads exactly the same weights.
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

# A raw completion prompt: the model simply continues this text.
PROMPT = "The capital of France is"
# Instruction-formatted prompts go through the model's chat template first.
CHAT_QUESTION = "What is the capital of France?"
STREAM_QUESTION = "In two sentences, what does a GPU do when a language model generates text?"

# Seeds for the sampling experiment. A handful of runs shows variation, not quality.
SEEDS = (0, 1, 2)
