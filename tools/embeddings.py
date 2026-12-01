"""
This is an embedding helper shared by build_index.py and search_nomenclature,
so the index and the queries are always embedded with the same model.
"""


##### IMPORTS
import os
import numpy as np
from openai import AzureOpenAI
from dotenv import load_dotenv
#############

# I load the .env file
load_dotenv()

# Here I define the model parameters for a call the model
EMB_DEPLOYMENT = os.environ["EMB_DEPLOYMENT"]
EMB_MODEL_VERSION = os.environ.get("EMB_MODEL_VERSION", "unknown")
API_VERSION = os.environ["AZURE_OPENAI_API_VERSION"]

# Here I prepare the model call
client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version=API_VERSION
)

def embed(texts, batch=256):
    """
    This function embeds a list of texts in batches and returns normalized vectors
    """
    output = []
    
    for i in range(0, len(texts), batch):
        # Here I call the model for the current batch to be embedded
        response = client.embeddings.create(model=EMB_DEPLOYMENT, input=texts[i:i + batch])
        # I add the embedding values to the output list
        output.extend(d.embedding for d in response.data)
    # I turn it here into a vector
    v = np.array(output, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)