"""Provider discovery and construction. Keys stay in the current session."""
from openai import OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

LOCAL_MODELS = ['sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformers/all-mpnet-base-v2', 'BAAI/bge-small-en-v1.5']
CHAT_PROVIDERS = ['OpenAI', 'Gemini', 'Groq', 'Ollama', 'Hugging Face']
EMBED_PROVIDERS = ['Local Sentence Transformers', 'OpenAI', 'Gemini', 'Ollama', 'Hugging Face']


def endpoint(provider, url=''):
    return {'OpenAI': 'https://api.openai.com/v1',
            'Gemini': 'https://generativelanguage.googleapis.com/v1beta/openai/',
            'Groq': 'https://api.groq.com/openai/v1',
            'Hugging Face': 'https://router.huggingface.co/v1',
            'Ollama': (url or 'http://localhost:11434').rstrip('/') + '/v1'}[provider]


def list_models(api_key, provider='OpenAI', url=''):
    if provider == 'Local Sentence Transformers':
        return [], LOCAL_MODELS
    if provider == 'Ollama':
        from ollama import Client
        models = Client(host=url or 'http://localhost:11434', timeout=30).list().models
        ids = sorted(m.model for m in models if m.model)
        # Ollama tags do not reliably expose capabilities; users select the appropriate model.
        return ids, ids
    if not api_key:
        raise ValueError('API key required')
    if provider == 'Gemini':
        from google import genai
        client = genai.Client(api_key=api_key)
        chat, embed = [], []
        for m in client.models.list():
            name = (m.name or '').removeprefix('models/')
            actions = m.supported_actions or []
            if 'generateContent' in actions and not any(x in name.lower() for x in ('image', 'audio', 'tts', 'embedding')):
                chat.append(name)
            if 'embedContent' in actions or 'embedding' in name.lower():
                embed.append(name)
        return sorted(set(chat)), sorted(set(embed))
    if provider == 'Hugging Face':
        from huggingface_hub import HfApi
        api = HfApi(token=api_key)
        chat, embed = [], []
        # Only models currently advertised by Inference Providers, not the entire Hub.
        for m in api.list_models(inference_provider='all', expand=['inferenceProviderMapping', 'pipeline_tag'], limit=200):
            mapping = getattr(m, 'inference_provider_mapping', None) or {}
            tasks = {getattr(v, 'task', '') for v in mapping.values()}
            if 'conversational' in tasks or m.pipeline_tag == 'conversational':
                chat.append(m.id)
            if 'feature-extraction' in tasks or m.pipeline_tag == 'feature-extraction':
                embed.append(m.id)
        return sorted(set(chat)), sorted(set(embed))
    client = OpenAI(api_key=api_key, base_url=endpoint(provider, url), timeout=30, max_retries=1)
    ids = sorted({m.id for m in client.models.list()})
    embed = [m for m in ids if 'embed' in m.lower()] if provider == 'OpenAI' else []
    chat = [m for m in ids if not any(x in m.lower() for x in ('embed', 'whisper', 'tts', 'audio', 'realtime', 'transcribe', 'image', 'moderation', 'guard', 'prompt-guard', 'orpheus', 'search', 'instruct'))]
    if provider == 'OpenAI':
        chat = [m for m in chat if m.startswith(('gpt-', 'o1', 'o3', 'o4', 'chatgpt-'))]
    return chat, embed


def make_chat(model, api_key='', provider='OpenAI', url=''):
    if provider != 'Ollama' and not api_key:
        raise ValueError('API key required')
    if provider == 'Ollama':
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, base_url=url or 'http://localhost:11434')
    if provider == 'Gemini':
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key)
    return ChatOpenAI(model=model, api_key=api_key, base_url=endpoint(provider, url), timeout=90, max_retries=2)


def make_embeddings(kind, model, api_key='', url=''):
    if kind == 'Local Sentence Transformers':
        return HuggingFaceEmbeddings(model_name=model, encode_kwargs={'normalize_embeddings': True})
    if kind == 'Ollama':
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model, base_url=url or 'http://localhost:11434')
    if not api_key:
        raise ValueError('Embedding API key required')
    if kind == 'OpenAI':
        return OpenAIEmbeddings(model=model, api_key=api_key, timeout=60, max_retries=2)
    if kind == 'Gemini':
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)
    if kind == 'Hugging Face':
        from langchain_core.embeddings import Embeddings
        from huggingface_hub import InferenceClient
        class HFEmbeddings(Embeddings):
            def embed_documents(self, texts):
                client = InferenceClient(api_key=api_key)
                result = []
                for text in texts:
                    vector = client.feature_extraction(text, model=model)
                    if hasattr(vector, 'tolist'):
                        vector = vector.tolist()
                    if not vector or not isinstance(vector[0], (int, float)):
                        raise ValueError('Expected a single pooled embedding vector; choose a compatible feature-extraction model.')
                    result.append(vector)
                return result
            def embed_query(self, text):
                return self.embed_documents([text])[0]
        return HFEmbeddings()
    raise ValueError('Unsupported embedding provider')
