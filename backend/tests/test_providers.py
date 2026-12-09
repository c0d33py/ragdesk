from app.config import Settings
from app.main import build_embeddings, build_llm


def test_anthropic_with_local_embeddings_needs_only_anthropic_key(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path, llm_provider="anthropic", embedding_provider="local")
    assert s.missing_keys() == ["ANTHROPIC_API_KEY"]
    s = Settings(_env_file=None, data_dir=tmp_path, llm_provider="anthropic",
                 embedding_provider="local", anthropic_api_key="sk-ant-x")
    assert s.missing_keys() == []
    assert type(build_llm(s)).__name__ == "ChatAnthropic"


def test_openai_default(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path, openai_api_key="sk-x")
    assert s.missing_keys() == []
    assert type(build_llm(s)).__name__ == "ChatOpenAI"
    assert type(build_embeddings(s)).__name__ == "OpenAIEmbeddings"


def test_vector_store_is_separate_per_embedding_model(tmp_path):
    a = Settings(_env_file=None, data_dir=tmp_path)
    b = Settings(_env_file=None, data_dir=tmp_path, embedding_provider="local")
    assert a.chroma_dir != b.chroma_dir
