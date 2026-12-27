"""LangChain's standard unit tests."""

from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_qubrid import ChatQubrid


class TestChatQubridUnit(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[ChatQubrid]:
        return ChatQubrid

    @property
    def chat_model_params(self) -> dict:
        return {"model": "openai/gpt-oss-120b", "api_key": "test-key"}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {"QUBRID_API_KEY": "key", "QUBRID_API_BASE": "https://example.com/v1"},
            {"model": "openai/gpt-oss-120b"},
            {"api_key": "key", "api_base": "https://example.com/v1"},
        )
