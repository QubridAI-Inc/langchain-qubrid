"""LangChain's standard integration tests. Needs QUBRID_API_KEY."""

import os

from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_qubrid import ChatQubrid

MODEL = os.environ.get("QUBRID_TEST_MODEL", "openai/gpt-oss-120b")


class TestChatQubridIntegration(ChatModelIntegrationTests):
    @property
    def chat_model_class(self) -> type[ChatQubrid]:
        return ChatQubrid

    @property
    def chat_model_params(self) -> dict:
        return {"model": MODEL, "max_tokens": 4000}

    @property
    def supports_image_inputs(self) -> bool:
        return os.environ.get("QUBRID_TEST_IMAGES") == "1"
