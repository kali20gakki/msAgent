import pytest


@pytest.fixture
def sdk_client_from_stream():
    """Model the public client's explicit stream and connection ownership."""
    def factory(stream):
        class Client:
            def __init__(self, options):
                self.options = options
                self.messages = None

            async def __aenter__(self):
                return self

            async def query(self, prompt):
                self.messages = stream(prompt, self.options)

            def receive_messages(self):
                return self.messages

            async def __aexit__(self, *exc):
                if self.messages is not None:
                    await self.messages.aclose()

        return Client

    return factory
