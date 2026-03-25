import asyncio

from core.voice.realtime_session import RealtimeSession


def test_quota_error_disables_reconnect_loop():
    session = RealtimeSession(api_key="test", model="test-model")
    session._should_run = True

    asyncio.run(
        session._handle_event(
            {
                "type": "error",
                "error": {
                    "message": "You exceeded your current quota, please check your plan and billing details.",
                },
            }
        )
    )

    assert session._should_run is False
