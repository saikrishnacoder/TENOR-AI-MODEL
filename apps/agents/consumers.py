from __future__ import annotations

from channels.generic.websocket import AsyncJsonWebsocketConsumer


class RunConsumer(AsyncJsonWebsocketConsumer):
    """Streams run events to the dashboard for one run."""

    async def connect(self) -> None:
        self.run_id = self.scope["url_route"]["kwargs"]["run_id"]
        self.group_name = f"run-{self.run_id}"
        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()
        await self.send_json({"event_type": "connected", "payload": {"run_id": self.run_id}})

    async def disconnect(self, code) -> None:  # noqa: ARG002
        await self.channel_layer.group_discard(self.group_name, self.channel_name)

    async def run_event(self, event: dict) -> None:
        await self.send_json({"event_type": event["event_type"], "payload": event.get("payload", {})})
