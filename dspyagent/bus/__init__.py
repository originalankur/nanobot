"""Message bus module for decoupled channel-agent communication."""

from dspyagent.bus.events import InboundMessage, OutboundMessage
from dspyagent.bus.queue import MessageBus

__all__ = ["MessageBus", "InboundMessage", "OutboundMessage"]
