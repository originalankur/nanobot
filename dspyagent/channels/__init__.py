"""Chat channels module with plugin architecture."""

from dspyagent.channels.base import BaseChannel
from dspyagent.channels.manager import ChannelManager

__all__ = ["BaseChannel", "ChannelManager"]
